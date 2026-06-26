"""Simulation subsystem: daily strategy rerun + NAV tracking, no live trading."""

from pathlib import Path
from datetime import datetime, timedelta
import json
import uuid
from typing import Callable

try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False


class SimAccount:
    """Simulated trading account."""
    __slots__ = ('account_id', 'name', 'capital', 'created_at')

    def __init__(self, account_id: str, name: str, capital: float, created_at: str):
        self.account_id = account_id
        self.name = name
        self.capital = capital
        self.created_at = created_at

    def to_dict(self) -> dict:
        return {'account_id': self.account_id, 'name': self.name,
                'capital': self.capital, 'created_at': self.created_at}

    @classmethod
    def from_dict(cls, d: dict) -> 'SimAccount':
        return cls(d['account_id'], d['name'], d['capital'], d['created_at'])


class Simulator:
    """Daily strategy rerun + NAV tracking, no live trading."""

    def __init__(self, data_path: str = "data/simulation_results"):
        self.data_path = Path(data_path)
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.accounts: dict[str, SimAccount] = {}
        self._strategies: dict[str, Callable] = {}
        self._strategy_kwargs: dict[str, dict] = {}
        self._load_meta()

    # ── metadata persistence ──────────────────────────────────────────

    def _meta_path(self) -> Path:
        return self.data_path / '_accounts.json'

    def _load_meta(self):
        p = self._meta_path()
        if p.exists():
            self.accounts = {a.account_id: a for a in
                             (SimAccount.from_dict(d) for d in json.loads(p.read_text()))}

    def _save_meta(self):
        self._meta_path().write_text(
            json.dumps([a.to_dict() for a in self.accounts.values()],
                       indent=2, ensure_ascii=False))

    # ── public API ────────────────────────────────────────────────────

    def submit(self, name: str, capital: float,
               strategy_func: Callable = None, **kwargs) -> str:
        """Register a simulation account. Returns account_id."""
        account_id = uuid.uuid4().hex[:12]
        self.accounts[account_id] = SimAccount(
            account_id, name, capital, datetime.now().isoformat())
        if strategy_func is not None:
            self._strategies[account_id] = strategy_func
            self._strategy_kwargs[account_id] = kwargs
        self._save_meta()
        self.data_path.joinpath(account_id).mkdir(parents=True, exist_ok=True)
        return account_id

    def run_all(self, start_date: str, end_date: str) -> dict:
        """Run all registered accounts for the date range.

        For each day: execute strategy, record NAV, positions, orders.
        Saves results as Parquet files (or JSON if pandas unavailable):
            {account_id}/daily_values.parquet
            {account_id}/positions.parquet
            {account_id}/orders.parquet
        """
        start = datetime.strptime(start_date, '%Y-%m-%d').date()
        end = datetime.strptime(end_date, '%Y-%m-%d').date()
        results = {}

        for account_id, account in self.accounts.items():
            acct_dir = self.data_path / account_id
            acct_dir.mkdir(parents=True, exist_ok=True)

            daily_values, all_positions, all_orders = [], [], []
            current, nav, positions = start, account.capital, {}
            strategy = self._strategies.get(account_id)
            skw = self._strategy_kwargs.get(account_id, {})

            while current <= end:
                date_str = current.isoformat()
                if strategy is None:
                    result = {'nav': nav, 'positions': positions, 'orders': [], 'cash': nav}
                else:
                    result = (strategy(
                        account_id=account_id, date=date_str, nav=nav,
                        positions=positions, capital=account.capital, **skw)
                              or {'nav': nav, 'positions': positions, 'orders': []})

                daily_values.append({
                    'date': date_str,
                    'nav': result.get('nav', nav),
                    'cash': result.get('cash', result.get('nav', nav)),
                })
                nav = result.get('nav', nav)
                positions = result.get('positions', positions)

                for o in result.get('orders', []):
                    o['date'] = date_str
                    all_orders.append(o)

                for sym, pos in (result.get('positions') or {}).items():
                    qty = pos if isinstance(pos, (int, float)) else pos.get('quantity', 0)
                    all_positions.append({
                        'date': date_str, 'symbol': sym, 'quantity': qty,
                        'price': pos if isinstance(pos, (int, float)) else pos.get('price', 0.0),
                    })

                current += timedelta(days=1)

            self._save_data(acct_dir, daily_values, all_positions, all_orders)
            results[account_id] = {
                'daily_values': daily_values,
                'positions': all_positions,
                'orders': all_orders,
                'final_nav': daily_values[-1]['nav'] if daily_values else account.capital,
            }

        return results

    def get_nav(self, account_id: str) -> list[dict]:
        """Get NAV history for an account."""
        return self._load_data(self.data_path / account_id, 'daily_values')

    def get_positions(self, account_id: str, date: str = None) -> dict:
        """Get current or historical positions.

        Returns {symbol: quantity} for the given date, or the latest known
        positions if *date* is None.
        """
        records = self._load_data(self.data_path / account_id, 'positions')
        if date:
            records = [r for r in records if r.get('date') == date]
        elif records:
            last_date = records[-1]['date']
            records = [r for r in records if r.get('date') == last_date]
        return {r['symbol']: r['quantity'] for r in records}

    # ── I/O helpers ────────────────────────────────────────────────────

    _EXT = '.parquet' if _HAS_PANDAS else '.json'

    def _data_path(self, acct_dir: Path, kind: str) -> Path:
        return acct_dir / f'{kind}{self._EXT}'

    def _save_data(self, acct_dir, daily_values, positions, orders):
        if _HAS_PANDAS:
            for name, data in [('daily_values', daily_values),
                               ('positions', positions),
                               ('orders', orders)]:
                if data:
                    pd.DataFrame(data).to_parquet(self._data_path(acct_dir, name), index=False)
        else:
            for name, data in [('daily_values', daily_values),
                               ('positions', positions),
                               ('orders', orders)]:
                self._data_path(acct_dir, name).write_text(
                    json.dumps(data, indent=2, ensure_ascii=False))

    def _load_data(self, acct_dir: Path, kind: str) -> list:
        p = self._data_path(acct_dir, kind)
        if not p.exists():
            return []
        if _HAS_PANDAS:
            return pd.read_parquet(p).to_dict('records')
        return json.loads(p.read_text())
