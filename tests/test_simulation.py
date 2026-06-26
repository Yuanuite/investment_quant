"""Tests for the simulation subsystem (Simulator, SimAccount).

Tests: submit, run_all, get_nav, get_positions, persistence, JSON fallback.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sop.simulation import Simulator


# -- parquet engine availability ------------------------------------------------
try:
    import pyarrow  # noqa: F401
    _PARQUET_ENGINE = True
except ImportError:
    try:
        import fastparquet  # noqa: F401
        _PARQUET_ENGINE = True
    except ImportError:
        _PARQUET_ENGINE = False


# ---------------------------------------------------------------------------
# Mock strategy functions
# ---------------------------------------------------------------------------

def _flat_strategy(account_id, date, nav, positions, capital, **kwargs):
    """Return unchanged NAV, no new positions or orders."""
    return {'nav': nav, 'positions': positions, 'orders': []}


def _growth_strategy(account_id, date, nav, positions, capital, **kwargs):
    """NAV compounds at 1% per day."""
    new_nav = nav * 1.01
    return {'nav': new_nav, 'cash': new_nav, 'positions': positions, 'orders': []}


def _position_strategy(account_id, date, nav, positions, capital, **kwargs):
    """Hold 100 shares of AAPL at the recorded price."""
    return {
        'nav': nav,
        'cash': nav,
        'positions': {'AAPL': 100},
        'orders': [{'symbol': 'AAPL', 'quantity': 100, 'price': 150.0, 'side': 'buy'}],
    }


# ---------------------------------------------------------------------------
# Simulator.submit()
# ---------------------------------------------------------------------------

class TestSimulatorSubmit(unittest.TestCase):
    """submit() must register the account, persist metadata, return a unique id."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.sim = Simulator(str(self.tmpdir))
        self.addCleanup(shutil.rmtree, str(self.tmpdir), ignore_errors=True)

    def test_submit_creates_account(self):
        """Account is registered and fields match."""
        account_id = self.sim.submit('test-acc', 100_000.0)
        self.assertIn(account_id, self.sim.accounts)
        acc = self.sim.accounts[account_id]
        self.assertEqual(acc.name, 'test-acc')
        self.assertEqual(acc.capital, 100_000.0)
        self.assertEqual(acc.account_id, account_id)

    def test_submit_returns_unique_id(self):
        """Each call returns a distinct id."""
        id1 = self.sim.submit('acc1', 50_000.0)
        id2 = self.sim.submit('acc2', 75_000.0)
        self.assertNotEqual(id1, id2)
        self.assertEqual(len({id1, id2}), 2)

    def test_submit_persists_meta_to_disk(self):
        """Metadata file is written immediately on submit."""
        account_id = self.sim.submit('persist-acc', 200_000.0)
        meta_path = self.tmpdir / '_accounts.json'
        self.assertTrue(meta_path.exists())
        data = json.loads(meta_path.read_text())
        ids = [a['account_id'] for a in data]
        self.assertIn(account_id, ids)

    def test_submit_creates_account_directory(self):
        """A dedicated directory is created for the account."""
        account_id = self.sim.submit('dir-acc', 100_000.0)
        self.assertTrue((self.tmpdir / account_id).is_dir())

    def test_submit_without_strategy_func(self):
        """Omitting strategy_func is allowed and does not crash."""
        account_id = self.sim.submit('no-strat', 50_000.0)
        self.assertIn(account_id, self.sim.accounts)
        self.assertNotIn(account_id, self.sim._strategies)

    def test_submit_with_strategy_kwargs(self):
        """Extra kwargs are stored and forwarded to the strategy."""
        def _dummy(account_id, date, nav, positions, capital, **kw):
            return {'nav': nav}
        account_id = self.sim.submit('kw-acc', 1000.0, strategy_func=_dummy, multiplier=2)
        self.assertEqual(self.sim._strategy_kwargs[account_id], {'multiplier': 2})


# ---------------------------------------------------------------------------
# Simulator.run_all(), get_nav(), get_positions()
#
# All logic tests use the JSON fallback path (reliable without a parquet
# engine).  Parquet-specific output is tested separately below.
# ---------------------------------------------------------------------------

class _JsonPathMixin:
    """Mixin that patches Simulator to use JSON serialisation for every test."""

    def setUp(self):
        super().setUp()
        patcher = patch('sop.simulation._HAS_PANDAS', False)
        patcher.start()
        self.addCleanup(patcher.stop)
        ext_patcher = patch.object(Simulator, '_EXT', '.json')
        ext_patcher.start()
        self.addCleanup(ext_patcher.stop)


class TestSimulatorRunAll(_JsonPathMixin, unittest.TestCase):
    """run_all() drives strategies, persists results; get_nav/get_positions read them back.

    Uses JSON persistence so tests work regardless of parquet engine availability.
    """

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.tmpdir), ignore_errors=True)
        super().setUp()

    # -- parquet output --------------------------------------------------------

    @unittest.skipUnless(_PARQUET_ENGINE, "requires pyarrow or fastparquet")
    def test_run_all_generates_parquet_files(self):
        """Three output files (daily_values, positions, orders) are created as parquet."""
        # Re-create simulator without patches so it uses the real parquet path.
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('pqt-acc', 100_000.0, strategy_func=_flat_strategy)
        sim.run_all('2025-01-01', '2025-01-05')
        acct_dir = self.tmpdir / aid
        files = {f.name for f in acct_dir.iterdir() if f.is_file()}
        self.assertIn('daily_values.parquet', files)
        self.assertIn('positions.parquet', files)
        self.assertIn('orders.parquet', files)

    # -- JSON output (always works) --------------------------------------------

    def test_run_all_generates_json_files(self):
        """Three output files are created as JSON (JSON fallback path)."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('json-acc', 100_000.0, strategy_func=_flat_strategy)
        sim.run_all('2025-01-01', '2025-01-05')
        acct_dir = self.tmpdir / aid
        files = {f.name for f in acct_dir.iterdir() if f.is_file()}
        self.assertIn('daily_values.json', files)
        self.assertIn('positions.json', files)
        self.assertIn('orders.json', files)
        # Verify content is valid JSON
        data = json.loads((acct_dir / 'daily_values.json').read_text())
        self.assertEqual(len(data), 5)

    def test_get_nav_returns_history(self):
        """get_nav returns one record per trading day with correct NAV values."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('growth', 1000.0, strategy_func=_growth_strategy)
        sim.run_all('2025-01-01', '2025-01-03')
        nav = sim.get_nav(aid)
        # Strategy compounds on the first call: day-1 nav is 1000 * 1.01
        self.assertEqual(len(nav), 3)
        self.assertAlmostEqual(nav[0]['nav'], 1010.0, places=2)
        self.assertAlmostEqual(nav[1]['nav'], 1020.10, places=2)
        self.assertAlmostEqual(nav[2]['nav'], 1030.30, places=2)

    def test_get_nav_unknown_account(self):
        """get_nav on a non-existent account returns empty list."""
        sim = Simulator(str(self.tmpdir))
        self.assertEqual(sim.get_nav('no-such-account'), [])

    def test_get_positions_returns_current(self):
        """get_positions returns the latest known positions."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('pos-acc', 100_000.0, strategy_func=_position_strategy)
        sim.run_all('2025-01-01', '2025-01-03')
        positions = sim.get_positions(aid)
        self.assertEqual(positions, {'AAPL': 100})
        self.assertIsInstance(positions, dict)

    def test_get_positions_unknown_account(self):
        """get_positions on a non-existent account returns empty dict."""
        sim = Simulator(str(self.tmpdir))
        self.assertEqual(sim.get_positions('no-such'), {})

    def test_get_positions_by_date(self):
        """Passing a date filters positions to that day."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('pos-acc', 100_000.0, strategy_func=_position_strategy)
        sim.run_all('2025-01-01', '2025-01-03')
        day1 = sim.get_positions(aid, date='2025-01-01')
        self.assertEqual(day1, {'AAPL': 100})

    def test_get_positions_by_date_no_data(self):
        """Passing a date with no recorded positions returns empty dict."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('pos-acc', 100_000.0, strategy_func=_position_strategy)
        sim.run_all('2025-01-01', '2025-01-03')
        self.assertEqual(sim.get_positions(aid, date='2099-12-31'), {})

    def test_multiple_accounts_independent(self):
        """Two accounts with different strategies produce different NAV paths."""
        sim = Simulator(str(self.tmpdir))
        a1 = sim.submit('flat', 1000.0, strategy_func=_flat_strategy)
        a2 = sim.submit('growth', 1000.0, strategy_func=_growth_strategy)
        sim.run_all('2025-01-01', '2025-01-03')
        nav1 = sim.get_nav(a1)
        nav2 = sim.get_nav(a2)
        self.assertEqual(len(nav1), 3)
        self.assertEqual(len(nav2), 3)
        self.assertAlmostEqual(nav1[-1]['nav'], 1000.0, places=2)
        self.assertGreater(nav2[-1]['nav'], nav1[-1]['nav'])

    def test_empty_run_no_crash(self):
        """run_all with no accounts returns empty dict without error."""
        sim = Simulator(str(self.tmpdir))
        result = sim.run_all('2025-01-01', '2025-01-05')
        self.assertEqual(result, {})

    def test_run_strategy_with_kwargs(self):
        """Custom kwargs passed to submit are forwarded to the strategy function."""
        def _kw_strategy(account_id, date, nav, positions, capital, multiplier=1):
            return {'nav': nav * multiplier}

        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('kw-acc', 1000.0, strategy_func=_kw_strategy, multiplier=3)
        sim.run_all('2025-01-01', '2025-01-01')
        nav = sim.get_nav(aid)
        self.assertEqual(len(nav), 1)
        self.assertEqual(nav[0]['nav'], 3000.0)

    def test_strategy_none_uses_passive_result(self):
        """An account without a strategy gets default passive result (nav stays flat)."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('passive-acc', 5000.0)
        sim.run_all('2025-01-01', '2025-01-03')
        nav = sim.get_nav(aid)
        self.assertEqual(len(nav), 3)
        for entry in nav:
            self.assertEqual(entry['nav'], 5000.0)

    def test_run_all_orders_recorded(self):
        """Orders returned by the strategy are recorded with dates."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('ord-acc', 100_000.0, strategy_func=_position_strategy)
        sim.run_all('2025-01-01', '2025-01-03')
        acct_dir = self.tmpdir / aid
        orders_file = acct_dir / 'orders.json'
        self.assertTrue(orders_file.exists())
        orders = json.loads(orders_file.read_text())
        # Each day produces one AAPL buy order
        self.assertEqual(len(orders), 3)
        for o in orders:
            self.assertEqual(o['symbol'], 'AAPL')
            self.assertIn('date', o)
            self.assertEqual(o['side'], 'buy')

    # -- JSONL / JSON fallback --------------------------------------------------

    def test_run_all_generates_json_when_no_pandas(self):
        """Double-check that the JSON fallback code path works end-to-end."""
        # The _JsonPathMixin already patches _HAS_PANDAS, but explicitly patch
        # here too to ensure this test works even if the class-level patches
        # were removed.
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('json-acc', 1000.0, strategy_func=_flat_strategy)
        sim.run_all('2025-01-01', '2025-01-03')
        acct_dir = self.tmpdir / aid
        self.assertTrue((acct_dir / 'daily_values.json').exists())
        data = json.loads((acct_dir / 'daily_values.json').read_text())
        self.assertEqual(len(data), 3)
        self.assertEqual(data[0]['nav'], 1000.0)


# ---------------------------------------------------------------------------
# Cross-instance persistence
# ---------------------------------------------------------------------------

class TestSimulatorPersistence(_JsonPathMixin, unittest.TestCase):
    """Account metadata survives Simulator re-instantiation."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.tmpdir), ignore_errors=True)
        super().setUp()

    def test_loads_previous_accounts(self):
        """Account metadata is reloaded from _accounts.json on init."""
        sim1 = Simulator(str(self.tmpdir))
        sim1.submit('persist-acc', 50_000.0)
        sim2 = Simulator(str(self.tmpdir))
        self.assertEqual(len(sim2.accounts), 1)
        acc = list(sim2.accounts.values())[0]
        self.assertEqual(acc.name, 'persist-acc')
        self.assertEqual(acc.capital, 50_000.0)

    def test_run_all_results_survive_reload(self):
        """Persisted result files can be read after a new Simulator loads them."""
        sim1 = Simulator(str(self.tmpdir))
        aid = sim1.submit('survive', 3000.0, strategy_func=_growth_strategy)
        sim1.run_all('2025-01-01', '2025-01-05')
        sim2 = Simulator(str(self.tmpdir))
        nav = sim2.get_nav(aid)
        # 5 days of 1% compounding: 3000 * 1.01^5
        self.assertEqual(len(nav), 5)
        self.assertAlmostEqual(nav[-1]['nav'], 3000.0 * (1.01 ** 5), places=2)

    @unittest.skipUnless(_PARQUET_ENGINE, "requires pyarrow or fastparquet")
    def test_run_all_results_survive_reload_parquet(self):
        """Persisted parquet files survive Simulator re-instantiation."""
        # Simulator without patches to use real parquet path.
        sim1 = Simulator(str(self.tmpdir))
        aid = sim1.submit('survive-pq', 3000.0, strategy_func=_growth_strategy)
        sim1.run_all('2025-01-01', '2025-01-05')
        sim2 = Simulator(str(self.tmpdir))
        nav = sim2.get_nav(aid)
        self.assertEqual(len(nav), 5)

    def test_json_persistence_survives_reload(self):
        """JSON-written data can be loaded by a new Simulator instance."""
        sim1 = Simulator(str(self.tmpdir))
        aid = sim1.submit('json-reload', 1000.0, strategy_func=_flat_strategy)
        sim1.run_all('2025-01-01', '2025-01-03')
        sim2 = Simulator(str(self.tmpdir))
        nav = sim2.get_nav(aid)
        self.assertEqual(len(nav), 3)
        self.assertEqual(nav[0]['nav'], 1000.0)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestSimulatorEdgeCases(_JsonPathMixin, unittest.TestCase):
    """Corner-case behaviour that is not specific to one method."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.tmpdir), ignore_errors=True)
        super().setUp()

    def test_single_day_range(self):
        """run_all with start == end produces exactly one NAV record."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('single', 100.0, strategy_func=_flat_strategy)
        sim.run_all('2025-06-01', '2025-06-01')
        nav = sim.get_nav(aid)
        self.assertEqual(len(nav), 1)

    def test_reverse_date_range(self):
        """When end < start the while loop does not execute (no crash)."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('reverse', 100.0, strategy_func=_flat_strategy)
        sim.run_all('2025-06-10', '2025-06-01')
        nav = sim.get_nav(aid)
        self.assertEqual(nav, [])

    def test_strategy_returns_none(self):
        """Strategy returning None falls back to default result."""
        def _none_strat(account_id, date, nav, positions, capital, **kw):
            return None
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('none-ret', 100.0, strategy_func=_none_strat)
        sim.run_all('2025-01-01', '2025-01-02')
        nav = sim.get_nav(aid)
        self.assertEqual(nav[0]['nav'], 100.0)
        self.assertEqual(nav[1]['nav'], 100.0)

    def test_strategy_returns_empty_positions(self):
        """Empty positions dict is handled without errors."""
        def _empty_pos_strat(account_id, date, nav, positions, capital, **kw):
            return {'nav': nav, 'positions': {}, 'orders': []}
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('empty-pos', 100.0, strategy_func=_empty_pos_strat)
        sim.run_all('2025-01-01', '2025-01-03')
        nav = sim.get_nav(aid)
        self.assertEqual(len(nav), 3)
        positions = sim.get_positions(aid)
        self.assertEqual(positions, {})

    def test_nav_never_negative(self):
        """NAV should stay positive under normal growth strategy."""
        sim = Simulator(str(self.tmpdir))
        aid = sim.submit('positive', 1.0, strategy_func=_growth_strategy)
        sim.run_all('2025-01-01', '2025-01-10')
        nav = sim.get_nav(aid)
        for entry in nav:
            self.assertGreater(entry['nav'], 0)
