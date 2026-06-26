"""交易日志：逐笔记录开仓/平仓，提供反馈闭环。纯 JSONL，零依赖。"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from sop.schemas import write_jsonl, read_jsonl


@dataclass
class TradeRecord:
    trade_id: str
    symbol: str
    strategy: str
    side: str                     # "long" | "short"
    status: str                   # "open" | "closed"
    entry_time: str
    entry_price: float
    size: float
    stop_loss: float = 0.0
    take_profit: float = 0.0
    exit_time: str = ""
    exit_price: float = 0.0
    exit_reason: str = ""
    pnl: float = 0.0
    regime_at_entry: str = ""
    notes: str = ""


class TradeJournal:
    """JSONL 交易日志。无数据库依赖，开箱即用。"""

    def __init__(self, path: str = "data/journal.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_entry(self, trade_id: str, symbol: str, strategy: str, side: str,
                  entry_price: float, size: float, *, stop_loss=0.0, take_profit=0.0,
                  regime="", notes="") -> TradeRecord:
        rec = TradeRecord(
            trade_id=trade_id, symbol=symbol, strategy=strategy, side=side,
            status="open", entry_time=datetime.now(timezone.utc).isoformat(),
            entry_price=entry_price, size=size, stop_loss=stop_loss,
            take_profit=take_profit, regime_at_entry=regime, notes=notes,
        )
        self._append(rec)
        return rec

    def log_exit(self, trade_id: str, exit_price: float, exit_reason: str = "",
                 pnl: float = 0.0) -> TradeRecord | None:
        recs = self._all()
        for i, r in enumerate(recs):
            if r.trade_id == trade_id and r.status == "open":
                r.status = "closed"
                r.exit_time = datetime.now(timezone.utc).isoformat()
                r.exit_price = exit_price
                r.exit_reason = exit_reason
                r.pnl = pnl
                self._write_all(recs)
                return r
        return None

    def list_open(self) -> list[TradeRecord]:
        return [r for r in self._all() if r.status == "open"]

    def list_closed(self) -> list[TradeRecord]:
        return [r for r in self._all() if r.status == "closed"]

    def performance_by_strategy(self) -> dict[str, dict]:
        """按策略汇总盈亏。"""
        stats: dict[str, dict] = {}
        for r in self._all():
            if r.status != "closed":
                continue
            s = stats.setdefault(r.strategy, {"trades": 0, "pnl": 0.0, "wins": 0})
            s["trades"] += 1
            s["pnl"] += r.pnl
            if r.pnl > 0:
                s["wins"] += 1
        for s in stats.values():
            s["win_rate"] = s["wins"] / s["trades"] if s["trades"] else 0
        return stats

    def _append(self, rec: TradeRecord):
        write_jsonl(str(self.path), [asdict(rec)])

    def _all(self) -> list[TradeRecord]:
        return read_jsonl(str(self.path), TradeRecord) if self.path.exists() else []

    def _write_all(self, recs: list[TradeRecord]):
        write_jsonl(str(self.path), [asdict(r) for r in recs])
