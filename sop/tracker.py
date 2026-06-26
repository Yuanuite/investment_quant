"""实验追踪器：记录每次回测的参数、数据和指标，支持横向对比。"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from sop.schemas import write_jsonl, read_jsonl


@dataclass
class ExperimentRecord:
    experiment_id: str
    name: str
    timestamp: str
    checkpoint_id: str = ""
    strategy_names: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    notes: str = ""


class ExperimentTracker:
    """管理多次实验记录，支持追加和对比。"""

    def __init__(self, path: str = "reports/experiments.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[ExperimentRecord] = []

    def add(
        self, name: str, *, strategy_names=None, symbols=None,
        params=None, metrics=None, notes="", checkpoint_id="",
    ) -> ExperimentRecord:
        rec = ExperimentRecord(
            experiment_id=f"exp-{len(self.records) + 1:04d}",
            name=name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            checkpoint_id=str(checkpoint_id),
            strategy_names=list(strategy_names or []),
            symbols=list(symbols or []),
            params=dict(params or {}),
            metrics=dict(metrics or {}),
            notes=str(notes),
        )
        self.records.append(rec)
        self._flush()
        return rec

    def _flush(self):
        """追加写入 JSONL，保证记录不丢失。"""
        write_jsonl(str(self.path), [asdict(r) for r in self.records])

    def load(self):
        self.records = read_jsonl(str(self.path), ExperimentRecord) if self.path.exists() else []

    def compare(self) -> list[dict]:
        """返回所有实验的 metrics 对比表。"""
        return [
            {"id": r.experiment_id, "name": r.name, "timestamp": r.timestamp, **r.metrics}
            for r in self.records
        ]

    def best(self, metric: str = "sharpe") -> ExperimentRecord | None:
        if not self.records:
            return None
        return max(self.records, key=lambda r: r.metrics.get(metric, float("-inf")))
