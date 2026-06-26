"""Step 8: 实验追踪。记录本次回测参数与结果，与历史实验对比。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.tracker import ExperimentTracker
from sop.schemas import read_data

try:
    from sop.persistence import save_checkpoint
    _has_persistence = True
except ImportError:
    _has_persistence = False


def _extract_ic_ir(metrics: dict) -> dict:
    """Extract IC/IR and benchmark-relative metrics from backtest results."""
    out = {}
    for src, dst in [("ic_mean", "ic"), ("icir", "icir"), ("information_ratio", "ir")]:
        if src in metrics and metrics.get(src, 0) != 0.0:
            out[dst] = metrics[src]
    # Benchmark-relative metrics (pass through with same key)
    for key in ("excess_return", "tracking_error", "annual_win_rate_vs_benchmark",
                "benchmark_return", "benchmark_max_drawdown"):
        if key in metrics:
            out[key] = metrics[key]
    return out


def main():
    tracker = ExperimentTracker()
    result_dir = Path(cfg.output_dir)

    # 读取本次回测结果
    result_path = result_dir / "result.parquet"
    metrics = read_data(str(result_path))[0] if result_path.exists() else {}

    # IC/IR 指标
    ic_ir = _extract_ic_ir(metrics)

    # 读取 WF 结果
    wf_path = result_dir / "walkforward.parquet"
    wf_metrics = {}
    if wf_path.exists():
        wf_rows = read_data(str(wf_path))
        test_rows = [r for r in wf_rows if r.get("window") == "test"]
        if test_rows:
            wf_metrics = {
                "wf_test_return": sum(r["return"] for r in test_rows),
                "wf_test_sharpe": sum(r["sharpe"] for r in test_rows) / len(test_rows),
                "wf_windows": len(test_rows),
            }

    merged_metrics = {**metrics, **ic_ir, **wf_metrics}

    # 通过 persistence 保存 checkpoint（如果可用）
    checkpoint_id = ""
    if _has_persistence:
        cp_dir = save_checkpoint(
            model=None,
            name=f"run-{len(tracker.records) + 1:03d}",
            metadata={
                "strategy_names": list(cfg.alpha_weights.keys()),
                "symbols": cfg.symbols,
                "params": {
                    "start": cfg.start_date, "end": cfg.end_date,
                    "initial_cash": cfg.initial_cash, "max_pos_pct": cfg.max_position_pct,
                },
                "metrics": merged_metrics,
            },
            output_dir=cfg.output_dir,
        )
        checkpoint_id = cp_dir.name

    rec = tracker.add(
        name=f"run-{len(tracker.records) + 1:03d}",
        strategy_names=list(cfg.alpha_weights.keys()),
        symbols=cfg.symbols,
        params={
            "start": cfg.start_date, "end": cfg.end_date,
            "initial_cash": cfg.initial_cash, "max_pos_pct": cfg.max_position_pct,
        },
        metrics=merged_metrics,
        notes="Auto-tracked pipeline run.",
        checkpoint_id=checkpoint_id,
    )

    print(f"[08_experiment] saved: {rec.experiment_id}")
    print(f"  metrics: {rec.metrics}")
    if checkpoint_id:
        print(f"  checkpoint: {checkpoint_id}")

    # 加载历史并对比
    tracker.load()
    comparison = tracker.compare()
    if len(comparison) > 1:
        print(f"  history: {len(comparison)} experiments total")
        print(f"  best sharpe: {tracker.best('sharpe')}")
        for c in comparison:
            sharpe = c.get("sharpe", 0)
            print(f"    {c['id']} {c['name']}: sharpe={sharpe:.2f}" if isinstance(sharpe, float) else f"    {c['id']} {c['name']}: {c}")


if __name__ == "__main__":
    main()
