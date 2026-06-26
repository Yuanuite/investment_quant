"""Unified pipeline entry point — run steps sequentially with error propagation.

Usage:
    python scripts/run_pipeline.py --steps all --mode monthly --source baostock
    python scripts/run_pipeline.py --steps all --dry-run
    python scripts/run_pipeline.py --steps fetch,compute --from-step 02
    python scripts/run_pipeline.py --steps all --to-step 04 --continue-on-error
    python scripts/run_pipeline.py --steps all -v --log-file logs/pipeline.log

Step ordering: 01_fetch → 02_clean → 03_features → 04_signals → 05_risk → 06_backtest → 07_walkforward
Named groups: all | fetch | compute | backtest
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

STEPS: dict[str, dict] = {
    "01": {"script": "01_fetch.py",      "label": "Fetch",        "groups": ["all", "fetch"]},
    "02": {"script": "02_clean.py",      "label": "Clean",        "groups": ["all", "fetch"]},
    "03": {"script": "03_features.py",   "label": "Features",     "groups": ["all", "compute"]},
    "04": {"script": "04_signals.py",    "label": "Signals",      "groups": ["all", "compute"]},
    "05": {"script": "05_risk.py",       "label": "Risk",         "groups": ["all", "compute"]},
    "06": {"script": "06_backtest.py",   "label": "Backtest",     "groups": ["all", "backtest"]},
    "07": {"script": "07_walkforward.py","label": "Walkforward",  "groups": ["all", "backtest"]},
}

STEP_ORDER = list(STEPS)
NAMED_GROUPS = {"all", "fetch", "compute", "backtest"}

logger = logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified investment pipeline — run steps sequentially.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python scripts/run_pipeline.py --steps all --source baostock
  python scripts/run_pipeline.py --steps fetch --dry-run
  python scripts/run_pipeline.py --steps 01,03,06
  python scripts/run_pipeline.py --steps all --from-step 03 --to-step 05
  python scripts/run_pipeline.py --steps all -v --continue-on-error""",
    )
    p.add_argument("--steps", default="all",
                   help="Comma-separated step IDs (01-07) or named groups: all|fetch|compute|backtest")
    p.add_argument("--mode", default="monthly", choices=["daily", "monthly", "quarterly"],
                   help="Rebalance frequency propagated to backtest/walkforward (default: monthly)")
    p.add_argument("--source", default="baostock", choices=["synthetic", "baostock", "tushare"],
                   help="Data source for step 01 (default: baostock)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print execution plan without running any steps")
    p.add_argument("--from-step", default=None, metavar="N",
                   help="Start from this step inclusive (e.g. --from-step 03)")
    p.add_argument("--to-step", default=None, metavar="N",
                   help="End at this step inclusive (e.g. --to-step 05)")
    p.add_argument("--continue-on-error", action="store_true",
                   help="Keep running subsequent steps even if a step fails")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Enable DEBUG-level logging")
    p.add_argument("--log-file", default=None, metavar="PATH",
                   help="Write logs to file in addition to stderr")
    return p


# ---------------------------------------------------------------------------
# Step resolution
# ---------------------------------------------------------------------------

def resolve_steps(raw: str) -> list[str]:
    """Parse --steps into an ordered list of step IDs like ['01','02','03']."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    ids: list[str] = []
    for p in parts:
        if p in NAMED_GROUPS:
            for sid, info in STEPS.items():
                if p in info["groups"] and sid not in ids:
                    ids.append(sid)
        elif p in STEPS:
            if p not in ids:
                ids.append(p)
        else:
            raise ValueError(f"Unknown step/group: {p!r}. Valid IDs: {list(STEPS)}; groups: {sorted(NAMED_GROUPS)}")
    ids.sort(key=lambda sid: STEP_ORDER.index(sid))
    return ids


def clamp_steps(step_ids: list[str], from_step: str | None, to_step: str | None) -> list[str]:
    """Filter step_ids to those within [from_step, to_step] inclusive by ordered position."""
    if from_step is None and to_step is None:
        return step_ids
    ordered = [s for s in STEP_ORDER if s in step_ids]
    if from_step is not None and from_step in STEPS:
        ordered = [s for s in ordered if STEP_ORDER.index(s) >= STEP_ORDER.index(from_step)]
    if to_step is not None and to_step in STEPS:
        ordered = [s for s in ordered if STEP_ORDER.index(s) <= STEP_ORDER.index(to_step)]
    return ordered


# ---------------------------------------------------------------------------
# Environment / argument construction
# ---------------------------------------------------------------------------

def build_env(mode: str) -> dict[str, str]:
    """Build the environment dict for subprocess execution.

    Propagates:
      - PYTHONPATH so step scripts can import sop/alphas/risk/src.
      - PIPELINE_MODE / PIPELINE_REBALANCE_FREQUENCY for config-aware steps.
      - PIPELINE_SOURCE to let downstream steps know the data source.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["PIPELINE_MODE"] = mode
    # Map user-facing mode to the exact cfg key used by backtest/walkforward
    env["PIPELINE_REBALANCE_FREQUENCY"] = mode
    return env


def build_step_args(source: str) -> dict[str, list[str]]:
    """Build per-step extra CLI arguments.

    Step 01 accepts --source natively.  Other steps read config from the
    filesystem and can optionally check the PIPELINE_* env vars set above.
    """
    args_map: dict[str, list[str]] = {sid: [] for sid in STEPS}
    if source:
        args_map["01"].extend(["--source", source])
    return args_map


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def run_step(step_id: str, extra_args: list[str], env: dict[str, str],
             dry_run: bool) -> int:
    """Execute a single step script via subprocess.  Returns exit code."""
    info = STEPS[step_id]
    script_path = SCRIPTS_DIR / info["script"]
    cmd = [sys.executable, str(script_path)] + extra_args

    if dry_run:
        logger.info("  [%s] %-12s  DRY-RUN  %s", step_id, info["label"], script_path.name)
        return 0

    logger.info("  [%s] %-12s  %s", step_id, info["label"], " ".join(cmd))
    t0 = time.perf_counter()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env,
                            capture_output=False)
    elapsed = time.perf_counter() - t0
    logger.info("  [%s] %-12s  done in %.1fs  exit=%d",
                step_id, info["label"], elapsed, result.returncode)
    return result.returncode


def run_pipeline(step_ids: list[str], source: str, mode: str,
                 dry_run: bool, continue_on_error: bool) -> int:
    """Execute steps in order.  Returns 0 on success, 1 if any step failed."""
    env = build_env(mode)
    per_step_args = build_step_args(source)

    succeeded: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []

    for sid in step_ids:
        rc = run_step(sid, per_step_args.get(sid, []), env, dry_run)
        if rc == 0:
            succeeded.append(sid)
        else:
            logger.error("  [%s] %s FAILED (exit %d)", sid, STEPS[sid]["label"], rc)
            failed.append(sid)
            if continue_on_error:
                logger.warning("  --continue-on-error set, proceeding to next step")
                continue
            skipped = [s for s in step_ids if STEP_ORDER.index(s) > STEP_ORDER.index(sid)]
            break

    # Summary
    _print_summary(succeeded, failed, skipped, dry_run)
    return 1 if failed else 0


def _print_summary(succeeded: list[str], failed: list[str], skipped: list[str],
                   dry_run: bool) -> None:
    """Print a compact summary table of step outcomes."""
    header = "DRY-RUN SUMMARY" if dry_run else "PIPELINE SUMMARY"
    logger.info("%s", "=" * 50)
    logger.info("  %s", header)
    logger.info("%s", "-" * 50)
    for sid in STEP_ORDER:
        if sid not in STEPS:
            continue
        label = STEPS[sid]["label"]
        if sid in succeeded:
            logger.info("  [%s] %-12s  OK", sid, label)
        elif sid in failed:
            logger.info("  [%s] %-12s  FAILED", sid, label)
        elif sid in skipped:
            logger.info("  [%s] %-12s  SKIPPED", sid, label)
        elif dry_run:
            logger.info("  [%s] %-12s  (would run)", sid, label)
    logger.info("%s", "-" * 50)
    logger.info("  Total: %d succeeded, %d failed, %d skipped",
                len(succeeded), len(failed), len(skipped))
    logger.info("%s", "=" * 50)


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(verbose: bool, log_file: str | None) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s | %(levelname)-5s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S",
                        handlers=handlers, force=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = build_parser().parse_args()
    setup_logging(args.verbose, args.log_file)

    # Resolve and clamp steps
    try:
        step_ids = resolve_steps(args.steps)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(2)

    step_ids = clamp_steps(step_ids, args.from_step, args.to_step)
    if not step_ids:
        logger.error("No steps selected after applying --from-step / --to-step filters.")
        sys.exit(2)

    logger.info("Pipeline plan: %s", " → ".join(step_ids))
    logger.info("  mode=%s  source=%s  dry_run=%s  continue_on_error=%s",
                args.mode, args.source, args.dry_run, args.continue_on_error)

    rc = run_pipeline(step_ids, args.source, args.mode,
                      args.dry_run, args.continue_on_error)
    sys.exit(rc)


if __name__ == "__main__":
    main()
