"""Step 2: 数据清洗。处理缺失值、异常值、对齐时间戳等。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.config import cfg
from sop.schemas import Bar, read_data, write_jsonl, discover_symbols


def clean_bars(bars: list[Bar]) -> list[Bar]:
    """清洗规则：移除价格为0或负的行，保留其余。"""
    cleaned = []
    for b in bars:
        if b.close <= 0 or b.low <= 0:
            continue
        if b.high < b.low:
            b.low, b.high = b.high, b.low
        cleaned.append(b)
    return cleaned


def main():
    raw_dir = Path(cfg.data_dir) / "raw"
    symbols = discover_symbols(str(raw_dir)) or cfg.symbols
    out_dir = Path(cfg.data_dir) / "clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sym in symbols:
        bars = read_data(str(raw_dir / f"{sym.replace('.', '_')}.jsonl"), Bar)
        cleaned = clean_bars(bars)
        write_jsonl(str(out_dir / f"{sym.replace('.', '_')}.jsonl"), cleaned)
        print(f"[02_clean] {sym}: {len(bars)} → {len(cleaned)} bars")


if __name__ == "__main__":
    main()
