#!/usr/bin/env python3
"""One-time migration: convert all .jsonl files under data/ to .parquet.

Usage:
    python scripts/migrate_to_parquet.py           # Convert all, no clean
    python scripts/migrate_to_parquet.py --dry-run # Preview only
    python scripts/migrate_to_parquet.py --clean   # Convert + delete originals
"""
from __future__ import annotations
import sys, os, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sop.schemas import read_jsonl, write_parquet, read_parquet


def _mb(path: str) -> float:
    return os.path.getsize(path) / (1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description="Migrate .jsonl data files to .parquet")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview only, no files changed")
    parser.add_argument("--clean", action="store_true",
                        help="Delete original .jsonl after successful conversion")
    args = parser.parse_args()

    data_dir = Path(__file__).resolve().parent.parent / "data"
    if not data_dir.is_dir():
        print(f"data directory not found: {data_dir}")
        return

    jsonl_files = sorted(data_dir.rglob("*.jsonl"))
    if not jsonl_files:
        print("No .jsonl files found under data/")
        return

    converted = 0
    errors: list[str] = []
    total_before = 0.0
    total_after = 0.0

    for fpath in jsonl_files:
        size_before = _mb(str(fpath))
        total_before += size_before
        parquet_path = fpath.with_suffix(".parquet")

        if args.dry_run:
            print(f"[DRY RUN]  {fpath.name:50s}  {size_before:>8.2f} MB  →  {parquet_path.name}")
            continue

        print(f"  Converting: {fpath.relative_to(data_dir.parent)}  ({size_before:.2f} MB)", end="")

        try:
            items = read_jsonl(str(fpath))
            write_parquet(str(parquet_path), items)

            # Verify round-trip: read parquet, count rows match
            reread = read_parquet(str(parquet_path))
            if len(reread) != len(items):
                raise ValueError(
                    f"Row count mismatch: original={len(items)}, parquet={len(reread)}"
                )

            size_after = _mb(str(parquet_path))
            total_after += size_after

            print(f"  →  {size_after:.2f} MB  ({len(items)} rows, verified)")

            if args.clean:
                fpath.unlink()
                print(f"         Deleted: {fpath.name}")

            converted += 1

        except Exception as e:
            print(f"  ERROR: {e}")
            errors.append(str(fpath))

    # Summary
    if args.dry_run:
        print(f"\n[DRY RUN]  {len(jsonl_files)} files would be converted  ({total_before:.2f} MB total)")
        return

    print()
    print(f"  Converted: {converted} / {len(jsonl_files)} files")
    if errors:
        print(f"  Errors:    {len(errors)}")
        for ep in errors:
            print(f"             {ep}")
    if converted:
        saved = total_before - total_after
        print(f"  Size:      {total_before:.2f} MB  →  {total_after:.2f} MB  ({saved:.2f} MB saved, "
              f"{saved / total_before * 100:.1f}% reduction)")


if __name__ == "__main__":
    main()
