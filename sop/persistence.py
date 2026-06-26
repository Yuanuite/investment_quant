"""
Model checkpoint persistence — pickle models + JSON metadata.
Uses pathlib, pickle, json. No external dependencies.
"""

import json
import pickle
from pathlib import Path


def save_checkpoint(model, name: str, metadata: dict, output_dir: str | Path) -> Path:
    """Persist model (pickle) and metadata (JSON) under output_dir/name/.

    Returns the checkpoint directory Path.
    """
    root = Path(output_dir) / name
    root.mkdir(parents=True, exist_ok=True)
    root.joinpath("model.pkl").write_bytes(pickle.dumps(model))
    root.joinpath("metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    return root


def load_checkpoint(name: str, output_dir: str | Path) -> tuple:
    """Load a checkpoint. Returns (model, metadata). Raises FileNotFoundError if missing."""
    root = Path(output_dir) / name
    model = pickle.loads(root.joinpath("model.pkl").read_bytes())
    metadata = json.loads(root.joinpath("metadata.json").read_text())
    return model, metadata


def list_checkpoints(output_dir: str | Path) -> list[dict]:
    """List all checkpoints in output_dir. Each entry: {name, metadata, path}."""
    root = Path(output_dir)
    if not root.is_dir():
        return []
    return sorted(
        (
            {"name": d.name, "metadata": json.loads((d / "metadata.json").read_text()), "path": str(d)}
            for d in root.iterdir()
            if d.is_dir() and (d / "model.pkl").exists() and (d / "metadata.json").exists()
        ),
        key=lambda c: c["name"],
    )
