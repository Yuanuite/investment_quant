"""Tree-based Alpha using LightGBM or XGBoost for point-in-time prediction.

Trains on historical FactorRow data to predict forward returns.
Supports incremental refitting and model persistence via pickle.
Defaults to no-signal (None) if neither library is available.
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

from alphas.base import BaseAlpha
from sop.config import ROOT
from sop.schemas import FactorRow, AlphaSignal

# ---------------------------------------------------------------------------
# try/except import pattern — zero external dependency hard requirement
# ---------------------------------------------------------------------------
LGBM_AVAILABLE = False
XGB_AVAILABLE = False
lgb = None
xgb = None

try:
    import lightgbm as _lgb

    lgb = _lgb
    LGBM_AVAILABLE = True
except ImportError:
    pass

try:
    import xgboost as _xgb

    xgb = _xgb
    XGB_AVAILABLE = True
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

_BASE_FEATURE_FIELDS: tuple[str, ...] = (
    "close", "volume", "sma_20", "sma_60",
    "volatility_20", "rsi_14", "bb_upper", "bb_lower",
)


def _extract_features(row: FactorRow, extra_keys: list[str] | None = None) -> list[float]:
    """Convert a FactorRow into a flat, deterministic feature vector.

    Base features (8) come from the named FactorRow fields.  Extra features
    are drawn from ``row.extra`` using *extra_keys* (sorted) so the vector
    shape is stable across rows.  When *extra_keys* is None, only base
    features are returned.
    """
    base = [getattr(row, f) for f in _BASE_FEATURE_FIELDS]
    if extra_keys:
        base.extend(row.extra.get(k, 0.0) for k in extra_keys)
    return base


# ---------------------------------------------------------------------------
# TreeAlpha
# ---------------------------------------------------------------------------

class TreeAlpha(BaseAlpha):
    """Tree-based ML alpha that learns factor -> forward-return relationships.

    Uses LightGBM (``model_type="lgb"``, the default) or XGBoost
    (``model_type="xgb"``).  When neither library is installed every call to
    ``generate()`` returns ``None`` (no signal).

    Parameters
    ----------
    model_dir:
        Directory for persisting the trained model via pickle.  Defaults to
        ``<project_root>/models``.
    model_type:
        ``"lgb"`` for LightGBM or ``"xgb"`` for XGBoost.
    min_train_samples:
        Minimum number of labelled training rows before fitting.
    forward_window:
        Number of periods to look ahead when computing the label
        (forward return).  Default 1.
    retrain_every:
        Retrain only after this many *new* history rows have accumulated
        since the last fit.  Prevents re-fitting on every tick.
    prediction_threshold:
        Minimum absolute predicted return to emit a signal.  Below this
        threshold ``generate()`` returns ``None``.
    """

    name = "tree"

    def __init__(
        self,
        *,
        model_dir: str = "",
        model_type: str = "lgb",
        min_train_samples: int = 100,
        forward_window: int = 1,
        retrain_every: int = 20,
        prediction_threshold: float = 0.005,
    ):
        self.model_dir = Path(model_dir) if model_dir else ROOT / "models"
        self.model_type = model_type
        self.min_train_samples = min_train_samples
        self.forward_window = forward_window
        self.retrain_every = retrain_every
        self.prediction_threshold = prediction_threshold

        self._model = None
        self._feature_keys: list[str] = []
        self._last_train_size: int = 0
        self._model_path = self.model_dir / f"tree_alpha_{model_type}.pkl"

        if self._library_available():
            self._load_model()

    # ------------------------------------------------------------------
    # library gating
    # ------------------------------------------------------------------

    def _library_available(self) -> bool:
        if self.model_type == "lgb":
            return LGBM_AVAILABLE
        if self.model_type == "xgb":
            return XGB_AVAILABLE
        return False

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def _save_model(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        data = {"model": self._model, "feature_keys": self._feature_keys}
        with open(self._model_path, "wb") as f:
            pickle.dump(data, f)

    def _load_model(self) -> None:
        if not self._model_path.exists():
            return
        try:
            with open(self._model_path, "rb") as f:
                data = pickle.load(f)
            self._model = data.get("model")
            self._feature_keys = data.get("feature_keys", [])
        except Exception:
            self._model = None
            self._feature_keys = []

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------

    def _collect_extra_keys(self, history: list[FactorRow]) -> list[str]:
        keys: set[str] = set()
        for row in history:
            keys.update(row.extra.keys())
        return sorted(keys)

    def _build_training_data(
        self, history: list[FactorRow],
    ) -> tuple[list[list[float]], list[float]] | tuple[None, None]:
        """Build (X, y) from point-in-time history grouped by symbol.

        Label = forward return from row[t] to row[t + forward_window],
        computed within each symbol's own time series to avoid look-ahead
        bias.  Outliers (|return| > 50 %) are dropped.
        """
        by_symbol: dict[str, list[FactorRow]] = defaultdict(list)
        for r in history:
            by_symbol[r.symbol].append(r)

        self._feature_keys = self._collect_extra_keys(history)

        X: list[list[float]] = []
        y: list[float] = []
        fw = self.forward_window

        for symbol_rows in by_symbol.values():
            n = len(symbol_rows)
            if n < fw + 1:
                continue
            for i in range(n - fw):
                row_t = symbol_rows[i]
                row_t1 = symbol_rows[i + fw]
                if row_t.close <= 0:
                    continue
                fwd_return = (row_t1.close - row_t.close) / row_t.close
                if abs(fwd_return) > 0.5:
                    continue
                X.append(_extract_features(row_t, self._feature_keys))
                y.append(fwd_return)

        if len(X) < self.min_train_samples:
            return None, None
        return X, y

    def _fit_model(self, X: list[list[float]], y: list[float]) -> bool:
        if not self._library_available():
            return False

        n = len(X)
        n_estimators = min(100, max(10, n // 2))

        if self.model_type == "lgb":
            self._model = lgb.LGBMRegressor(
                n_estimators=n_estimators,
                max_depth=5,
                num_leaves=31,
                learning_rate=0.05,
                random_state=42,
                verbose=-1,
            )
        elif self.model_type == "xgb":
            self._model = xgb.XGBRegressor(
                n_estimators=n_estimators,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
                verbosity=0,
            )
        else:
            return False

        self._model.fit(X, y)
        self._last_train_size = len(X)
        self._save_model()
        return True

    def _maybe_retrain(self, history: list[FactorRow]) -> None:
        """Retrain if enough new data has arrived since the last fit."""
        if not self._library_available():
            return
        n = len(history)
        if n < self.min_train_samples:
            return
        if (self._model is not None
                and n - self._last_train_size < self.retrain_every):
            return

        X, y = self._build_training_data(history)
        if X is not None:
            self._fit_model(X, y)

    # ------------------------------------------------------------------
    # prediction
    # ------------------------------------------------------------------

    def _predict(self, row: FactorRow) -> float | None:
        """Return predicted forward return for a single row, or None."""
        if self._model is None:
            return None
        try:
            features = _extract_features(row, self._feature_keys)
            return float(self._model.predict([features])[0])
        except Exception:
            return None

    # ------------------------------------------------------------------
    # BaseAlpha interface
    # ------------------------------------------------------------------

    def generate(self, row: FactorRow, history: list[FactorRow]) -> AlphaSignal | None:
        """Generate a trading signal using the tree model.

        Returns ``None`` when:
        - The ML library is not available.
        - The model has not been trained yet (insufficient history).
        - The predicted return is below ``prediction_threshold``.
        """
        if not self._library_available():
            return None

        self._maybe_retrain(history)

        pred = self._predict(row)
        if pred is None:
            return None
        if abs(pred) < self.prediction_threshold:
            return None

        risk = max(row.volatility_20, 0.005)
        side = "buy" if pred > 0 else "sell"
        conf = min(abs(pred) / (self.prediction_threshold * 5), 0.8)
        score = (abs(pred) / risk) * conf

        return AlphaSignal(
            symbol=row.symbol,
            timestamp=row.timestamp,
            side=side,
            expected_return=pred,
            confidence=conf,
            model_name=self.name,
            reason=f"tree_pred_{self.model_type}",
            score=score,
            risk_estimate=risk,
        )

    def __repr__(self) -> str:
        lib = "lgb" if self.model_type == "lgb" else "xgb"
        avail = "ready" if self._library_available() else "unavailable"
        return f"TreeAlpha({lib}, {avail}, trained={self._model is not None})"
