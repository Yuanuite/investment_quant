"""
indicators.py — Pure NumPy Technical Analysis Indicators

Port of MyTT (My Technical Indicators), mimicking TongDaXin formula syntax.
Zero dependencies beyond numpy. Fully vectorized where possible; recursive
operations (EMA, SMA, DMA, etc.) use efficient O(n) loops.

Usage:
    import numpy as np
    close = np.random.randn(100).cumsum() + 100
    dif, dea, macd_hist = MACD(close)
"""

from __future__ import annotations

import numpy as np


# =====================================================================
#   Helpers
# =====================================================================

def _rolling(a: np.ndarray, window: int) -> np.ndarray:
    """Sliding window view of a 1-D array (only used when N > 1)."""
    try:
        return np.lib.stride_tricks.sliding_window_view(a, window)
    except AttributeError:
        shape = (a.size - window + 1, window)
        strides = (a.strides[0], a.strides[0])
        return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)


# =====================================================================
#   Level 0 — Core Primitives
# =====================================================================

# -- Utilities --------------------------------------------------------

def RD(N: np.ndarray, D: int = 3) -> np.ndarray:
    """Round to D decimal places."""
    return np.round(N, D)


def ABS(S: np.ndarray) -> np.ndarray:
    """Element-wise absolute value."""
    return np.abs(S)


def LN(S: np.ndarray) -> np.ndarray:
    """Element-wise natural logarithm."""
    return np.log(S)


def POW(S: np.ndarray, N: float) -> np.ndarray:
    """Element-wise S raised to power N."""
    return np.power(S, N)


def SQRT(S: np.ndarray) -> np.ndarray:
    """Element-wise square root."""
    return np.sqrt(S)


def MAX(S1: np.ndarray | float, S2: np.ndarray | float) -> np.ndarray:
    """Element-wise maximum of S1 and S2."""
    return np.maximum(S1, S2)


def MIN(S1: np.ndarray | float, S2: np.ndarray | float) -> np.ndarray:
    """Element-wise minimum of S1 and S2."""
    return np.minimum(S1, S2)


def IF(cond: np.ndarray | bool, a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Element-wise select: return a where cond is Truthy, else b."""
    return np.where(cond, a, b)


# -- Data Manipulation ------------------------------------------------

def REF(S: np.ndarray, N: int = 1) -> np.ndarray:
    """Shift forward N periods (values from N bars ago). Pads with NaN."""
    S = np.asarray(S, dtype=np.float64)
    if N == 0:
        return S.copy()
    if N >= len(S):
        return np.full_like(S, np.nan)
    out = np.empty_like(S)
    out[:N] = np.nan
    out[N:] = S[:-N]
    return out


def DIFF(S: np.ndarray, N: int = 1) -> np.ndarray:
    """Difference over N periods: S[t] - S[t-N]. Pads with NaN."""
    S = np.asarray(S, dtype=np.float64)
    if N >= len(S):
        return np.full_like(S, np.nan)
    out = np.empty_like(S)
    out[:N] = np.nan
    out[N:] = S[N:] - S[:-N]
    return out


def SUM(S: np.ndarray, N: int) -> np.ndarray:
    """Rolling sum over N periods.  N == 0  =>  cumulative sum."""
    S = np.asarray(S, dtype=np.float64)
    if N == 0:
        return np.cumsum(S)
    if N > len(S):
        return np.full_like(S, np.nan)
    out = np.full_like(S, np.nan)
    out[N - 1:] = np.convolve(S, np.ones(N, dtype=np.float64), mode='valid')
    return out


def STD(S: np.ndarray, N: int) -> np.ndarray:
    """Rolling population standard deviation (ddof=0) over N periods."""
    S = np.asarray(S, dtype=np.float64)
    if N <= 1 or N > len(S):
        return np.full_like(S, np.nan)
    out = np.full_like(S, np.nan)
    out[N - 1:] = _rolling(S, N).std(axis=1, ddof=0)
    return out


def HHV(S: np.ndarray, N: int) -> np.ndarray:
    """Highest value over N lookback periods. Pads with NaN."""
    S = np.asarray(S, dtype=np.float64)
    if N <= 1:
        return S.copy() if N == 1 else np.full_like(S, np.nan)
    if N > len(S):
        out = np.full_like(S, np.nan)
        if len(S):
            out[-1] = np.nanmax(S)
        return out
    out = np.full_like(S, np.nan)
    out[N - 1:] = _rolling(S, N).max(axis=1)
    return out


def LLV(S: np.ndarray, N: int) -> np.ndarray:
    """Lowest value over N lookback periods. Pads with NaN."""
    S = np.asarray(S, dtype=np.float64)
    if N <= 1:
        return S.copy() if N == 1 else np.full_like(S, np.nan)
    if N > len(S):
        out = np.full_like(S, np.nan)
        if len(S):
            out[-1] = np.nanmin(S)
        return out
    out = np.full_like(S, np.nan)
    out[N - 1:] = _rolling(S, N).min(axis=1)
    return out


# -- Moving Averages --------------------------------------------------

def MA(S: np.ndarray, N: int) -> np.ndarray:
    """Simple Moving Average over N periods."""
    S = np.asarray(S, dtype=np.float64)
    if N <= 1:
        return S.copy() if N == 1 else np.full_like(S, np.nan)
    if N > len(S):
        return np.full_like(S, np.nan)
    out = np.full_like(S, np.nan)
    out[N - 1:] = np.convolve(S, np.ones(N, dtype=np.float64) / N, mode='valid')
    return out


def _recursive_ma(S: np.ndarray, alpha: float) -> np.ndarray:
    """Internal helper: recursive MA (used by EMA, SMA, etc.)."""
    out = np.empty_like(S)
    valid = np.where(np.isfinite(S))[0]
    if len(valid) == 0:
        return np.full_like(S, np.nan)
    start = valid[0]
    out[:start] = np.nan
    out[start] = S[start]
    for i in range(start + 1, len(S)):
        if not np.isfinite(S[i]):
            out[i] = out[i - 1]  # carry forward through NaN
        else:
            out[i] = alpha * S[i] + (1.0 - alpha) * out[i - 1]
    return out


def EMA(S: np.ndarray, N: int) -> np.ndarray:
    """Exponential Moving Average.  alpha = 2 / (N + 1)."""
    return _recursive_ma(np.asarray(S, dtype=np.float64), 2.0 / (N + 1))


def SMA(S: np.ndarray, N: int, M: int = 1) -> np.ndarray:
    """Smoothed (Chinese) Moving Average.  alpha = M / N."""
    return _recursive_ma(np.asarray(S, dtype=np.float64), M / N)


def WMA(S: np.ndarray, N: int) -> np.ndarray:
    """Weighted Moving Average. Most recent bar has weight N."""
    S = np.asarray(S, dtype=np.float64)
    if N <= 1:
        return S.copy() if N == 1 else np.full_like(S, np.nan)
    if N > len(S):
        return np.full_like(S, np.nan)
    kernel = np.arange(N, 0, -1, dtype=np.float64)
    kernel /= kernel.sum()
    out = np.full_like(S, np.nan)
    out[N - 1:] = np.convolve(S, kernel, mode='valid')
    return out


def DMA(S: np.ndarray, A: np.ndarray | float) -> np.ndarray:
    """Dynamic Moving Average.  Alpha is A (scalar or per-bar array)."""
    S = np.asarray(S, dtype=np.float64)
    A_arr = np.broadcast_to(np.asarray(A, dtype=np.float64), S.shape).copy()
    A_arr = np.where(np.isfinite(A_arr), A_arr, 1.0)
    out = np.empty_like(S)
    valid = np.where(np.isfinite(S))[0]
    if len(valid) == 0:
        return np.full_like(S, np.nan)
    start = valid[0]
    out[:start] = np.nan
    out[start] = S[start]
    for i in range(start + 1, len(S)):
        if not np.isfinite(S[i]):
            out[i] = out[i - 1]
        else:
            a = A_arr[i]
            out[i] = a * S[i] + (1.0 - a) * out[i - 1]
    return out


# -- Statistical ------------------------------------------------------

def AVEDEV(S: np.ndarray, N: int) -> np.ndarray:
    """Mean absolute deviation over N periods."""
    S = np.asarray(S, dtype=np.float64)
    if N <= 1 or N > len(S):
        return np.full_like(S, np.nan)
    windows = _rolling(S, N)
    means = windows.mean(axis=1)
    out = np.full_like(S, np.nan)
    out[N - 1:] = np.abs(windows - means[:, None]).mean(axis=1)
    return out


def SLOPE(S: np.ndarray, N: int) -> np.ndarray:
    """Linear regression slope over N periods."""
    S = np.asarray(S, dtype=np.float64)
    if N <= 1 or N > len(S):
        return np.full_like(S, np.nan)
    x = np.arange(N, dtype=np.float64)
    xm = x.mean()
    denom = ((x - xm) ** 2).sum()
    windows = _rolling(S, N)
    ym = windows.mean(axis=1)
    out = np.full_like(S, np.nan)
    out[N - 1:] = np.dot(windows - ym[:, None], x - xm) / denom
    return out


def FORCAST(S: np.ndarray, N: int) -> np.ndarray:
    """Linear regression forecast (predicted value at current period)."""
    S = np.asarray(S, dtype=np.float64)
    if N <= 1 or N > len(S):
        return np.full_like(S, np.nan)
    x = np.arange(N, dtype=np.float64)
    xm = x.mean()
    denom = ((x - xm) ** 2).sum()
    windows = _rolling(S, N)
    ym = windows.mean(axis=1)
    slope = np.dot(windows - ym[:, None], x - xm) / denom
    out = np.full_like(S, np.nan)
    out[N - 1:] = ym + slope * (N - 1.0 - xm)
    return out


# -- Signal Detection -------------------------------------------------

def CROSS(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True where *a* crosses **above** *b* (a was <= b, now a > b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = np.empty(len(a), dtype=bool)
    out[0] = False
    out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return out


def COUNT(S: np.ndarray, N: int) -> np.ndarray:
    """Count of non-zero (True) values over N periods.  Alias for SUM."""
    return SUM(S, N)


def EVERY(S: np.ndarray, N: int) -> np.ndarray:
    """True if every value is non-zero over N periods."""
    return SUM(S, N) >= N


def EXIST(S: np.ndarray, N: int) -> np.ndarray:
    """True if any value is non-zero over N periods."""
    return SUM(S, N) > 0


def BARSLAST(S: np.ndarray) -> np.ndarray:
    """Bars (periods) since the most recent non-zero (True) value."""
    S = np.asarray(S)
    n = len(S)
    out = np.empty(n, dtype=np.int64)
    cnt = 0
    for i in range(n):
        if S[i]:
            cnt = 0
        else:
            cnt += 1
        out[i] = cnt
    return out


def BARSLASTCOUNT(S: np.ndarray) -> np.ndarray:
    """Consecutive non-zero count since the most recent zero (False) value."""
    S = np.asarray(S)
    n = len(S)
    out = np.empty(n, dtype=np.int64)
    cnt = 0
    for i in range(n):
        if S[i]:
            cnt += 1
        else:
            cnt = 0
        out[i] = cnt
    return out


def LONGCROSS(a: np.ndarray, b: np.ndarray, N: int) -> np.ndarray:
    """a crosses above b after staying below for N-1 consecutive periods."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = len(a)
    out = np.zeros(n, dtype=bool)
    if N < 2 or N > n:
        return out
    below = a < b
    # Every N-element window: first N-1 checks below, last checks above
    windows = _rolling(below, N)
    stayed_below = windows[:, :-1].all(axis=1)
    now_above = a[N - 1:] > b[N - 1:]
    out[N - 1:] = stayed_below & now_above
    return out


# =====================================================================
#   Level 1 — Full Indicators
# =====================================================================

def MACD(close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MACD → (DIF, DEA, MACD_hist).

    DIF = EMA(fast) - EMA(slow)
    DEA = EMA(DIF, signal)
    MACD_hist = 2 * (DIF - DEA)
    """
    dif = EMA(close, fast) - EMA(close, slow)
    dea = EMA(dif, signal)
    macd = (dif - dea) * 2.0
    return RD(dif), RD(dea), RD(macd)


def KDJ(close: np.ndarray, high: np.ndarray, low: np.ndarray,
        N: int = 9, M1: int = 3, M2: int = 3
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KDJ → (K, D, J).  Stochastic oscillator."""
    hhv_val = HHV(high, N)
    llv_val = LLV(low, N)
    rsv = np.where(hhv_val != llv_val,
                   (close - llv_val) / (hhv_val - llv_val) * 100, 50.0)
    K = EMA(rsv, M1 * 2 - 1)
    D = EMA(K, M2 * 2 - 1)
    J = K * 3.0 - D * 2.0
    return K, D, J


def RSI(close: np.ndarray, N1: int = 6, N2: int = 12, N3: int = 24
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RSI at three periods → (RSI_N1, RSI_N2, RSI_N3)."""
    dif = DIFF(close)
    up = np.where(dif > 0, dif, 0.0)
    dn = np.where(dif < 0, -dif, 0.0)
    abs_dif = np.abs(dif)
    def _rsi(up_arr, abs_arr, n):
        sma_up = SMA(up_arr, n)
        sma_abs = SMA(abs_arr, n)
        return np.where(sma_abs != 0, sma_up / sma_abs * 100, 50.0)
    return RD(_rsi(up, abs_dif, N1)), RD(_rsi(up, abs_dif, N2)), RD(_rsi(up, abs_dif, N3))


def WR(close: np.ndarray, high: np.ndarray, low: np.ndarray, N: int = 10, N1: int = 6
       ) -> tuple[np.ndarray, np.ndarray]:
    """Williams %R → (WR_N, WR_N1)."""
    def _wr(c, h, l, n):
        hhv_val = HHV(h, n)
        llv_val = LLV(l, n)
        denom = hhv_val - llv_val
        return np.where(denom != 0, (hhv_val - c) / denom * 100, 0.0)
    return RD(_wr(close, high, low, N)), RD(_wr(close, high, low, N1))


def BIAS(close: np.ndarray, L1: int = 6, L2: int = 12, L3: int = 24
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bias (deviation from MA) at three periods."""
    def _bias(c, n):
        ma = MA(c, n)
        return np.where(ma != 0, (c - ma) / ma * 100, 0.0)
    return RD(_bias(close, L1)), RD(_bias(close, L2)), RD(_bias(close, L3))


def BOLL(close: np.ndarray, N: int = 20, P: float = 2.0
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger Bands → (upper, mid, lower)."""
    mid = MA(close, N)
    std = STD(close, N)
    upper = mid + std * P
    lower = mid - std * P
    return RD(upper), RD(mid), RD(lower)


def PSY(close: np.ndarray, N: int = 12) -> np.ndarray:
    """Psychological Line: COUNT(close > REF(close,1), N) / N * 100."""
    up = close > REF(close, 1)
    return RD(COUNT(up, N) / N * 100)


def CCI(close: np.ndarray, high: np.ndarray, low: np.ndarray, N: int = 14
        ) -> np.ndarray:
    """Commodity Channel Index."""
    tp = (high + low + close) / 3.0
    return (tp - MA(tp, N)) / (0.015 * AVEDEV(tp, N))


def ATR(close: np.ndarray, high: np.ndarray, low: np.ndarray, N: int = 14
        ) -> np.ndarray:
    """Average True Range."""
    tr = MAX(high - low,
             MAX(np.abs(REF(close, 1) - high), np.abs(REF(close, 1) - low)))
    return MA(tr, N)


def BBI(close: np.ndarray, M1: int = 3, M2: int = 6, M3: int = 12, M4: int = 20
        ) -> np.ndarray:
    """Bull and Bear Index: average of MA(M1), MA(M2), MA(M3), MA(M4)."""
    return (MA(close, M1) + MA(close, M2) + MA(close, M3) + MA(close, M4)) / 4.0


def DMI(close: np.ndarray, high: np.ndarray, low: np.ndarray,
        N: int = 14, M: int = 6
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """DMI → (PDI, MDI, ADX, ADXR).  Directional Movement Index."""
    tr = SUM(MAX(high - low,
                 MAX(np.abs(high - REF(close, 1)),
                     np.abs(low - REF(close, 1)))), N)
    hd = high - REF(high, 1)
    ld = REF(low, 1) - low
    dmp = SUM(IF((hd > 0) & (hd > ld), hd, 0.0), N)
    dmm = SUM(IF((ld > 0) & (ld > hd), ld, 0.0), N)
    pdi = np.where(tr != 0, dmp * 100.0 / tr, 0.0)
    mdi = np.where(tr != 0, dmm * 100.0 / tr, 0.0)
    adx = MA(np.where(pdi + mdi != 0,
                      np.abs(mdi - pdi) / (pdi + mdi) * 100, 0.0), M)
    adxr = (adx + REF(adx, M)) / 2.0
    return pdi, mdi, adx, adxr


def TRIX(close: np.ndarray, N: int = 12, M: int = 9
         ) -> tuple[np.ndarray, np.ndarray]:
    """TRIX → (TRIX, TRMA).  Triple-smoothed exponential oscillator."""
    tr = EMA(EMA(EMA(close, N), N), N)
    trix = np.where(REF(tr, 1) != 0, (tr - REF(tr, 1)) / REF(tr, 1) * 100, 0.0)
    trma = MA(trix, M)
    return RD(trix), RD(trma)


def VR(close: np.ndarray, vol: np.ndarray, N: int = 26) -> np.ndarray:
    """Volume Ratio.  sum(up volume) / sum(down volume) * 100."""
    lc = REF(close, 1)
    up_vol = np.where(close > lc, vol, 0.0)
    dn_vol = np.where(close <= lc, vol, 0.0)
    sum_dn = SUM(dn_vol, N)
    return RD(np.where(sum_dn != 0, SUM(up_vol, N) / sum_dn * 100, 0.0))


def OBV(close: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """On Balance Volume.  Cumulative signed volume / 10000."""
    chg = np.where(close > REF(close, 1), vol,
                   np.where(close < REF(close, 1), -vol, 0.0))
    return np.cumsum(chg) / 10000.0


def ROC(close: np.ndarray, N: int = 12) -> np.ndarray:
    """Rate of Change: (close - REF(close, N)) / REF(close, N) * 100."""
    lc = REF(close, N)
    return RD(np.where(lc != 0, (close - lc) / lc * 100, 0.0))


def MTM(close: np.ndarray, N: int = 12) -> np.ndarray:
    """Momentum: close - REF(close, N)."""
    return close - REF(close, N)


def EXPMA(close: np.ndarray, N1: int = 12, N2: int = 50
          ) -> tuple[np.ndarray, np.ndarray]:
    """Exponential MA at two periods → (EMA12, EMA50)."""
    return EMA(close, N1), EMA(close, N2)


def SAR(high: np.ndarray, low: np.ndarray,
        step: float = 2.0, max_step: float = 20.0) -> np.ndarray:
    """Parabolic SAR (stop-and-reverse)."""
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    n = len(high)
    out = np.full(n, np.nan)
    if n < 2:
        return out

    af_step = step / 100.0
    af_max = max_step / 100.0

    bull = high[0] <= high[1]
    af = af_step
    ep = high[0] if bull else low[0]
    out[0] = low[0] if bull else high[0]

    for i in range(1, n):
        # Update extreme point and acceleration factor
        if bull:
            if high[i] > ep:
                ep = high[i]
                af = min(af + af_step, af_max)
        else:
            if low[i] < ep:
                ep = low[i]
                af = min(af + af_step, af_max)

        # SAR value
        out[i] = out[i - 1] + af * (ep - out[i - 1])

        # SAR correction — do not let SAR penetrate recent prices
        if bull:
            out[i] = max(out[i - 1],
                         min(out[i], low[i - 1] if i >= 1 else low[i],
                             low[i]))
        else:
            out[i] = min(out[i - 1],
                         max(out[i], high[i - 1] if i >= 1 else high[i],
                             high[i]))

        # Trend reversal
        if bull and low[i] < out[i]:
            bull = False
            ep = low[i]
            af = af_step
            out[i] = max(high[i - 1] if i >= 1 else high[i], high[i])
        elif not bull and high[i] > out[i]:
            bull = True
            ep = high[i]
            af = af_step
            out[i] = min(low[i - 1] if i >= 1 else low[i], low[i])

    return out


def XSII(close: np.ndarray, high: np.ndarray, low: np.ndarray,
         N: int = 6, M: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """A simplified XS-II channel → (upper, lower).

    Upper = (1 + M/100) * DD, Lower = (1 - M/100) * DD,
    where DD is the dynamic MA of typical price driven by price deviation CC.
    """
    tp = (2.0 * close + high + low) / 4.0
    aa = MA(tp, 5)
    ma20 = MA(close, 20)
    denom = np.where(ma20 != 0, ma20, np.nan)
    cc = np.abs(tp - ma20) / denom
    # Replace NaN in cc with 0 so DMA doesn't break
    cc_clean = np.nan_to_num(cc, nan=1.0)
    dd = DMA(close, cc_clean)
    upper = (1.0 + M / 100.0) * dd
    lower = (1.0 - M / 100.0) * dd
    return upper, lower


# =====================================================================
#   Batch Helper
# =====================================================================

def compute_all(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                volume: np.ndarray) -> dict[str, np.ndarray]:
    """Compute every indicator and return as a flat dict.

    Convenient for batch factor generation / research backtesting.
    """
    d: dict[str, np.ndarray] = {}

    # Level 0 — useful series for downstream
    d['MA_5'] = MA(close, 5)
    d['MA_10'] = MA(close, 10)
    d['MA_20'] = MA(close, 20)
    d['MA_60'] = MA(close, 60)
    d['EMA_12'] = EMA(close, 12)
    d['EMA_26'] = EMA(close, 26)

    # Level 1 — full indicators
    dif, dea, macd_hist = MACD(close)
    d['MACD_DIF'] = dif
    d['MACD_DEA'] = dea
    d['MACD_HIST'] = macd_hist

    k, dd, j = KDJ(close, high, low)
    d['KDJ_K'] = k
    d['KDJ_D'] = dd
    d['KDJ_J'] = j

    r6, r12, r24 = RSI(close)
    d['RSI_6'] = r6
    d['RSI_12'] = r12
    d['RSI_24'] = r24

    wr10, wr6 = WR(close, high, low)
    d['WR_10'] = wr10
    d['WR_6'] = wr6

    b6, b12, b24 = BIAS(close)
    d['BIAS_6'] = b6
    d['BIAS_12'] = b12
    d['BIAS_24'] = b24

    boll_u, boll_m, boll_l = BOLL(close)
    d['BOLL_UPPER'] = boll_u
    d['BOLL_MID'] = boll_m
    d['BOLL_LOWER'] = boll_l

    d['PSY'] = PSY(close)
    d['CCI'] = CCI(close, high, low)
    d['ATR'] = ATR(close, high, low)
    d['BBI'] = BBI(close)

    pdi, mdi, adx, adxr = DMI(close, high, low)
    d['DMI_PDI'] = pdi
    d['DMI_MDI'] = mdi
    d['DMI_ADX'] = adx
    d['DMI_ADXR'] = adxr

    trix, trma = TRIX(close)
    d['TRIX'] = trix
    d['TRMA'] = trma

    d['VR'] = VR(close, volume)
    d['OBV'] = OBV(close, volume)
    d['ROC'] = ROC(close)
    d['MTM'] = MTM(close)
    d['SAR'] = SAR(high, low)

    e12, e50 = EXPMA(close)
    d['EXPMA_12'] = e12
    d['EXPMA_50'] = e50

    xsii_u, xsii_l = XSII(close, high, low)
    d['XSII_UPPER'] = xsii_u
    d['XSII_LOWER'] = xsii_l

    return d


# =====================================================================
#   Demo
# =====================================================================

if __name__ == '__main__':
    rng = np.random.default_rng(42)
    n = 120
    # Simulate price series with random walk
    returns = rng.normal(0, 1, n) * 0.02
    close = 100 * np.exp(np.cumsum(returns))
    high = close * (1 + rng.uniform(0, 0.03, n))
    low = close * (1 - rng.uniform(0, 0.03, n))
    volume = rng.integers(10000, 100000, n).astype(np.float64)

    print("=== Demo: 5 Key Indicators ===")
    print()

    # 1. MACD
    dif, dea, hist = MACD(close)
    print(f"MACD  (last 5)  DIF:    {['{:.2f}'.format(v) for v in dif[-5:]]}")
    print(f"                   DEA:    {['{:.2f}'.format(v) for v in dea[-5:]]}")
    print(f"                   HIST:   {['{:.2f}'.format(v) for v in hist[-5:]]}")
    print()

    # 2. KDJ
    k, d, j = KDJ(close, high, low)
    print(f"KDJ   (last 5)  K:      {['{:.2f}'.format(v) for v in k[-5:]]}")
    print(f"                   D:      {['{:.2f}'.format(v) for v in d[-5:]]}")
    print(f"                   J:      {['{:.2f}'.format(v) for v in j[-5:]]}")
    print()

    # 3. RSI (6, 12, 24)
    r6, r12, r24 = RSI(close)
    print(f"RSI   (last 5)  RSI_6:  {['{:.2f}'.format(v) for v in r6[-5:]]}")
    print(f"                   RSI_12: {['{:.2f}'.format(v) for v in r12[-5:]]}")
    print(f"                   RSI_24: {['{:.2f}'.format(v) for v in r24[-5:]]}")
    print()

    # 4. BOLL
    upper, mid, lower = BOLL(close)
    print(f"BOLL  (last 5)  UPPER:  {['{:.2f}'.format(v) for v in upper[-5:]]}")
    print(f"                   MID:    {['{:.2f}'.format(v) for v in mid[-5:]]}")
    print(f"                   LOWER:  {['{:.2f}'.format(v) for v in lower[-5:]]}")
    print()

    # 5. SMA (Chinese variant)
    sma10 = SMA(close, 10, 2)
    ma10 = MA(close, 10)
    print(f"SMA/MA (last 5) SMA_10: {['{:.4f}'.format(v) for v in sma10[-5:]]}")
    print(f"                   MA_10:  {['{:.4f}'.format(v) for v in ma10[-5:]]}")
    print()

    # Batch
    all_indicators = compute_all(close, high, low, volume)
    print(f"compute_all returned {len(all_indicators)} series:")
    for k, v in all_indicators.items():
        print(f"  {k:>20s}  shape={v.shape}  "
              f"last={v[-1]:.4f}" if not np.isnan(v[-1]) else
              f"  {k:>20s}  shape={v.shape}  last=NaN")
