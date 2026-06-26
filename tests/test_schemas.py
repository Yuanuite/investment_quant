"""Round-trip serialization tests for sop.schemas dataclasses."""
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from sop.schemas import (
    AlphaSignal,
    BacktestResult,
    Bar,
    FactorRow,
    FundamentalRow,
    TurnoverRecord,
    discover_symbols,
    read_jsonl,
    write_jsonl,
)


class TestBarRoundTrip(unittest.TestCase):
    def test_create_to_dict_from_dict_verify(self):
        bar = Bar(symbol="sh.600000", timestamp="2024-01-03T09:30:00",
                  open=10.0, high=10.5, low=9.8, close=10.2, volume=1_000_000.0)
        d = asdict(bar)
        bar2 = Bar.from_dict(d)
        for field in Bar.__slots__:
            self.assertEqual(getattr(bar, field), getattr(bar2, field))

    def test_from_dict_ignores_extra_keys(self):
        d = {"symbol": "sz.000001", "timestamp": "2024-06-25T10:00:00",
             "open": 15.0, "high": 16.0, "low": 14.5, "close": 15.8,
             "volume": 500_000.0, "extra_garbage": 999}
        bar = Bar.from_dict(d)
        self.assertEqual(bar.symbol, "sz.000001")
        self.assertEqual(bar.close, 15.8)

    def test_jsonl_roundtrip(self):
        bars = [
            Bar(symbol="sh.600000", timestamp="2024-01-03T09:30:00",
                open=10.0, high=10.5, low=9.8, close=10.2, volume=1_000_000.0),
            Bar(symbol="sz.000001", timestamp="2024-01-03T09:30:00",
                open=15.0, high=16.0, low=14.5, close=15.8, volume=500_000.0),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, bars)

        try:
            rows = read_jsonl(path, Bar)
            self.assertEqual(len(rows), 2)
            for orig, restored in zip(bars, rows):
                for field in Bar.__slots__:
                    self.assertEqual(getattr(orig, field), getattr(restored, field),
                                     f"field {field} mismatch")
        finally:
            Path(path).unlink(missing_ok=True)

    def test_jsonl_roundtrip_as_dict_readback(self):
        """read_jsonl without cls returns plain dicts, verify they match asdict output."""
        bar = Bar(symbol="sh.600000", timestamp="2024-01-03T09:30:00",
                  open=10.0, high=10.5, low=9.8, close=10.2, volume=1_000_000.0)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, [bar])

        try:
            rows = read_jsonl(path)  # no cls — raw dicts
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0], asdict(bar))
        finally:
            Path(path).unlink(missing_ok=True)


class TestFactorRowRoundTrip(unittest.TestCase):
    def test_create_with_extra_fields_jsonl_roundtrip(self):
        extra = {"sentiment_score": 0.75, "momentum_rank": 3.0}
        row = FactorRow(symbol="sh.600000", timestamp="2024-06-25",
                        close=12.5, volume=2_000_000.0,
                        sma_20=12.3, sma_60=11.8, volatility_20=0.15,
                        rsi_14=55.0, bb_upper=13.0, bb_lower=11.5,
                        extra=extra)
        d = asdict(row)
        self.assertEqual(d["extra"]["sentiment_score"], 0.75)
        self.assertEqual(d["extra"]["momentum_rank"], 3.0)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, [row])

        try:
            rows = read_jsonl(path, FactorRow)
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r.symbol, row.symbol)
            self.assertEqual(r.timestamp, row.timestamp)
            self.assertEqual(r.close, row.close)
            self.assertEqual(r.volume, row.volume)
            self.assertEqual(r.sma_20, row.sma_20)
            self.assertEqual(r.sma_60, row.sma_60)
            self.assertEqual(r.volatility_20, row.volatility_20)
            self.assertEqual(r.rsi_14, row.rsi_14)
            self.assertEqual(r.bb_upper, row.bb_upper)
            self.assertEqual(r.bb_lower, row.bb_lower)
            self.assertEqual(r.extra, row.extra)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_default_values_preserved(self):
        row = FactorRow(symbol="sz.000001", timestamp="2024-01-01",
                        close=10.0, volume=1000.0)
        self.assertEqual(row.sma_20, 0.0)
        self.assertEqual(row.rsi_14, 50.0)
        self.assertEqual(row.extra, {})

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, [row])

        try:
            rows = read_jsonl(path, FactorRow)
            self.assertEqual(rows[0].sma_20, 0.0)
            self.assertEqual(rows[0].rsi_14, 50.0)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_empty_extra_serializes_as_empty_dict(self):
        row = FactorRow(symbol="sz.000001", timestamp="2024-01-01",
                        close=10.0, volume=1000.0)
        d = asdict(row)
        self.assertIsInstance(d["extra"], dict)
        self.assertEqual(d["extra"], {})

    def test_multi_row_jsonl_roundtrip(self):
        rows_in = [
            FactorRow(symbol="sh.600000", timestamp="2024-06-25",
                      close=12.5, volume=2_000_000.0,
                      extra={"a": 1.0}),
            FactorRow(symbol="sz.000001", timestamp="2024-06-25",
                      close=8.0, volume=1_500_000.0,
                      extra={"b": 2.0}),
            FactorRow(symbol="sh.600519", timestamp="2024-06-25",
                      close=100.0, volume=3_000_000.0),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, rows_in)

        try:
            rows_out = read_jsonl(path, FactorRow)
            self.assertEqual(len(rows_out), 3)
            for i, (r_in, r_out) in enumerate(zip(rows_in, rows_out)):
                with self.subTest(i=i):
                    self.assertEqual(r_out.symbol, r_in.symbol)
                    self.assertEqual(r_out.close, r_in.close)
                    self.assertEqual(r_out.extra, r_in.extra)
        finally:
            Path(path).unlink(missing_ok=True)


class TestAlphaSignalRoundTrip(unittest.TestCase):
    def test_create_asdict_reconstruct_verify(self):
        sig = AlphaSignal(symbol="sh.600519", timestamp="2024-06-25",
                          side="buy", expected_return=0.05, confidence=0.8,
                          model_name="momentum_v1", reason="Strong trend",
                          score=0.72, risk_estimate=0.015)
        d = asdict(sig)
        sig2 = AlphaSignal(**d)
        self.assertEqual(sig2.symbol, "sh.600519")
        self.assertEqual(sig2.side, "buy")
        self.assertEqual(sig2.expected_return, 0.05)
        self.assertEqual(sig2.confidence, 0.8)
        self.assertEqual(sig2.model_name, "momentum_v1")
        self.assertEqual(sig2.reason, "Strong trend")
        self.assertEqual(sig2.score, 0.72)
        self.assertEqual(sig2.risk_estimate, 0.015)

    def test_default_values(self):
        sig = AlphaSignal(symbol="sz.000001", timestamp="2024-01-01",
                          side="hold", expected_return=0.0, confidence=0.5,
                          model_name="dummy")
        self.assertEqual(sig.reason, "")
        self.assertEqual(sig.score, 0.0)
        self.assertEqual(sig.risk_estimate, 0.01)

    def test_jsonl_roundtrip_mixed_sides(self):
        signals = [
            AlphaSignal(symbol="sh.600519", timestamp="2024-06-25",
                        side="buy", expected_return=0.05, confidence=0.8,
                        model_name="momentum_v1", reason="Trend up",
                        score=0.72, risk_estimate=0.015),
            AlphaSignal(symbol="sz.000001", timestamp="2024-06-25",
                        side="sell", expected_return=-0.03, confidence=0.7,
                        model_name="mean_reversion_v2", reason="Overbought",
                        score=-0.45, risk_estimate=0.02),
            AlphaSignal(symbol="sh.600000", timestamp="2024-06-25",
                        side="hold", expected_return=0.0, confidence=0.3,
                        model_name="neutral", reason="No signal"),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, signals)

        try:
            rows = read_jsonl(path, AlphaSignal)
            self.assertEqual(len(rows), 3)
            for orig, restored in zip(signals, rows):
                with self.subTest(symbol=orig.symbol):
                    self.assertEqual(restored.symbol, orig.symbol)
                    self.assertEqual(restored.side, orig.side)
                    self.assertEqual(restored.expected_return, orig.expected_return)
                    self.assertEqual(restored.confidence, orig.confidence)
                    self.assertEqual(restored.model_name, orig.model_name)
                    self.assertEqual(restored.reason, orig.reason)
                    self.assertEqual(restored.score, orig.score)
                    self.assertEqual(restored.risk_estimate, orig.risk_estimate)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_empty_reason_and_default_score_roundtrip(self):
        sig = AlphaSignal(symbol="sh.600000", timestamp="2024-01-01",
                          side="hold", expected_return=0.0, confidence=0.5,
                          model_name="dummy", reason="", score=0.0)
        d = asdict(sig)
        self.assertEqual(d["reason"], "")
        self.assertEqual(d["score"], 0.0)
        self.assertEqual(d["risk_estimate"], 0.01)
        sig2 = AlphaSignal(**d)
        self.assertEqual(sig2.reason, "")
        self.assertEqual(sig2.score, 0.0)


class TestBacktestResultRoundTrip(unittest.TestCase):
    def test_new_fields_default_values(self):
        br = BacktestResult(total_return=0.15, sharpe=1.2, max_drawdown=-0.08,
                            n_trades=50, win_rate=0.55)
        self.assertEqual(br.information_ratio, 0.0)
        self.assertEqual(br.sortino_ratio, 0.0)
        self.assertEqual(br.calmar_ratio, 0.0)
        self.assertEqual(br.max_drawdown_duration, 0)
        self.assertEqual(br.monthly_turnover, 0.0)
        self.assertEqual(br.ic_mean, 0.0)
        self.assertEqual(br.icir, 0.0)
        self.assertEqual(br.alpha, 0.0)
        self.assertEqual(br.beta, 0.0)
        self.assertEqual(br.equity_curve, [])

    def test_all_fields_preserved_on_reconstruct(self):
        eq = [1.0, 1.01, 1.02, 0.99, 1.05]
        br = BacktestResult(total_return=0.05, sharpe=1.5, max_drawdown=-0.03,
                            n_trades=20, win_rate=0.60, equity_curve=eq,
                            information_ratio=0.8, sortino_ratio=1.2,
                            calmar_ratio=2.5, max_drawdown_duration=5,
                            monthly_turnover=0.30, ic_mean=0.05, icir=0.6,
                            alpha=0.002, beta=0.95)
        d = asdict(br)
        br2 = BacktestResult(**d)
        self.assertEqual(br2.total_return, 0.05)
        self.assertEqual(br2.information_ratio, 0.8)
        self.assertEqual(br2.sortino_ratio, 1.2)
        self.assertEqual(br2.calmar_ratio, 2.5)
        self.assertEqual(br2.max_drawdown_duration, 5)
        self.assertEqual(br2.monthly_turnover, 0.30)
        self.assertEqual(br2.ic_mean, 0.05)
        self.assertEqual(br2.icir, 0.6)
        self.assertEqual(br2.alpha, 0.002)
        self.assertEqual(br2.beta, 0.95)
        self.assertEqual(br2.equity_curve, eq)

    def test_summary(self):
        br = BacktestResult(total_return=0.25, sharpe=1.8, max_drawdown=-0.12,
                            n_trades=100, win_rate=0.62)
        s = br.summary()
        self.assertIn("25.00%", s)
        self.assertIn("1.80", s)
        self.assertIn("-12.00%", s)
        self.assertIn("100", s)
        self.assertIn("62.00%", s)

    def test_jsonl_roundtrip_minimal(self):
        """BacktestResult with only required fields and empty defaults."""
        br = BacktestResult(total_return=0.10, sharpe=1.0, max_drawdown=-0.05,
                            n_trades=10, win_rate=0.50)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, [br])

        try:
            rows = read_jsonl(path, BacktestResult)
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r.total_return, 0.10)
            self.assertEqual(r.sharpe, 1.0)
            self.assertEqual(r.max_drawdown, -0.05)
            self.assertEqual(r.n_trades, 10)
            self.assertEqual(r.win_rate, 0.50)
            self.assertEqual(r.equity_curve, [])
            self.assertEqual(r.information_ratio, 0.0)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_jsonl_roundtrip_full(self):
        """BacktestResult with all fields populated, including equity_curve."""
        eq = [1.0, 1.005, 0.998, 1.012, 1.020]
        br = BacktestResult(total_return=0.02, sharpe=0.9, max_drawdown=-0.01,
                            n_trades=5, win_rate=0.60, equity_curve=eq,
                            information_ratio=0.5, sortino_ratio=0.8,
                            calmar_ratio=1.5, max_drawdown_duration=3,
                            monthly_turnover=0.25, ic_mean=0.03, icir=0.4,
                            alpha=0.001, beta=0.85)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, [br])

        try:
            rows = read_jsonl(path, BacktestResult)
            self.assertEqual(len(rows), 1)
            r = rows[0]
            for field in ["total_return", "sharpe", "max_drawdown", "n_trades",
                          "win_rate", "information_ratio", "sortino_ratio",
                          "calmar_ratio", "max_drawdown_duration",
                          "monthly_turnover", "ic_mean", "icir", "alpha", "beta"]:
                with self.subTest(field=field):
                    self.assertEqual(getattr(r, field), getattr(br, field))
            self.assertEqual(r.equity_curve, eq)
            self.assertEqual(r.summary(), br.summary())
        finally:
            Path(path).unlink(missing_ok=True)

    def test_summary_negative_return(self):
        br = BacktestResult(total_return=-0.15, sharpe=-0.5, max_drawdown=-0.30,
                            n_trades=30, win_rate=0.40)
        s = br.summary()
        self.assertIn("-15.00%", s)
        self.assertIn("-0.50", s)
        self.assertIn("-30.00%", s)


class TestFundamentalRowRoundTrip(unittest.TestCase):
    def test_create_serialize_deserialize_verify_point_in_time(self):
        frow = FundamentalRow(symbol="sh.600000", timestamp="2024-04-30",
                              report_period="2024-03-31",
                              roe=0.12, roa=0.03, pe_ttm=8.5, pb=1.1,
                              debt_to_assets=0.65, gross_margin=0.40,
                              net_margin=0.18, revenue_yoy=0.10,
                              profit_yoy=0.08, total_mv=2e11,
                              extra={"dividend_yield": 0.03})
        d = asdict(frow)
        frow2 = FundamentalRow(**d)
        self.assertEqual(frow2.symbol, "sh.600000")
        self.assertEqual(frow2.timestamp, "2024-04-30")
        self.assertEqual(frow2.report_period, "2024-03-31")
        self.assertEqual(frow2.roe, 0.12)
        self.assertEqual(frow2.roa, 0.03)
        self.assertEqual(frow2.pe_ttm, 8.5)
        self.assertEqual(frow2.extra["dividend_yield"], 0.03)

    def test_point_in_time_fields_distinct(self):
        """timestamp (announcement) != report_period (fiscal period end)."""
        frow = FundamentalRow(symbol="sz.000001", timestamp="2024-08-25",
                              report_period="2024-06-30",
                              roe=0.15, roa=0.04)
        self.assertNotEqual(frow.timestamp, frow.report_period)
        self.assertIn("06-30", frow.report_period)

    def test_default_values(self):
        frow = FundamentalRow(symbol="sh.600000", timestamp="2024-01-01",
                              report_period="2023-12-31")
        self.assertEqual(frow.roe, 0.0)
        self.assertEqual(frow.pe_ttm, 0.0)
        self.assertEqual(frow.total_mv, 0.0)
        self.assertEqual(frow.extra, {})

    def test_jsonl_roundtrip(self):
        frow = FundamentalRow(symbol="sh.600000", timestamp="2024-04-30",
                              report_period="2024-03-31",
                              roe=0.12, roa=0.03, pe_ttm=8.5, pb=1.1,
                              debt_to_assets=0.65, gross_margin=0.40,
                              net_margin=0.18, revenue_yoy=0.10,
                              profit_yoy=0.08, total_mv=2e11,
                              extra={"dividend_yield": 0.03, "bps": 0.5})
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, [frow])

        try:
            rows = read_jsonl(path, FundamentalRow)
            self.assertEqual(len(rows), 1)
            r = rows[0]
            for field in ["symbol", "timestamp", "report_period", "roe", "roa",
                          "pe_ttm", "pb", "debt_to_assets", "gross_margin",
                          "net_margin", "revenue_yoy", "profit_yoy", "total_mv"]:
                with self.subTest(field=field):
                    self.assertEqual(getattr(r, field), getattr(frow, field))
            self.assertEqual(r.extra, frow.extra)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_multi_period_jsonl_roundtrip(self):
        """Multiple FundamentalRow entries across different report periods."""
        rows_in = [
            FundamentalRow(symbol="sh.600000", timestamp="2024-04-30",
                           report_period="2024-03-31", roe=0.12, roa=0.03,
                           extra={"div": 0.02}),
            FundamentalRow(symbol="sh.600000", timestamp="2024-08-25",
                           report_period="2024-06-30", roe=0.13, roa=0.035,
                           extra={"div": 0.025}),
            FundamentalRow(symbol="sh.600000", timestamp="2024-10-30",
                           report_period="2024-09-30", roe=0.11, roa=0.028),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, rows_in)

        try:
            rows_out = read_jsonl(path, FundamentalRow)
            self.assertEqual(len(rows_out), 3)
            for i, (r_in, r_out) in enumerate(zip(rows_in, rows_out)):
                with self.subTest(i=i):
                    self.assertEqual(r_out.report_period, r_in.report_period)
                    self.assertEqual(r_out.roe, r_in.roe)
                    self.assertEqual(r_out.extra, r_in.extra)
        finally:
            Path(path).unlink(missing_ok=True)


class TestTurnoverRecord(unittest.TestCase):
    def test_turnover_contribution_equals_abs_diff(self):
        old_w, new_w = 0.05, 0.08
        expected = abs(new_w - old_w)
        rec = TurnoverRecord(timestamp="2024-06-28", symbol="sh.600000",
                             old_weight=old_w, new_weight=new_w,
                             turnover_contribution=expected)
        self.assertEqual(rec.turnover_contribution, expected)
        self.assertAlmostEqual(rec.turnover_contribution, 0.03)

    def test_zero_change(self):
        rec = TurnoverRecord(timestamp="2024-06-28", symbol="sh.600000",
                             old_weight=0.05, new_weight=0.05,
                             turnover_contribution=0.0)
        self.assertEqual(rec.turnover_contribution, 0.0)


class TestWriteJsonlEdgeCases(unittest.TestCase):
    """Edge-case tests for write_jsonl / read_jsonl pairing."""

    def test_read_jsonl_no_cls_returns_raw_dicts(self):
        bars = [
            Bar(symbol="sh.600000", timestamp="2024-01-03T09:30:00",
                open=10.0, high=10.5, low=9.8, close=10.2, volume=1_000.0),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, bars)

        try:
            rows = read_jsonl(path)  # no cls
            self.assertIsInstance(rows, list)
            self.assertIsInstance(rows[0], dict)
            self.assertEqual(rows[0]["symbol"], "sh.600000")
        finally:
            Path(path).unlink(missing_ok=True)

    def test_write_jsonl_empty_list(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, [])

        try:
            rows = read_jsonl(path, Bar)
            self.assertEqual(rows, [])
        finally:
            Path(path).unlink(missing_ok=True)

    def test_read_jsonl_empty_or_whitespace_lines(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            f.write('{"symbol": "sh.600000", "timestamp": "2024-01-01", "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 100.0}\n')
            f.write('\n')
            f.write('  \n')

        try:
            rows = read_jsonl(path, Bar)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].symbol, "sh.600000")
        finally:
            Path(path).unlink(missing_ok=True)

    def test_write_jsonl_with_raw_dict_mixed(self):
        """write_jsonl accepts both dataclasses and plain dicts."""
        bar = Bar(symbol="sh.600000", timestamp="2024-01-01",
                  open=1.0, high=2.0, low=0.5, close=1.5, volume=100.0)
        plain = {"symbol": "sz.000001", "timestamp": "2024-01-01",
                 "open": 5.0, "high": 6.0, "low": 4.5, "close": 5.5, "volume": 200.0}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
            write_jsonl(path, [bar, plain])

        try:
            rows = read_jsonl(path)  # plain dicts
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["symbol"], "sh.600000")
            self.assertEqual(rows[1]["symbol"], "sz.000001")
        finally:
            Path(path).unlink(missing_ok=True)


class TestDiscoverSymbols(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_discover_symbols_from_jsonl_files(self):
        files = {"sh_600000.jsonl", "sh_600519.jsonl", "sz_000001.jsonl",
                 "sz_000858.jsonl"}
        for fname in files:
            Path(self.tmpdir, fname).write_text("{}")
        # Also create a non-jsonl file that should be ignored
        Path(self.tmpdir, "readme.txt").write_text("hello")

        symbols = discover_symbols(self.tmpdir)
        expected = {"sh.600000", "sh.600519", "sz.000001", "sz.000858"}
        self.assertEqual(set(symbols), expected)

    def test_empty_directory(self):
        symbols = discover_symbols(self.tmpdir)
        self.assertEqual(symbols, [])

    def test_nonexistent_directory(self):
        symbols = discover_symbols("/nonexistent/path/xyz")
        self.assertEqual(symbols, [])

    def test_single_underscore_replacement(self):
        """Only the first underscore is replaced with dot."""
        Path(self.tmpdir, "sh_600000.jsonl").write_text("{}")
        symbols = discover_symbols(self.tmpdir)
        self.assertIn("sh.600000", symbols)

    def test_file_without_underscore(self):
        """Files without underscore pass through unmodified (should not happen in practice)."""
        Path(self.tmpdir, "test.jsonl").write_text("{}")
        symbols = discover_symbols(self.tmpdir)
        self.assertIn("test", symbols)

    def test_sorted_output(self):
        files = ["sz_000001.jsonl", "sh_600000.jsonl", "sh_600519.jsonl"]
        for fname in files:
            Path(self.tmpdir, fname).write_text("{}")
        symbols = discover_symbols(self.tmpdir)
        # discover_symbols uses sorted(glob), so output is deterministic
        self.assertEqual(symbols, sorted(symbols))


if __name__ == "__main__":
    unittest.main()
