"""Tests for train_logger.py - Professional logging utilities."""

import io
import re
import sys

import pytest
import torch

from calippo.train_logger import (
    TrainMetrics,
    Log,
    _C,
    _color,
    _make_tag,
    _tag_with_pad,
    TAG_INFO,
    TAG_OK,
    TAG_WARN,
    TAG_ERROR,
    TAG_XT,
    TAG_CURR,
    TAG_CKPT,
    TAG_ESCAPE,
    TAG_TARGET,
    TAG_MODEL,
    TAG_DATA,
    TAG_EPOCH,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def capture_stdout(capsys):
    """Capture stdout for testing using pytest's capsys."""
    yield capsys


@pytest.fixture
def capture_stderr(capsys):
    """Capture stderr for testing using pytest's capsys."""
    yield capsys


@pytest.fixture
def train_metrics():
    """Sample TrainMetrics for testing."""
    return TrainMetrics(
        epoch=100,
        batch=0,
        train_fid=0.9995,
        test_fid=0.9993,
        loss=1.23e-4,
        time_per_epoch_ms=15.5,
    )


@pytest.fixture
def low_fid_metrics():
    """TrainMetrics with low fidelity for testing color thresholds."""
    return TrainMetrics(
        epoch=10,
        batch=0,
        train_fid=0.95,
        test_fid=0.93,
        loss=0.1,
        time_per_epoch_ms=10.0,
    )


@pytest.fixture
def medium_fid_metrics():
    """TrainMetrics with medium fidelity for testing color thresholds."""
    return TrainMetrics(
        epoch=50,
        batch=0,
        train_fid=0.997,
        test_fid=0.996,
        loss=1e-3,
        time_per_epoch_ms=12.0,
    )


# ============================================================
# Tests for TrainMetrics
# ============================================================

class TestTrainMetrics:
    """Tests for TrainMetrics dataclass."""

    def test_train_metrics_creation(self):
        """Test TrainMetrics can be created with all fields."""
        m = TrainMetrics(
            epoch=100,
            batch=5,
            train_fid=0.999,
            test_fid=0.998,
            loss=1e-4,
            time_per_epoch_ms=10.0,
        )
        assert m.epoch == 100
        assert m.batch == 5
        assert m.train_fid == 0.999
        assert m.test_fid == 0.998
        assert m.loss == 1e-4
        assert m.time_per_epoch_ms == 10.0

    def test_train_metrics_defaults(self):
        """Test TrainMetrics has no defaults (all required)."""
        # All fields are required, so this should fail if any missing
        with pytest.raises(TypeError):
            TrainMetrics(epoch=1)


# ============================================================
# Tests for _C color class
# ============================================================

class TestColorClass:
    """Tests for _C ANSI color class."""

    def test_color_constants_defined(self):
        """Test all color constants are defined."""
        assert _C.RESET == "\033[0m"
        assert _C.BOLD == "\033[1m"
        assert _C.RED == "\033[31m"
        assert _C.GREEN == "\033[32m"
        assert _C.YELLOW == "\033[33m"
        assert _C.BLUE == "\033[34m"
        assert _C.MAGENTA == "\033[35m"
        assert _C.CYAN == "\033[36m"
        assert _C.GRAY == "\033[90m"

    def test_soft_colors_defined(self):
        """Test soft color variants are defined."""
        assert _C.SOFT_RED == "\033[2;31m"
        assert _C.SOFT_GREEN == "\033[2;32m"
        assert _C.SOFT_YELLOW == "\033[2;33m"

    def test_enabled_returns_false_when_not_tty(self, monkeypatch):
        """Test enabled() returns False when not TTY."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
        assert _C.enabled() is False

    def test_disable_enable(self):
        """Test disable/enable methods."""
        _C.disable()
        assert _C._no_color is True
        _C.enable()
        assert _C._no_color is False


# ============================================================
# Tests for _color function
# ============================================================

class TestColorFunction:
    """Tests for _color helper function."""

    def test_color_applies_when_enabled(self, monkeypatch):
        """Test _color applies codes when enabled."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        _C.enable()
        result = _color("test", _C.RED, _C.BOLD)
        assert result.startswith("\033[31m\033[1m")
        assert result.endswith("\033[0m")
        assert "test" in result

    def test_color_noop_when_disabled(self, monkeypatch):
        """Test _color returns plain text when disabled."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
        _C.disable()
        result = _color("test", _C.RED, _C.BOLD)
        assert result == "test"

    def test_color_noop_when_no_tty(self, monkeypatch):
        """Test _color returns plain text when not TTY."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
        result = _color("test", _C.RED)
        assert result == "test"


# ============================================================
# Tests for _make_tag and _tag_with_pad
# ============================================================

class TestTagFunctions:
    """Tests for tag creation functions."""

    def test_make_tag_format(self, monkeypatch):
        """Test _make_tag creates properly formatted tag."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        _C.enable()
        tag = _make_tag("TEST", _C.RED)
        assert tag == f"\033[31m\033[1m[TEST]\033[0m"

    def test_tag_with_pad_alignment(self, monkeypatch):
        """Test _tag_with_pad adds correct padding."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        _C.enable()
        tag = _make_tag("INFO", _C.CYAN)
        padded = _tag_with_pad(tag)
        # INFO is 4 chars, brackets make 6, max is 7+2=9 visible
        # So padding should be 9 - 6 = 3 spaces
        visible = re.sub(r"\033\[[0-9;]*m", "", padded)
        assert visible.startswith("[INFO]")
        assert visible.endswith("   ")

    def test_tag_with_pad_longer_tag(self, monkeypatch):
        """Test _tag_with_pad handles longer tags."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        _C.enable()
        tag = _make_tag("XT-FIX", _C.RED)  # 6 chars + brackets = 8
        padded = _tag_with_pad(tag)
        visible = re.sub(r"\033\[[0-9;]*m", "", padded)
        assert visible.startswith("[XT-FIX]")
        # Max tag len is 7, XT-FIX is 6, so 7-6+2 = 3? Wait: +2 for brackets
        # Actually _MAX_TAG_LEN = 7, visible tag = 8 (with brackets)
        # pad = 7 - 8 + 2 = 1 space
        assert visible.endswith(" ")


# ============================================================
# Tests for Log class methods
# ============================================================

class TestLogEpoch:
    """Tests for Log.epoch method."""

    def test_epoch_basic_output(self, capture_stdout, train_metrics):
        """Test basic epoch line output."""
        Log.epoch(train_metrics)
        output = capture_stdout.readouterr().out
        assert "EPOCH" in output
        assert "100" in output
        assert "train=0.99950" in output
        assert "test=0.99930" in output
        assert "loss=1.23e-04" in output
        assert "15.5ms/epoch" in output

    def test_epoch_color_coding_high_fidelity(self, capture_stdout, train_metrics, monkeypatch):
        """Test high fidelity gets bright green color."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        Log.enable_color()
        Log.epoch(train_metrics)
        output = capture_stdout.readouterr().out
        # 0.9995 >= 0.999 should get BRIGHT_GREEN + BOLD
        assert "\033[92m" in output or "\033[1m" in output

    def test_epoch_color_coding_medium_fidelity(self, capture_stdout, medium_fid_metrics, monkeypatch):
        """Test medium fidelity gets green color."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        Log.enable_color()
        Log.epoch(medium_fid_metrics)
        output = capture_stdout.readouterr().out
        # 0.996 >= 0.995 should get BRIGHT_GREEN
        assert "\033[92m" in output

    def test_epoch_color_coding_low_fidelity(self, capture_stdout, low_fid_metrics, monkeypatch):
        """Test low fidelity gets no color."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        Log.enable_color()
        Log.epoch(low_fid_metrics)
        output = capture_stdout.readouterr().out
        # 0.93 < 0.99 should get no color
        assert "0.93000" in output

    def test_epoch_no_color_when_disabled(self, capture_stdout, train_metrics, monkeypatch):
        """Test epoch output without colors when disabled."""
        monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
        Log.disable_color()
        try:
            Log.epoch(train_metrics)
            output = capture_stdout.readouterr().out
            assert "\033[" not in output
        finally:
            Log.enable_color()


class TestLogXTFix:
    """Tests for Log.xt_fix method."""

    def test_xt_fix_periodic(self, capture_stdout):
        """Test periodic cross-talk fix output."""
        Log.xt_fix("periodic", 5)
        output = capture_stdout.readouterr().out
        assert "XT-FIX" in output
        assert "periodic" in output
        assert "5" in output
        assert "anomalous elements reset" in output

    def test_xt_fix_escape(self, capture_stdout):
        """Test escape cross-talk fix output."""
        Log.xt_fix("escape 3/10", 2)
        output = capture_stdout.readouterr().out
        assert "XT-FIX" in output
        assert "escape 3/10" in output
        assert "2" in output


class TestLogCurriculum:
    """Tests for Log.curriculum method."""

    def test_curriculum_output(self, capture_stdout):
        """Test curriculum unfreeze output."""
        Log.curriculum("non-linear factors (unfreeze)", 0.99)
        output = capture_stdout.readouterr().out
        assert "CURR" in output
        assert "unfreezing" in output
        assert "non-linear factors (unfreeze)" in output
        assert "0.990" in output


class TestLogLBFGS:
    """Tests for L-BFGS logging methods."""

    def test_lbfgs_phase(self, capture_stdout):
        """Test L-BFGS phase start output."""
        Log.lbfgs_phase(1, 3, 0.995)
        output = capture_stdout.readouterr().out
        assert "LBFGS" in output
        assert "phase 1/3" in output
        assert "0.995" in output

    def test_lbfgs_iter_verbose(self, capture_stdout):
        """Test L-BFGS iteration output when verbose."""
        Log.VERBOSE_LBFGS = True
        try:
            Log.lbfgs_iter(5, 0.9999, 0.9998, 1e-6)
            output = capture_stdout.readouterr().out
            assert "LBFGS" in output
            assert "iter   5" in output
            assert "0.999900" in output
        finally:
            Log.VERBOSE_LBFGS = False

    def test_lbfgs_iter_not_verbose(self, capture_stdout):
        """Test L-BFGS iteration output when not verbose."""
        Log.VERBOSE_LBFGS = False
        Log.lbfgs_iter(5, 0.9999, 0.9998, 1e-6)
        output = capture_stdout.readouterr().out
        assert output == ""

    def test_lbfgs_done(self, capture_stdout):
        """Test L-BFGS completion output."""
        Log.lbfgs_done(1e-6, 0.9999)
        output = capture_stdout.readouterr().out
        assert "LBFGS" in output
        assert "done" in output
        assert "1.00e-06" in output
        assert "0.99990" in output


class TestLogTargetReached:
    """Tests for Log.target_reached method."""

    def test_target_reached(self, capture_stdout):
        """Test target fidelity reached output."""
        Log.target_reached(0.9999, 500, 0.99995)
        output = capture_stdout.readouterr().out
        assert "TARGET" in output
        assert "0.9999" in output
        assert "500" in output
        assert "0.99995" in output


class TestLogStart:
    """Tests for multi-start logging."""

    def test_start(self, capture_stdout):
        """Test multi-start begin output."""
        Log.start(1, 5)
        output = capture_stdout.readouterr().out
        assert "INFO" in output
        assert "Start 1/5" in output

    def test_start_complete(self, capture_stdout):
        """Test multi-start completion output."""
        Log.start_complete(1, 0.9999)
        output = capture_stdout.readouterr().out
        assert "OK" in output
        assert "Start 1 complete" in output
        assert "0.99990" in output


class TestLogEscape:
    """Tests for escape logging."""

    def test_escape(self, capture_stdout):
        """Test escape attempt output."""
        Log.escape(3, 10)
        output = capture_stdout.readouterr().out
        assert "ESCAPE" in output
        assert "3/10" in output
        assert "stagnation" in output

    def test_max_escapes(self, capture_stdout):
        """Test max escapes reached output."""
        Log.max_escapes()
        output = capture_stdout.readouterr().out
        assert "ESCAPE" in output
        assert "max attempts reached" in output

    def test_no_anomalies(self, capture_stdout):
        """Test no anomalies found output."""
        Log.no_anomalies()
        output = capture_stdout.readouterr().out
        assert "ESCAPE" in output
        assert "no anomalies found" in output


class TestLogBestUpdate:
    """Tests for Log.best_update method."""

    def test_best_update(self, capture_stdout):
        """Test new best fidelity output."""
        Log.best_update(0.99999)
        output = capture_stdout.readouterr().out
        assert "OK" in output
        assert "new best fidelity" in output
        assert "0.999990" in output


class TestLogCheckpoint:
    """Tests for Log.checkpoint method."""

    def test_checkpoint(self, capture_stdout):
        """Test checkpoint saved output."""
        Log.checkpoint("/path/to/checkpoint_epoch_100.pkl")
        output = capture_stdout.readouterr().out
        assert "CKPT" in output
        assert "checkpoint_epoch_100.pkl" in output

    def test_resume(self, capture_stdout):
        """Test resume from checkpoint output."""
        Log.resume(100, 1)
        output = capture_stdout.readouterr().out
        assert "INFO" in output
        assert "resumed from epoch 100" in output
        assert "phase 1" in output


class TestLogLR:
    """Tests for LR logging."""

    def test_lr_found(self, capture_stdout):
        """Test LR finder result output."""
        Log.lr_found(1.23e-4)
        output = capture_stdout.readouterr().out
        assert "INFO" in output
        assert "1.230e-04" in output

    def test_lr_change(self, capture_stdout):
        """Test LR scheduler change output."""
        Log.lr_change(1e-3, 5e-4, "plateau")
        output = capture_stdout.readouterr().out
        assert "INFO" in output
        assert "1.00e-03" in output
        assert "5.00e-04" in output
        assert "plateau" in output


class TestLogModelSummary:
    """Tests for Log.model_summary method."""

    def test_model_summary_basic(self, capture_stdout):
        """Test model summary box output."""
        Log.model_summary(
            architecture="bell",
            n_modes=6,
            n_phases=30,
            n_used=25,
            non_linear=True,
            unbalanced_beam_splitters=True,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        output = capture_stdout.readouterr().out
        assert "BELL PROCESSOR MODEL SUMMARY" in output
        assert "Modes" in output
        assert "6" in output
        assert "Phases" in output
        assert "25/30" in output
        assert "Non-linear" in output
        assert "Enabled" in output
        assert "Sigma" in output
        assert "Float" in output

    def test_model_summary_disabled_features(self, capture_stdout):
        """Test model summary with disabled features."""
        Log.model_summary(
            architecture="clements",
            n_modes=12,
            n_phases=132,
            n_used=121,
            non_linear=False,
            unbalanced_beam_splitters=False,
            device=torch.device("cuda"),
            dtype=torch.float64,
        )
        output = capture_stdout.readouterr().out
        assert "CLEMENTS PROCESSOR MODEL SUMMARY" in output
        assert "Disabled" in output
        assert "Double" in output


class TestLogDataLoaded:
    """Tests for Log.data_loaded method."""

    def test_data_loaded_full(self, capture_stdout):
        """Test data loaded output with all fields."""
        Log.data_loaded(total=1000, n_train=800, n_test=200, baseline=0.7423, batch_size=256)
        output = capture_stdout.readouterr().out
        assert "DATA" in output
        assert "Train samples" in output
        assert "800" in output
        assert "Test samples" in output
        assert "200" in output
        assert "Batch size" in output
        assert "256" in output
        assert "Baseline fid." in output
        assert "0.7423" in output

    def test_data_loaded_no_baseline(self, capture_stdout):
        """Test data loaded output without baseline."""
        Log.data_loaded(total=1000, n_train=800, n_test=200, baseline=None, batch_size=256)
        output = capture_stdout.readouterr().out
        assert "Baseline fid." not in output


class TestLogBeginTraining:
    """Tests for Log.begin_training method."""

    def test_begin_training(self, capture_stdout):
        """Test training begin header."""
        Log.begin_training()
        output = capture_stdout.readouterr().out
        assert "INFO" in output
        assert "Begin Training" in output


class TestLogCalExport:
    """Tests for calibration export/load logging."""

    def test_cal_export(self, capture_stdout):
        """Test calibration export output."""
        Log.cal_export("/path/to/calibration_F0_9999.pkl")
        output = capture_stdout.readouterr().out
        assert "CKPT" in output
        assert "calibration exported" in output
        assert "calibration_F0_9999.pkl" in output

    def test_cal_loaded(self, capture_stdout):
        """Test calibration load output."""
        Log.cal_loaded("/path/to/calibration.pkl")
        output = capture_stdout.readouterr().out
        assert "CKPT" in output
        assert "calibration loaded" in output


class TestLogGeneric:
    """Tests for generic logging methods."""

    def test_info(self, capture_stdout):
        """Test generic info output."""
        Log.info("Custom message")
        output = capture_stdout.readouterr().out
        assert "INFO" in output
        assert "Custom message" in output

    def test_data(self, capture_stdout):
        """Test generic data output."""
        Log.data("Data message")
        output = capture_stdout.readouterr().out
        assert "DATA" in output
        assert "Data message" in output

    def test_warn(self, capture_stderr):
        """Test warning output to stderr."""
        Log.warn("Warning message")
        output = capture_stderr.readouterr().err
        assert "WARN" in output
        assert "Warning message" in output

    def test_error(self, capture_stderr):
        """Test error output to stderr."""
        Log.error("Error message")
        output = capture_stderr.readouterr().err
        assert "ERROR" in output
        assert "Error message" in output


class TestLogColorControl:
    """Tests for color enable/disable."""

    def test_disable_color(self):
        """Test disable_color sets flags."""
        Log.disable_color()
        assert Log.COLOR_ENABLED is False
        assert _C._no_color is True
        Log.enable_color()

    def test_enable_color(self):
        """Test enable_color sets flags."""
        Log.enable_color()
        assert Log.COLOR_ENABLED is True
        assert _C._no_color is False


class TestLogComputeXtalkNz:
    """Tests for _compute_xtalk_nz helper."""

    def test_compute_xtalk_nz_bell(self):
        """Test Bell architecture xtalk count."""
        n = Log._compute_xtalk_nz("bell", 6)
        # Bell: N=6, first_col=(6//2)^2=9, last_col=(6//2-1)^2=4, interior=(6-2)*(6-1)^2=4*25=100
        # Total = 9 + 4 + 100 = 113
        assert n == 113

    def test_compute_xtalk_nz_clements(self):
        """Test Clements architecture xtalk count (approximation)."""
        n = Log._compute_xtalk_nz("clements", 6)
        # Clements: N*(N-1)*N//2 = 6*5*6//2 = 90
        assert n == 90

    def test_compute_xtalk_nz_unknown_arch(self):
        """Test unknown architecture falls back to approximation."""
        n = Log._compute_xtalk_nz("unknown", 6)
        assert n == 90


class TestLogIntegration:
    """Integration tests for Log class."""

    def test_full_training_log_flow(self, capture_stdout):
        """Test a complete training log flow."""
        Log.begin_training()

        # Simulate epochs
        for epoch in [0, 5, 10, 15]:
            m = TrainMetrics(
                epoch=epoch,
                batch=0,
                train_fid=0.9 + epoch * 0.02,
                test_fid=0.88 + epoch * 0.02,
                loss=0.1 * (0.5 ** (epoch / 5)),
                time_per_epoch_ms=10.0,
            )
            Log.epoch(m)

        # Target reached
        Log.target_reached(0.9999, 20, 0.99995)

        # Checkpoint
        Log.checkpoint("checkpoints/bell6_epoch_20.pkl")

        # Export
        Log.cal_export("calibrations/bell6_F0_9999.pkl")

        output = capture_stdout.readouterr().out
        assert "Begin Training" in output
        assert "EPOCH" in output
        assert "TARGET" in output
        assert "CKPT" in output
        assert output.count("EPOCH") == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])