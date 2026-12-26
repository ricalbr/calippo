"""
Professional logging utilities for calippo training pipeline.

Clean, colorful output with structured formatting.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import torch


@dataclass
class TrainMetrics:
    """Container for training metrics at evaluation checkpoints.

    Parameters
    ----------
    epoch : int
        Current epoch number.
    batch : int
        Current batch number.
    train_fid : float
        Training fidelity.
    test_fid : float
        Test/validation fidelity.
    loss : float
        Current loss value.
    time_per_epoch_ms : float
        Time per epoch in milliseconds.
    """

    epoch: int
    batch: int
    train_fid: float
    test_fid: float
    loss: float
    time_per_epoch_ms: float


# ANSI Color Codes
class _C:
    """ANSI color codes for terminal output."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    # Standard foreground colors (softer)
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    GRAY = "\033[90m"

    # Bright variants (kept for reference, but standard colors used for softness)
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"

    # Soft variants (DIM + color for gentle appearance)
    SOFT_RED = "\033[2;31m"
    SOFT_GREEN = "\033[2;32m"
    SOFT_YELLOW = "\033[2;33m"
    SOFT_BLUE = "\033[2;34m"
    SOFT_MAGENTA = "\033[2;35m"
    SOFT_CYAN = "\033[2;36m"

    _no_color: bool = False

    @classmethod
    def enabled(cls) -> bool:
        """Check if colors should be used (TTY + not disabled)."""
        return sys.stdout.isatty() and not cls._no_color

    @classmethod
    def disable(cls) -> None:
        cls._no_color = True

    @classmethod
    def enable(cls) -> None:
        cls._no_color = False


def _color(text: str, *codes: str) -> str:
    """Apply ANSI color codes if enabled."""
    if not _C.enabled():
        return text
    return "".join(codes) + text + _C.RESET


# Tag Presets
# Max tag length for alignment after ]
_MAX_TAG_LEN = 7  # XT-FIX is 6, ERROR is 5, so 7 covers all


def _make_tag(name: str, color: str) -> str:
    """Create a tag (no padding, just [NAME])."""
    return _color(f"[{name}]", color, _C.BOLD)


def _tag_with_pad(tag: str) -> str:
    """Add padding after tag for horizontal alignment."""
    # Calculate visible length of tag (strip ANSI codes)
    import re

    visible = re.sub(r"\033\[[0-9;]*m", "", tag)
    pad = _MAX_TAG_LEN - len(visible) + 2  # +2 for brackets
    return tag + " " * pad


TAG_INFO = _make_tag("INFO", _C.CYAN)
TAG_OK = _make_tag("OK", _C.GREEN)
TAG_WARN = _make_tag("WARN", _C.YELLOW)
TAG_ERROR = _make_tag("ERROR", _C.RED)
TAG_XT = _make_tag("XT-FIX", _C.RED)
TAG_CURR = _make_tag("CURR", _C.WHITE)
TAG_CKPT = _make_tag("CKPT", _C.BLUE)
TAG_ESCAPE = _make_tag("ESCAPE", _C.RED)
TAG_TARGET = _make_tag("TARGET", _C.GREEN)
# TAG_LR = _make_tag("LR", _C.WHITE)
TAG_MODEL = _make_tag("MODEL", _C.CYAN)
TAG_DATA = _make_tag("DATA", _C.WHITE)
TAG_EPOCH = _make_tag("EPOCH", _C.MAGENTA)


class Log:
    """Professional, colorful logging for training pipeline."""

    # Global verbosity flags
    VERBOSE_LBFGS = False
    COLOR_ENABLED = True  # Can be disabled globally

    # Epoch Line (main training output)
    @staticmethod
    def epoch(m: TrainMetrics) -> None:
        """Clean one-liner epoch summary."""
        test_fid_val = m.test_fid
        train_fid_val = m.train_fid
        test_fid_str = f"{test_fid_val:.5f}"
        train_fid_str = f"{train_fid_val:.5f}"

        if _C.enabled():
            # 3-layer green: 0.99, 0.995, 0.999 (higher = brighter)
            def _fid_color(fid_str: str, fid_val: float) -> str:
                if fid_val >= 0.999:
                    return _color(fid_str, _C.BRIGHT_GREEN, _C.BOLD)
                elif fid_val >= 0.995:
                    return _color(fid_str, _C.BRIGHT_GREEN)
                elif fid_val >= 0.99:
                    return _color(fid_str, _C.GREEN)
                return fid_str

            test_fid_str = _fid_color(test_fid_str, test_fid_val)
            train_fid_str = _fid_color(train_fid_str, train_fid_val)

            epoch_str = _color(f"{m.epoch:<6d}", _C.BOLD)
            loss_str = _color(f"{m.loss:.2e}", _C.WHITE)
            time_str = _color(f"{m.time_per_epoch_ms:.1f}ms/epoch", _C.DIM)
        else:
            epoch_str = f"{m.epoch:<6d}"
            loss_str = f"{m.loss:.2e}"
            time_str = f"{m.time_per_epoch_ms:.1f}ms/epoch"

        print(
            f"  {_tag_with_pad(TAG_EPOCH)} {epoch_str}  train={train_fid_str}  test={test_fid_str}  loss={loss_str}  {time_str}"
        )

    # Standout Events (indented, tagged, colorful)

    @staticmethod
    def xt_fix(kind: str, n_ill: int) -> None:
        """Cross-talk anomaly fix — stands out with magenta tag.

        Parameters
        ----------
        kind : str
            Type of fix (e.g., "periodic", "escape").
        n_ill : int
            Number of anomalous elements reset.
        """
        kind_str = _color(kind, _C.BOLD) if _C.enabled() else kind
        n_str = _color(str(n_ill), _C.SOFT_RED) if _C.enabled() else str(n_ill)
        print(f"  {_tag_with_pad(TAG_XT)} {kind_str:>12} → {n_str} anomalous elements reset")

    @staticmethod
    def curriculum(component: str, threshold: float) -> None:
        """Curriculum learning unfreeze event.

        Parameters
        ----------
        component : str
            Name of the component being unfrozen.
        threshold : float
            Test fidelity threshold that triggered the unfreeze.
        """
        comp_str = _color(component, _C.WHITE) if _C.enabled() else component
        thresh_str = _color(f"{threshold:.3f}", _C.WHITE) if _C.enabled() else f"{threshold:.3f}"
        print(f"  {_tag_with_pad(TAG_CURR)} unfreezing {comp_str} (test fidelity > {thresh_str})")

    @staticmethod
    def lbfgs_phase(phase: int, total_phases: int, trigger: float) -> None:
        """L-BFGS phase start.

        Parameters
        ----------
        phase : int
            Current phase number.
        total_phases : int
            Total number of phases.
        trigger : float
            Fidelity threshold that triggered this phase.
        """
        print(f"  {_tag_with_pad(TAG_LBFGS)} phase {phase}/{total_phases} triggered at fidelity ≥ {trigger:.3f}")

    @staticmethod
    def lbfgs_iter(iter_num: int, train_fid: float, test_fid: float, loss: float) -> None:
        """L-BFGS iteration (verbose only).

        Parameters
        ----------
        iter_num : int
            Iteration number.
        train_fid : float
            Training fidelity.
        test_fid : float
            Test fidelity.
        loss : float
            Loss value.
        """
        if Log.VERBOSE_LBFGS:
            iter_str = _color(f"{iter_num:3d}", _C.BOLD) if _C.enabled() else f"{iter_num:3d}"
            train_str = _color(f"{train_fid:.6f}", _C.GREEN) if _C.enabled() else f"{train_fid:.6f}"
            test_str = _color(f"{test_fid:.6f}", _C.GREEN) if _C.enabled() else f"{test_fid:.6f}"
            loss_str = _color(f"{loss:.2e}", _C.DIM) if _C.enabled() else f"{loss:.2e}"
            print(
                f"    {_tag_with_pad(TAG_LBFGS)} iter {iter_str}: train={train_str}  test={test_str}  loss={loss_str}"
            )

    @staticmethod
    def lbfgs_done(loss: float, test_fid: float) -> None:
        """L-BFGS phase completion.

        Parameters
        ----------
        loss : float
            Final loss value.
        test_fid : float
            Final test fidelity.
        """
        loss_str = _color(f"{loss:.2e}", _C.DIM) if _C.enabled() else f"{loss:.2e}"
        test_str = _color(f"{test_fid:.5f}", _C.GREEN) if _C.enabled() else f"{test_fid:.5f}"
        print(f"  {_tag_with_pad(TAG_LBFGS)} done → loss={loss_str}  test={test_str}")

    @staticmethod
    def target_reached(target: float, epoch: int, test_fid: float) -> None:
        """Target fidelity reached — big green success.

        Parameters
        ----------
        target : float
            Target fidelity value.
        epoch : int
            Epoch at which target was reached.
        test_fid : float
            Actual test fidelity achieved.
        """
        target_str = _color(f"{target:.4f}", _C.BOLD) if _C.enabled() else f"{target:.4f}"
        epoch_str = _color(str(epoch), _C.BOLD) if _C.enabled() else str(epoch)
        test_str = _color(f"{test_fid:.5f}", _C.GREEN) if _C.enabled() else f"{test_fid:.5f}"
        print(f"  {_tag_with_pad(TAG_TARGET)} fidelity {target_str} reached at epoch {epoch_str} (test={test_str})")

    @staticmethod
    def start(current: int, total: int) -> None:
        """Multi-start begin.

        Parameters
        ----------
        current : int
            Current start number.
        total : int
            Total number of starts.
        """
        curr_str = _color(str(current), _C.BOLD) if _C.enabled() else str(current)
        total_str = _color(str(total), _C.BOLD) if _C.enabled() else str(total)
        print(f"\n  {_tag_with_pad(TAG_INFO)} Start {curr_str}/{total_str}")

    @staticmethod
    def start_complete(start_idx: int, best_fid: float) -> None:
        """Multi-start completion.

        Parameters
        ----------
        start_idx : int
            Start index.
        best_fid : float
            Best test fidelity achieved.
        """
        idx_str = _color(str(start_idx), _C.BOLD) if _C.enabled() else str(start_idx)
        fid_str = _color(f"{best_fid:.5f}", _C.GREEN) if _C.enabled() else f"{best_fid:.5f}"
        print(f"  {_tag_with_pad(TAG_OK)} Start {idx_str} complete — best test fidelity: {fid_str}")

    @staticmethod
    def escape(attempt: int, max_attempts: int) -> None:
        """Escape attempt from stagnation.

        Parameters
        ----------
        attempt : int
            Current attempt number.
        max_attempts : int
            Maximum allowed attempts.
        """
        att_str = _color(f"{attempt}/{max_attempts}", _C.RED) if _C.enabled() else f"{attempt}/{max_attempts}"
        print(f"  {_tag_with_pad(TAG_ESCAPE)} stagnation — attempt {att_str}")

    @staticmethod
    def max_escapes() -> None:
        """Max escapes reached."""
        print(f"  {_tag_with_pad(TAG_ESCAPE)} max attempts reached — ending start")

    @staticmethod
    def no_anomalies() -> None:
        """No anomalies found during escape."""
        print(f"  {_tag_with_pad(TAG_ESCAPE)} no anomalies found — ending start")

    @staticmethod
    def best_update(fid: float) -> None:
        """New best fidelity achieved.

        Parameters
        ----------
        fid : float
            New best fidelity value.
        """
        fid_str = _color(f"{fid:.6f}", _C.GREEN) if _C.enabled() else f"{fid:.6f}"
        print(f"  {_tag_with_pad(TAG_OK)} new best fidelity: {fid_str}")

    @staticmethod
    def checkpoint(path: str) -> None:
        """Checkpoint saved.

        Parameters
        ----------
        path : str
            Path to the saved checkpoint file.
        """
        # Show only filename for brevity
        import pathlib

        name = pathlib.Path(path).name
        name_str = _color(name, _C.BLUE) if _C.enabled() else name
        print(f"  {_tag_with_pad(TAG_CKPT)} saved: {name_str}")

    @staticmethod
    def resume(epoch: int, phase: int) -> None:
        """Resumed from checkpoint.

        Parameters
        ----------
        epoch : int
            Epoch number from checkpoint.
        phase : int
            Phase number from checkpoint.
        """
        epoch_str = _color(str(epoch), _C.BOLD) if _C.enabled() else str(epoch)
        print(f"  {_tag_with_pad(TAG_INFO)} resumed from epoch {epoch_str} (phase {phase})")

    @staticmethod
    def lr_found(lr: float) -> None:
        """LR finder result.

        Parameters
        ----------
        lr : float
            Optimal learning rate found.
        """
        lr_str = f"{lr:.3e}"
        print(f"  {_tag_with_pad(TAG_INFO)} Learning rate : {lr_str}")

    @staticmethod
    def lr_change(old_lr: float, new_lr: float, reason: str = "") -> None:
        """LR scheduler change.

        Parameters
        ----------
        old_lr : float
            Previous learning rate.
        new_lr : float
            New learning rate.
        reason : str, optional
            Reason for the change.
        """
        old_str = f"{old_lr:.2e}"
        new_str = f"{new_lr:.2e}"
        reason_str = f" ({reason})" if reason else ""
        print(f"\n  {_tag_with_pad(TAG_INFO)} {old_str} → {new_str}{reason_str}\n")

    # Initialization Info

    @staticmethod
    def _compute_xtalk_nz(architecture: str, n_modes: int) -> int:
        """Compute exact number of non-zero cross-talk elements for a given architecture.

        Parameters
        ----------
        architecture : str
            Architecture name ("bell" or "clements").
        n_modes : int
            Number of optical modes.

        Returns
        -------
        int
            Number of non-zero cross-talk elements.
        """
        N = n_modes
        arch = architecture.lower()
        if arch == "bell":
            # Bell: block-diagonal with N blocks of (N-1)x(N-1)
            # First column: N/2 shifters, Last column: N/2 - 1 shifters, Interior: (N-2) columns with N-1 shifters
            first_col = (N // 2) ** 2
            last_col = (N // 2 - 1) ** 2
            interior = (N - 2) * (N - 1) ** 2
            return first_col + last_col + interior
        elif arch == "clements":
            # Clements: complex structure, use approximate upper bound
            # This is a rough approximation - actual count varies
            return N * (N - 1) * N // 2
        else:
            # Generic approximation
            return N * (N - 1) * N // 2

    @staticmethod
    def model_summary(
        architecture: str,
        n_modes: int,
        n_phases: int,
        n_used: int,
        non_linear: bool,
        unbalanced_beam_splitters: bool,
        device: torch.device,
        dtype: torch.dtype,
        xtalk_nz: int | None = None,
    ) -> None:
        """Model architecture summary in a box (no colors, bold only).

        Parameters
        ----------
        architecture : str
            Architecture name (e.g., "bell", "clements").
        n_modes : int
            Number of optical modes.
        n_phases : int
            Total number of phase shifters.
        n_used : int
            Number of used phase shifters.
        non_linear : bool
            Whether non-linear phase shifters are enabled.
        unbalanced_beam_splitters : bool
            Whether unbalanced beam splitters are enabled.
        device : torch.device
            Device the model is on.
        dtype : torch.dtype
            Data type of the model.
        xtalk_nz : int, optional
            Number of non-zero cross-talk elements. If None, computed automatically.
        """
        # Calculate total trainable params
        if xtalk_nz is None:
            # Fallback: compute exact xtalk non-zero count per architecture
            xtalk_nz = Log._compute_xtalk_nz(architecture, n_modes)
        nl_params = n_used if non_linear else 0
        sigma_params = n_phases // 2 if unbalanced_beam_splitters else 0
        total_params = n_used + xtalk_nz + nl_params + sigma_params

        # Box drawing characters (plain ASCII)
        tl, tr = "+", "+"
        bl, br = "+", "+"
        h, v = "-", "|"

        title = f" {architecture.upper()} PROCESSOR MODEL SUMMARY "
        # Build content - minimal and informative
        status_enabled = " (Enabled)"
        status_disabled = " (Disabled)"
        nl_status = status_enabled if non_linear else status_disabled
        sigma_status = status_enabled if unbalanced_beam_splitters else status_disabled

        # Fixed-width label and value columns for perfect alignment
        label_w = 20
        val_w = 8

        def _fmt_dtype(dt: torch.dtype) -> tuple[str, str]:
            if dt == torch.float64 or dt == torch.double:
                return "float64", "(Double)"
            elif dt == torch.float32 or dt == torch.float:
                return "float32", "(Float)"
            return str(dt).replace("torch.", ""), ""

        dtype_val, dtype_status = _fmt_dtype(dtype)
        # Right-align dtype value to val_w+1 (9 chars) so "(Double)" aligns with "(Enabled)" at same column
        # Non-linear value: 8 chars + 3 spaces = paren at col 36
        # Dtype value: 9 chars + 3 spaces = paren at col 36
        dtype_val_aligned = dtype_val.rjust(val_w)

        content = [
            f"  {_color('Modes'.ljust(label_w), _C.BOLD)}: {_color(str(n_modes).rjust(val_w), _C.BOLD)}",
            f"  {_color('Phases'.ljust(label_w), _C.BOLD)}: {_color(f'{n_used}/{n_phases}'.rjust(val_w), _C.BOLD)}",
            f"  {_color('Total Params'.ljust(label_w), _C.BOLD)}: {_color(str(total_params).rjust(val_w), _C.BOLD)}",
            f"  {_color('Non-linear'.ljust(label_w), _C.BOLD)}: {_color(str(nl_params).rjust(val_w), _C.BOLD)}   {nl_status}",
            f"  {_color('Sigma'.ljust(label_w), _C.BOLD)}: {_color(str(sigma_params).rjust(val_w), _C.BOLD)}   {sigma_status}",
            f"  {_color('Device'.ljust(label_w))}: {str(device).rjust(val_w)}",
            f"  {_color('Dtype'.ljust(label_w))}: {dtype_val_aligned}    {dtype_status}",
        ]

        # Calculate width
        def strip_ansi(s: str) -> str:
            for code in [_C.RESET, _C.BOLD, _C.DIM]:
                s = s.replace(code, "")
            return s

        max_len = max(len(strip_ansi(line)) for line in content)
        max_len = max(max_len, len(title))
        width = max_len + 2

        # Top border
        print(f"\n  {tl + h * (width + 2) + tr}")
        # Title
        title_padded = title.center(width)
        print(f"  {v} {_color(title_padded, _C.BOLD)} {v}")
        # Separator
        print(f"  {v} {' ' * width} {v}")
        # Content
        for line in content:
            visible = strip_ansi(line)
            padding = width - len(visible)
            print(f"  {v} {line}{' ' * padding} {v}")
        # Bottom border
        print(f"  {bl + h * (width + 2) + br}\n")

    @staticmethod
    def data_loaded(
        total: int, n_train: int, n_test: int, baseline: float | None, batch_size: int | None = None
    ) -> None:
        """Dataset loaded info in tabular format (no graphic elements).

        Parameters
        ----------
        total : int
            Total number of samples.
        n_train : int
            Number of training samples.
        n_test : int
            Number of test samples.
        baseline : float | None
            Baseline fidelity. If None, baseline line is not printed.
        batch_size : int, optional
            Batch size used for training.
        """
        if _C.enabled():
            train_str = _color(str(n_train), _C.WHITE)
            test_str = _color(str(n_test), _C.WHITE)
            batch_str = _color(str(batch_size), _C.WHITE) if batch_size is not None else None
            fid_str = _color(f"{baseline:.4f}", _C.WHITE, _C.BOLD) if baseline is not None else None
        else:
            train_str = str(n_train)
            test_str = str(n_test)
            batch_str = str(batch_size) if batch_size is not None else None
            fid_str = f"{baseline:.4f}" if baseline is not None else None

        print(f"  {_tag_with_pad(TAG_DATA)} Train samples : {train_str}")
        print(f"  {_tag_with_pad(TAG_DATA)} Test samples  : {test_str}")
        if batch_size is not None:
            print(f"  {_tag_with_pad(TAG_DATA)} Batch size    : {batch_str}")
        if baseline is not None:
            print(f"  {_tag_with_pad(TAG_DATA)} Baseline fid. : {fid_str}")
        print()

    @staticmethod
    def begin_training() -> None:
        """Print training start header."""
        # Match epoch line length: 80 chars total, prefix is 26 chars
        begin_str = _color("Begin Training", _C.BOLD) if _C.enabled() else "Begin Training"
        print(f"\n  {_tag_with_pad(TAG_INFO)} {begin_str}")

    @staticmethod
    def cal_export(path: str) -> None:
        """Calibration exported.

        Parameters
        ----------
        path : str
            Path to the exported calibration file.
        """
        import pathlib

        name = pathlib.Path(path).name
        name_str = _color(name, _C.BLUE) if _C.enabled() else name
        print(f"  {_tag_with_pad(TAG_CKPT)} calibration exported: {name_str}")

    @staticmethod
    def cal_loaded(path: str) -> None:
        """Calibration loaded.

        Parameters
        ----------
        path : str
            Path to the loaded calibration file.
        """
        import pathlib

        name = pathlib.Path(path).name
        name_str = _color(name, _C.BLUE) if _C.enabled() else name
        print(f"  {_tag_with_pad(TAG_CKPT)} calibration loaded: {name_str}")

    @staticmethod
    def info(msg: str) -> None:
        """Generic info message.

        Parameters
        ----------
        msg : str
            Message to print.
        """
        print(f"  {_tag_with_pad(TAG_INFO)} {msg}")

    @staticmethod
    def data(msg: str) -> None:
        """Generic data message.

        Parameters
        ----------
        msg : str
            Message to print.
        """
        print(f"  {_tag_with_pad(TAG_DATA)} {msg}")

    @staticmethod
    def warn(msg: str) -> None:
        """Warning message.

        Parameters
        ----------
        msg : str
            Warning message to print.
        """
        print(f"  {_tag_with_pad(TAG_WARN)} {msg}", file=sys.stderr)

    @staticmethod
    def error(msg: str) -> None:
        """Error message.

        Parameters
        ----------
        msg : str
            Error message to print.
        """
        print(f"  {_tag_with_pad(TAG_ERROR)} {msg}", file=sys.stderr)

    @staticmethod
    def disable_color() -> None:
        """Disable colored output globally."""
        Log.COLOR_ENABLED = False
        _C.disable()

    @staticmethod
    def enable_color() -> None:
        """Enable colored output (if TTY)."""
        Log.COLOR_ENABLED = True
        _C.enable()


# Convenience: disable colors on import if not TTY
if not _C.enabled():
    Log.disable_color()
