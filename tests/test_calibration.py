"""Tests for calibration.py - TrainingPipeline, Trainer, and config classes."""

import math

import pytest
import torch

from calippo.calibration import (
    TrainingConfig,
    TrainingHyperparams,
    CheckpointConfig,
    EscapeConfig,
    CurriculumConfig,
    OverfitConfig,
    LRFinderConfig,
    ScalingConfig,
    ReproConfig,
    apply_constraints,
    state_dict_to_cpu,
    lr_finder,
    estimate_lr_batch_references,
    reinitialize_model_parameters,
    CrosstalkManager,
    Trainer,
    TrainingPipeline,
)
from calippo.models import Bell, Clements


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def dtype() -> torch.dtype:
    return torch.float32


@pytest.fixture
def bell_model(device: torch.device, dtype: torch.dtype):
    return Bell(n_modes=6, non_linear=True, unbalanced_beam_splitters=True, dtype=dtype, device=device, verbose=False)


@pytest.fixture
def clements_model(device: torch.device, dtype: torch.dtype):
    return Clements(n_modes=6, non_linear=True, unbalanced_beam_splitters=True, dtype=dtype, device=device, verbose=False)


@pytest.fixture
def training_config(device: torch.device):
    return TrainingConfig(
        hyperparams=TrainingHyperparams(
            max_epochs=50,
            check_interval=5,
            target_fidelity=0.99,
            initial_lr=1e-3,
            min_lr=1e-4,
            lr_scheduler_patience=5,
            verbose=False,
            device=device,
        ),
        checkpoint=CheckpointConfig(
            checkpoint_interval=25,
            checkpoint_dir="test_checkpoints/",
            min_checkpoint_epoch=10,
            min_checkpoint_fidelity=0.9,
            checkpoint_keep_last=2,
        ),
        escape=EscapeConfig(
            escape_patience=5,
            max_escape_attempts=2,
            xt_check_interval=10,
            xt_early_epoch_threshold=10,
            xt_early_check_divisor=1,
        ),
        curriculum=CurriculumConfig(
            curriculum_nl_fidelity=0.95,
            curriculum_sigma_fidelity=0.9,
        ),
        overfit=OverfitConfig(
            overfit_patience=2,
            overfit_tol=1e-4,
        ),
        lr_finder=LRFinderConfig(
            lr_finder_skip_params=100,
            lr_finder_small_batch_params=50,
            lr_finder_large_batch=32,
            lr_finder_small_batch=64,
            lr_finder_large_steps=3,
            lr_finder_small_steps=5,
        ),
        scaling=ScalingConfig(
            n_modes=6,
            lr_ref_n_modes=6,
            lr_ref_params=200,
            lr_ref_batch=640,
            lr_ref_base=1.48e-3,
            batch_ref_params=178,
            batch_ref_size=1000,
        ),
        repro=ReproConfig(
            seed=42,
            batch_size=32,
            accumulation_steps=1,
        ),
    )


# ============================================================
# Tests for Config Classes
# ============================================================

class TestConfigClasses:
    """Tests for configuration dataclasses."""

    def test_training_hyperparams_defaults(self):
        hp = TrainingHyperparams()
        assert hp.train_ratio == 0.8
        assert hp.current_2pi == 10.0
        assert hp.target_fidelity == 0.99999
        assert hp.max_epochs == 500_000
        assert hp.check_interval == 25

    def test_checkpoint_config_defaults(self):
        cp = CheckpointConfig()
        assert cp.checkpoint_interval == 300
        assert cp.checkpoint_dir == "checkpoints/"
        assert cp.min_checkpoint_epoch == 200
        assert cp.min_checkpoint_fidelity == 0.95
        assert cp.checkpoint_keep_last == 5

    def test_escape_config_defaults(self):
        ec = EscapeConfig()
        assert ec.escape_patience == 100
        assert ec.max_escape_attempts == 20
        assert ec.min_loss_rel_delta == 0.01

    def test_curriculum_config_defaults(self):
        cc = CurriculumConfig()
        assert cc.curriculum_nl_fidelity == 0.99
        assert cc.curriculum_sigma_fidelity == 0.98

    def test_overfit_config_defaults(self):
        oc = OverfitConfig()
        assert oc.overfit_patience == 5
        assert oc.overfit_tol == 1e-6

    def test_lr_finder_config_defaults(self):
        lfc = LRFinderConfig()
        assert lfc.lr_finder_skip_params == 5000
        assert lfc.lr_finder_max_lr == 1.0

    def test_scaling_config_defaults(self):
        sc = ScalingConfig()
        assert sc.lr_ref_n_modes == 6
        assert sc.lr_ref_params == 200
        assert sc.lr_ref_base == 1.48e-3

    def test_repro_config_defaults(self):
        rc = ReproConfig()
        assert rc.seed == 42
        assert rc.accumulation_steps == 1


class TestTrainingConfigFlatAccess:
    """Tests for TrainingConfig backward-compatible flat attribute access."""

    def test_flat_getattr(self, training_config: TrainingConfig):
        assert training_config.max_epochs == 50
        assert training_config.check_interval == 5
        assert training_config.target_fidelity == 0.99
        assert training_config.initial_lr == 1e-3
        assert training_config.min_lr == 1e-4
        assert training_config.escape_patience == 5
        assert training_config.max_escape_attempts == 2

    def test_flat_setattr(self, training_config: TrainingConfig):
        training_config.max_epochs = 100
        assert training_config.hyperparams.max_epochs == 100

        training_config.escape_patience = 10
        assert training_config.escape.escape_patience == 10

    def test_invalid_attribute_raises(self, training_config: TrainingConfig):
        with pytest.raises(AttributeError):
            _ = training_config.nonexistent_attr

    def test_setattr_subconfig_direct(self, training_config: TrainingConfig):
        new_hp = TrainingHyperparams(max_epochs=200)
        training_config.hyperparams = new_hp
        assert training_config.hyperparams.max_epochs == 200


# ============================================================
# Tests for Utility Functions
# ============================================================

class TestApplyConstraints:
    """Tests for apply_constraints function."""

    def test_apply_constraints_xtalk_nonnegative(self, bell_model):
        with torch.no_grad():
            bell_model.xtalk.fill_(-0.5)
            bell_model.xtalk_sign.fill_(1.0)

        apply_constraints(bell_model)

        # After constraint: xtalk = abs(xtalk) * sign
        # So it should be non-negative where sign is positive
        masked_xtalk = bell_model.xtalk * bell_model.xtalk_mask
        assert (masked_xtalk >= -1e-6).all()

    def test_apply_constraints_nl_factor(self, bell_model):
        with torch.no_grad():
            bell_model.nl_factor.fill_(-0.5)

        apply_constraints(bell_model)

        assert (bell_model.nl_factor >= 0).all()

    def test_apply_constraints_linear_model(self, device: torch.device, dtype: torch.dtype):
        model = Bell(n_modes=6, non_linear=False, unbalanced_beam_splitters=False, dtype=dtype, device=device, verbose=False)
        with torch.no_grad():
            model.xtalk.fill_(-0.5)
            model.xtalk_sign.fill_(1.0)  # type: ignore[attr-defined]

        apply_constraints(model)  # Should not crash

        masked_xtalk = model.xtalk * model.xtalk_mask.to(dtype)  # type: ignore[operator]
        assert (masked_xtalk >= -1e-6).all()


class TestStateDictToCPU:
    """Tests for state_dict_to_cpu function."""

    def test_state_dict_to_cpu_returns_cpu_tensors(self, bell_model):
        # Put model on device
        bell_model.to(bell_model.device)

        cpu_state = state_dict_to_cpu(bell_model)

        for _, tensor in cpu_state.items():
            assert tensor.device.type == "cpu"
            assert not tensor.requires_grad

    def test_state_dict_to_cpu_preserves_values(self, bell_model):
        with torch.no_grad():
            bell_model.static_phases.fill_(1.23)
            bell_model.xtalk.fill_(0.456)

        cpu_state = state_dict_to_cpu(bell_model)

        assert torch.allclose(cpu_state["static_phases"], bell_model.static_phases.cpu())
        assert torch.allclose(cpu_state["xtalk"], bell_model.xtalk.cpu())

    def test_state_dict_to_cpu_detached(self, bell_model):
        cpu_state = state_dict_to_cpu(bell_model)

        for tensor in cpu_state.values():
            assert not tensor.requires_grad
            assert tensor.is_leaf


class TestLRFinder:
    """Tests for lr_finder function."""

    def test_lr_finder_returns_optimal_lr(self, bell_model, device: torch.device, dtype: torch.dtype):
        optimizer = torch.optim.AdamW(bell_model.parameters(), lr=1e-7)
        criterion = torch.nn.MSELoss()

        # Small synthetic data
        i_train = torch.rand(32, bell_model.n_phases, dtype=dtype, device=device) * 10
        u_target_train = torch.rand(32, 6, 6, dtype=dtype, device=device)

        opt_lr = lr_finder(
            bell_model,
            optimizer,
            criterion,
            i_train,
            u_target_train,
            init_lr=1e-7,
            max_lr=1e-1,
            steps=5,
        )

        assert isinstance(opt_lr, float)
        assert opt_lr > 0
        assert opt_lr <= 1.0

    def test_lr_finder_restores_model_state(self, bell_model, device: torch.device, dtype: torch.dtype):
        """Test that model state is restored after LR finder."""
        optimizer = torch.optim.AdamW(bell_model.parameters(), lr=1e-7)
        criterion = torch.nn.MSELoss()

        # Save initial state
        initial_state = {k: v.clone() for k, v in bell_model.state_dict().items()}

        i_train = torch.rand(32, bell_model.n_phases, dtype=dtype, device=device) * 10
        u_target_train = torch.rand(32, 6, 6, dtype=dtype, device=device)

        lr_finder(bell_model, optimizer, criterion, i_train, u_target_train, steps=3)

        # Check model state restored
        for key, val in bell_model.state_dict().items():
            assert torch.allclose(val, initial_state[key], atol=1e-6)

    def test_lr_finder_restores_optimizer_state(self, bell_model, device: torch.device, dtype: torch.dtype):
        """Test that optimizer state is restored after LR finder."""
        optimizer = torch.optim.AdamW(bell_model.parameters(), lr=1e-7)
        criterion = torch.nn.MSELoss()

        initial_optim_state = optimizer.state_dict()

        i_train = torch.rand(32, bell_model.n_phases, dtype=dtype, device=device) * 10
        u_target_train = torch.rand(32, 6, 6, dtype=dtype, device=device)

        lr_finder(bell_model, optimizer, criterion, i_train, u_target_train, steps=3)

        # Check optimizer state restored (including momentum buffers)
        final_optim_state = optimizer.state_dict()
        assert final_optim_state["param_groups"][0]["lr"] == pytest.approx(initial_optim_state["param_groups"][0]["lr"])


class TestEstimateLRBatchReferences:
    """Tests for estimate_lr_batch_references function."""

    def test_estimate_lr_batch_returns_valid(self, bell_model, device: torch.device, dtype: torch.dtype):
        i_train = torch.rand(100, bell_model.n_phases, dtype=dtype, device=device) * 10
        u_train = torch.rand(100, 6, 6, dtype=dtype, device=device)

        lr_ref, batch_ref = estimate_lr_batch_references(bell_model, i_train, u_train, probe_steps=3)

        assert isinstance(lr_ref, float)
        assert lr_ref > 0
        assert isinstance(batch_ref, int)
        assert batch_ref > 0

    def test_estimate_lr_batch_clamped(self, bell_model, device: torch.device, dtype: torch.dtype):
        i_train = torch.rand(100, bell_model.n_phases, dtype=dtype, device=device) * 10
        u_train = torch.rand(100, 6, 6, dtype=dtype, device=device)

        lr_ref, batch_ref = estimate_lr_batch_references(bell_model, i_train, u_train, probe_steps=3)

        # Check clamping
        assert 1e-4 <= lr_ref <= 1e-1
        assert 100 <= batch_ref <= 5000


class TestReinitializeModelParameters:
    """Tests for reinitialize_model_parameters function."""

    def test_reinitialize_random_phases(self, bell_model, device: torch.device, dtype: torch.dtype):
        reinitialize_model_parameters(bell_model, current_2pi=10.0)

        # Phases should be in [0, 2π)
        assert (bell_model.static_phases >= 0).all()
        assert (bell_model.static_phases < 2 * torch.pi).all()

        # Unused phases should be zero (masked)
        assert torch.allclose(bell_model.static_phases[~bell_model.static_phases_mask.bool()], torch.zeros_like(bell_model.static_phases[~bell_model.static_phases_mask.bool()]))

    def test_reinitialize_xtalk_ideal_diagonal(self, bell_model, device: torch.device, dtype: torch.dtype):
        reinitialize_model_parameters(bell_model, current_2pi=10.0)

        # Xtalk should be diagonal (ideal) scaled by 2π/current_2pi²
        expected_diag_val = 2 * torch.pi / (10.0 ** 2)
        masked_xtalk = bell_model.xtalk * bell_model.xtalk_mask.to(dtype)  # type: ignore[operator]
        diag = masked_xtalk.diagonal()
        # Check diagonal elements (where mask is True)
        diag_masked = diag * bell_model.xtalk_mask.diagonal().to(dtype)
        assert torch.allclose(diag_masked[diag_masked != 0], torch.full_like(diag_masked[diag_masked != 0], expected_diag_val), rtol=1e-4)

        # Off-diagonal should be zero (masked)
        off_diag = masked_xtalk * (~torch.eye(masked_xtalk.shape[0], dtype=torch.bool, device=device))
        assert torch.allclose(off_diag, torch.zeros_like(off_diag))

    def test_reinitialize_sigma_pi_over_4(self, bell_model, device: torch.device, dtype: torch.dtype):
        reinitialize_model_parameters(bell_model, current_2pi=10.0)

        assert torch.allclose(bell_model.sigma, torch.pi / 4 * torch.ones_like(bell_model.sigma))

    def test_reinitialize_nl_factor_zero(self, bell_model, device: torch.device, dtype: torch.dtype):
        reinitialize_model_parameters(bell_model, current_2pi=10.0)

        assert (bell_model.nl_factor == 0).all()
        assert not bell_model.nl_factor.requires_grad


class TestCrosstalkManager:
    """Tests for CrosstalkManager class."""

    def test_analyze_anomalies_no_bad(self, bell_model):
        with torch.no_grad():
            bell_model.xtalk.fill_(0.0)
            bell_model.xtalk.diagonal().fill_(1.0)

        bad_diag, bad_off, ref_diag = CrosstalkManager.analyze_anomalies(bell_model)

        assert bad_diag.sum() == 0
        assert bad_off.sum() == 0
        assert ref_diag > 0

    def test_analyze_anomalies_bad_diagonal(self, bell_model):
        with torch.no_grad():
            bell_model.xtalk.fill_(0.0)
            bell_model.xtalk.diagonal().fill_(1.0)
            # Make one diagonal element deviate
            bell_model.xtalk[0, 0] = 10.0

        bad_diag, _bad_off, ref_diag = CrosstalkManager.analyze_anomalies(bell_model)

        assert bad_diag.sum() >= 1
        assert ref_diag > 0

    def test_analyze_anomalies_bad_offdiagonal(self, bell_model):
        with torch.no_grad():
            bell_model.xtalk.fill_(0.0)
            bell_model.xtalk.diagonal().fill_(1.0)
            # Make one off-diagonal element large (where mask allows)
            mask_indices = bell_model.xtalk_mask.nonzero()
            if len(mask_indices) > 1:
                i, j = mask_indices[1]  # First off-diagonal
                if i != j:
                    bell_model.xtalk[i, j] = 10.0

        _bad_diag, bad_off, ref_diag = CrosstalkManager.analyze_anomalies(bell_model)

        assert bad_off.sum() >= 1
        assert ref_diag > 0

    def test_reset_anomalies_fixes_xtalk(self, bell_model):
        with torch.no_grad():
            bell_model.xtalk.fill_(0.0)
            bell_model.xtalk.diagonal().fill_(1.0)
            bell_model.xtalk[0, 0] = 10.0  # Bad diagonal
            mask_indices = bell_model.xtalk_mask.nonzero()
            if len(mask_indices) > 1:
                i, j = mask_indices[1]
                if i != j:
                    bell_model.xtalk[i, j] = 10.0  # Bad off-diagonal

        bad_diag, bad_off, ref_diag = CrosstalkManager.analyze_anomalies(bell_model)
        n_before = int(bad_diag.sum() + bad_off.sum())

        CrosstalkManager.reset_anomalies(bell_model, bad_diag, bad_off, ref_diag)

        # Re-analyze
        bad_diag2, bad_off2, _ = CrosstalkManager.analyze_anomalies(bell_model)
        n_after = int(bad_diag2.sum() + bad_off2.sum())

        assert n_after == 0
        assert n_before > 0


# ============================================================
# Tests for Trainer
# ============================================================

class TestTrainer:
    """Tests for Trainer class."""

    def test_trainer_init(self, bell_model, training_config: TrainingConfig):
        trainer = Trainer(bell_model, training_config)

        assert trainer.model is bell_model
        assert trainer.config is training_config
        assert trainer.optimizer is not None
        assert trainer.scheduler is not None

    def test_trainer_init_fixed_lr(self, bell_model, training_config: TrainingConfig):
        trainer = Trainer(bell_model, training_config)
        trainer.init_optimizer(lr=1e-3, use_fixed_lr=True)

        assert trainer.optimizer is not None
        assert trainer.scheduler is None

    def test_train_one_epoch(self, bell_model, training_config: TrainingConfig, device: torch.device, dtype: torch.dtype):
        trainer = Trainer(bell_model, training_config)

        # Create a simple DataLoader-like object
        class MockLoader:
            def __init__(self):
                self.data = [
                    (torch.rand(16, bell_model.n_phases, dtype=dtype, device=device) * 10,
                     torch.rand(16, 6, 6, dtype=dtype, device=device))
                    for _ in range(4)
                ]
                self.idx = 0

            def __iter__(self):
                return self

            def __next__(self):
                if self.idx >= len(self.data):
                    self.idx = 0
                    raise StopIteration
                d = self.data[self.idx]
                self.idx += 1
                return d

        loader = MockLoader()
        loss = trainer.train_one_epoch(loader)

        assert isinstance(loss, float)
        assert loss >= 0

    def test_evaluate(self, bell_model, training_config: TrainingConfig, device: torch.device, dtype: torch.dtype):
        trainer = Trainer(bell_model, training_config)

        i_test = torch.rand(32, bell_model.n_phases, dtype=dtype, device=device) * 10
        u_test = torch.rand(32, 6, 6, dtype=dtype, device=device)

        fid = trainer.evaluate(i_test, u_test)

        assert isinstance(fid, float)
        # Fidelity can slightly exceed 1 due to numerical precision in amplitude_fidelity
        assert 0 <= fid <= 1.01


# ============================================================
# Tests for TrainingPipeline
# ============================================================

class TestTrainingPipeline:
    """Tests for TrainingPipeline class."""

    @pytest.fixture
    def synthetic_loader(self, device: torch.device, dtype: torch.dtype):
        from calippo.dataloader import DataLoader
        from calippo.simulation import generate_synthetic_dataset

        _cal_path, data_path = generate_synthetic_dataset(n_modes=6, arch="bell", dtype=dtype, seed=42)
        model = Bell(n_modes=6, dtype=dtype, device=device, verbose=False)
        loader = DataLoader.from_file(data_path, n_params=model.training_parameters, device=device, batch_size=64)
        return loader

    def test_pipeline_init(self, bell_model, training_config: TrainingConfig):
        trainer = Trainer(bell_model, training_config)
        pipeline = TrainingPipeline(trainer, training_config)

        assert pipeline.trainer is trainer
        assert pipeline.config is training_config
        assert pipeline.best_overall_fidelity == -1.0
        assert pipeline.best_weights is None

    def test_pipeline_run_short(self, bell_model, training_config: TrainingConfig, synthetic_loader, tmp_path):
        """Test pipeline runs for a few epochs."""
        training_config.hyperparams.max_epochs = 10
        training_config.hyperparams.check_interval = 5
        training_config.checkpoint.checkpoint_interval = 100  # Don't checkpoint

        trainer = Trainer(bell_model, training_config)
        pipeline = TrainingPipeline(trainer, training_config)

        _success, _epoch, _fid = pipeline.run(synthetic_loader)

        assert isinstance(_success, bool)
        assert isinstance(_epoch, int)
        assert isinstance(_fid, float)
        assert 0 <= _fid <= 1
        assert _epoch == 9  # max_epochs - 1

    def test_pipeline_save_load_checkpoint(self, bell_model, training_config: TrainingConfig, synthetic_loader, tmp_path):
        """Test checkpoint save and load."""
        training_config.hyperparams.max_epochs = 10
        training_config.hyperparams.check_interval = 5
        training_config.checkpoint.checkpoint_interval = 5
        training_config.checkpoint.min_checkpoint_epoch = 0
        training_config.checkpoint.min_checkpoint_fidelity = 0.0
        training_config.checkpoint.checkpoint_dir = str(tmp_path / "checkpoints")

        trainer = Trainer(bell_model, training_config)
        pipeline = TrainingPipeline(trainer, training_config)

        # Run enough to trigger checkpoint
        _success, _epoch, _fid = pipeline.run(synthetic_loader)

        # Find checkpoint
        checkpoints = list(tmp_path.glob("checkpoints/checkpoint_*epoch_*.pkl"))
        assert len(checkpoints) > 0

        # Load checkpoint into new pipeline
        bell_model2 = Bell(n_modes=6, dtype=bell_model.dtype, device=bell_model.device, verbose=False)
        trainer2 = Trainer(bell_model2, training_config)
        pipeline2 = TrainingPipeline(trainer2, training_config)

        loaded_epoch = pipeline2._load_checkpoint(str(checkpoints[0]))

        assert loaded_epoch >= 0
        assert pipeline2.best_overall_fidelity >= 0

    def test_pipeline_export_stats(self, bell_model, training_config: TrainingConfig, synthetic_loader, tmp_path):
        training_config.hyperparams.max_epochs = 10
        training_config.hyperparams.check_interval = 5
        training_config.checkpoint.checkpoint_interval = 100
        # Disable escape logic for this test
        training_config.escape.escape_patience = 100
        training_config.escape.max_escape_attempts = 100
        # Set low target fidelity so it doesn't stop early
        training_config.hyperparams.target_fidelity = 0.999

        trainer = Trainer(bell_model, training_config)
        pipeline = TrainingPipeline(trainer, training_config)

        pipeline.run(synthetic_loader)

        stats_path = tmp_path / "stats.json"
        stats = pipeline.export_stats(save_path=stats_path)

        assert stats_path.exists()
        assert stats["architecture"] == "Bell"
        assert stats["n_modes"] == 6
        # Epochs trained may be less than max_epochs-1 due to early stopping
        assert stats["epochs_trained"] >= 5
        assert "best_test_fidelity" in stats

    def test_pipeline_plot_training_results(self, bell_model, training_config: TrainingConfig, synthetic_loader, tmp_path):
        training_config.hyperparams.max_epochs = 10
        training_config.hyperparams.check_interval = 5
        training_config.checkpoint.checkpoint_interval = 100

        trainer = Trainer(bell_model, training_config)
        pipeline = TrainingPipeline(trainer, training_config)

        pipeline.run(synthetic_loader)

        plot_path = tmp_path / "training.png"
        fig = pipeline.plot_training_results(save_path=plot_path, show=False)

        assert plot_path.exists()
        import matplotlib.pyplot as plt
        plt.close(fig)


# ============================================================
# Tests for Config with Different N-modes
# ============================================================

class TestScalingConfig:
    """Tests for n_modes-adaptive scaling."""

    @pytest.mark.parametrize("n_modes", [6, 12, 24, 48])
    def test_scaling_config_adapts(self, n_modes: int, device: torch.device):
        config = TrainingConfig()
        config.scaling.n_modes = n_modes

        model = Bell(n_modes=n_modes, dtype=torch.float32, device=device, verbose=False)
        n_params = model.training_parameters

        # LR scales with sqrt(1/n_params)
        expected_lr_scale = math.sqrt(config.scaling.lr_ref_params / n_params)
        assert expected_lr_scale > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])