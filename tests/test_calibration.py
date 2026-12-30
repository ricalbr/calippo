"""Tests for calibration.py - TrainingPipeline, Trainer, and config classes."""

import pickle
import sys
import types
from unittest.mock import patch

import pytest
import torch

from calippo.calibration import (
    TrainingConfig,
    apply_constraints,
    read_checkpoint,
    state_dict_to_cpu,
    reinitialize_model_parameters,
    repair_crosstalk,
    Trainer,
    TrainingPipeline,
)
from calippo.dataloader import DataLoader
from calippo.models import Bell, Clements
from calippo.simulation import generate_random_calibration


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
def training_config(tmp_path):
    return TrainingConfig(
        max_epochs=50,
        check_interval=5,
        target_fidelity=0.99,
        initial_lr=1e-3,
        min_lr=1e-4,
        checkpoint_interval=25,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        min_checkpoint_epoch=10,
        min_checkpoint_fidelity=0.9,
        checkpoint_keep_last=2,
        escape_patience=5,
        max_escape_attempts=2,
        curriculum_nl_fidelity=0.95,
        curriculum_sigma_fidelity=0.9,
        overfit_patience=2,
        overfit_tol=1e-4,
    )


# ============================================================
# Tests for the configuration
# ============================================================

class TestTrainingConfig:
    def test_defaults(self):
        config = TrainingConfig()
        assert config.train_ratio == 0.8
        assert config.current_2pi == 10.0
        assert config.target_fidelity == 0.99999
        assert config.max_epochs == 500_000
        assert config.check_interval == 25
        assert config.checkpoint_interval == 300
        assert config.checkpoint_dir == "checkpoints/"
        assert config.min_checkpoint_epoch == 200
        assert config.min_checkpoint_fidelity == 0.95
        assert config.checkpoint_keep_last == 5
        assert config.escape_patience == 100
        assert config.max_escape_attempts == 20
        assert config.min_loss_rel_delta == 0.01
        assert config.curriculum_nl_fidelity == 0.99
        assert config.curriculum_sigma_fidelity == 0.98
        assert config.overfit_patience == 5
        assert config.overfit_tol == 1e-6
        assert config.seed == 42
        assert config.accumulation_steps == 1

    def test_unknown_setting_raises(self):
        with pytest.raises(TypeError):
            TrainingConfig(nonexistent=1)
        with pytest.raises(AttributeError):
            _ = TrainingConfig().nonexistent


# ============================================================
# Tests for Utility Functions
# ============================================================

class TestApplyConstraints:
    """Tests for apply_constraints function."""

    @pytest.mark.parametrize("arch", [Bell, Clements])
    @pytest.mark.parametrize("non_linear", [True, False])
    def test_known_signs(self, arch, non_linear):
        model = arch(6, non_linear=non_linear, unbalanced_beam_splitters=True, verbose=False)
        with torch.no_grad():
            for param in (model.xtalk, model.nl_factor):
                param.copy_(torch.randn_like(param))
        xtalk, nl_factor = model.xtalk.detach().clone(), model.nl_factor.detach().clone()
        apply_constraints(model)
        expected = xtalk.abs() * model.xtalk_sign
        expected.view(-1)[model.xtalk_sign_free] = xtalk.view(-1)[model.xtalk_sign_free]
        assert torch.equal(model.xtalk, expected)
        assert torch.equal(model.nl_factor, nl_factor.abs())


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


class TestRepairCrosstalk:
    @staticmethod
    def _set_xtalk(model, *bad):
        """Unit diagonal, zero elsewhere, and 10 in the ``bad`` entries."""
        with torch.no_grad():
            model.xtalk.zero_().fill_diagonal_(1.0).mul_(model.xtalk_mask)
            for entry in bad:
                model.xtalk[entry] = 10.0

    def test_good_matrix_is_not_touched(self, bell_model):
        self._set_xtalk(bell_model)
        before = {k: v.clone() for k, v in bell_model.state_dict().items()}
        assert repair_crosstalk(bell_model) == 0
        assert all(torch.equal(v, before[k]) for k, v in bell_model.state_dict().items())

    def test_bad_diagonal_gets_the_reference_and_a_new_phase(self, bell_model):
        self._set_xtalk(bell_model, (0, 0))
        phases = bell_model.static_phases.detach().clone()
        assert repair_crosstalk(bell_model) == 1
        assert bell_model.xtalk[0, 0] == 1.0
        changed = (bell_model.static_phases != phases).nonzero().flatten()
        assert changed.tolist() == [0]

    def test_bad_offdiagonal_keeps_its_sign(self, bell_model):
        i, j = next((i, j) for i, j in bell_model.xtalk_mask.nonzero().tolist() if i != j)
        self._set_xtalk(bell_model, (i, j))
        assert repair_crosstalk(bell_model) == 1
        assert bell_model.xtalk[i, j].item() == pytest.approx(0.1 * bell_model.xtalk_sign[i, j].item())

    def test_second_repair_finds_nothing(self, bell_model):
        i, j = next((i, j) for i, j in bell_model.xtalk_mask.nonzero().tolist() if i != j)
        self._set_xtalk(bell_model, (0, 0), (i, j))
        assert repair_crosstalk(bell_model) == 2
        assert repair_crosstalk(bell_model) == 0

    def test_redundant_chip(self):
        """Some heaters are on the lower arm of the others: their coefficients are large, and right."""
        model = Bell(12, non_linear=True, dtype=torch.float64, device="cpu", verbose=False, redundant=True)
        with torch.no_grad():  # decay of the measured chips with 12 and 20 modes
            model.xtalk.copy_(generate_random_calibration(model, decay_factor=0.32)[1])
        good = model.xtalk.detach().clone()
        assert repair_crosstalk(model) == 0
        assert torch.equal(model.xtalk, good)

        last = 23  # heater on the last waveguide of the second column
        with torch.no_grad():
            model.xtalk[12, last] = 0
        assert repair_crosstalk(model) == 1
        assert model.xtalk[12, last].item() == pytest.approx(good[12, last].item(), rel=0.1)


# ============================================================
# Tests for Trainer
# ============================================================

class TestTrainer:
    """Tests for Trainer class."""

    def test_trainer_init(self, bell_model, training_config: TrainingConfig):
        trainer = Trainer(bell_model, training_config)

        assert trainer.model is bell_model
        assert trainer.config is training_config
        assert trainer.lr == training_config.initial_lr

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
        training_config.max_epochs = 10
        training_config.check_interval = 5
        training_config.checkpoint_interval = 100  # Don't checkpoint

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
        training_config.max_epochs = 10
        training_config.check_interval = 5
        training_config.checkpoint_interval = 5
        training_config.min_checkpoint_epoch = 0
        training_config.min_checkpoint_fidelity = 0.0
        training_config.checkpoint_dir = str(tmp_path / "checkpoints")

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
        training_config.max_epochs = 10
        training_config.check_interval = 5
        training_config.checkpoint_interval = 100
        # Disable escape logic for this test
        training_config.escape_patience = 100
        training_config.max_escape_attempts = 100
        # Set low target fidelity so it doesn't stop early
        training_config.target_fidelity = 0.999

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
        training_config.max_epochs = 10
        training_config.check_interval = 5
        training_config.checkpoint_interval = 100

        trainer = Trainer(bell_model, training_config)
        pipeline = TrainingPipeline(trainer, training_config)

        pipeline.run(synthetic_loader)

        plot_path = tmp_path / "training.png"
        fig = pipeline.plot_training_results(save_path=plot_path, show=False)

        assert plot_path.exists()
        import matplotlib.pyplot as plt
        plt.close(fig)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ============================================================
# Tests for the training from random phases
# ============================================================

def _random_batches(model, n=64):
    currents = torch.rand(n, model.n_phases, dtype=model.dtype, device=model.device) * 10
    target = torch.rand(n, model.n_modes, model.n_modes, dtype=model.dtype, device=model.device)
    while True:
        yield currents, target


@pytest.fixture(scope="module", params=[Bell, Clements])
def synthetic_file(request, tmp_path_factory):
    """Dataset generated with seed 42, as the ones in data/."""
    path = tmp_path_factory.mktemp("data")
    truth = request.param(6, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float32, verbose=False)
    torch.manual_seed(42)
    with torch.no_grad():
        values = generate_random_calibration(truth)
        for param, value in zip((truth.static_phases, truth.xtalk, truth.nl_factor, truth.sigma), values):
            param.copy_(value)
        currents = torch.rand(3000, truth.n_phases) * 10
        power = truth(currents) ** 2
    with open(path / "dataset.pkl", "wb") as f:
        pickle.dump({"currents": currents, "u_exp": power, "u_the": power.to(torch.complex64)}, f)
    return request.param, path / "dataset.pkl", truth.static_phases.detach().cpu()


def _pipeline(arch, tmp_path, seed, max_epochs):
    config = TrainingConfig()
    config.max_epochs, config.check_interval, config.seed = max_epochs, 5, seed
    config.target_fidelity, config.checkpoint_dir = 0.99999, str(tmp_path)
    model = arch(6, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float32, verbose=False)
    return TrainingPipeline(Trainer(model, config), config)


def test_configs_of_old_checkpoints_can_be_read():
    """Checkpoints used to contain config classes that were removed."""
    assert pickle.loads(b"ccalippo.calibration\nEscapeConfig\n.") is types.SimpleNamespace


@pytest.mark.parametrize("module", ["calibration", "__main__", "calippo.calibration"])
def test_checkpoints_saved_from_another_folder_can_be_read(tmp_path, module):
    """The name of the module depends on how ``calibration.py`` was run."""
    before = {name: sys.modules.get(name) for name in ("calibration", "__main__")}
    for name, expected in (("TrainingConfig", TrainingConfig), ("EscapeConfig", types.SimpleNamespace)):
        (tmp_path / "checkpoint.pkl").write_bytes(f"c{module}\n{name}\n.".encode())
        assert read_checkpoint(tmp_path / "checkpoint.pkl") is expected
    (tmp_path / "checkpoint.pkl").write_bytes(b"not a pickle")
    with pytest.raises(pickle.UnpicklingError):
        read_checkpoint(tmp_path / "checkpoint.pkl")
    assert {name: sys.modules.get(name) for name in before} == before


class TestTrainingFromScratch:
    @pytest.mark.parametrize("arch", [Bell, Clements])
    def test_signs_that_the_layout_does_not_fix(self, arch, tmp_path):
        """Errors large enough to give both signs to the coefficients of the heaters halfway between two arms."""
        torch.manual_seed(5)
        chip = arch(6, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float32, verbose=False)
        with torch.no_grad():
            values = generate_random_calibration(chip, noise=0.1)
            for param, value in zip((chip.static_phases, chip.xtalk, chip.nl_factor, chip.sigma), values):
                param.copy_(value)
            currents = torch.rand(3000, chip.n_phases) * 10
            power = chip(currents) ** 2
        free = chip.xtalk_sign_free
        assert ((chip.xtalk * chip.xtalk_sign).view(-1)[free] < 0).any()

        pipeline = _pipeline(arch, tmp_path, seed=1, max_epochs=1500)
        loader = DataLoader(currents, power, torch.zeros_like(power), n_params=chip.training_parameters)
        reached, _, _ = pipeline.run(loader)
        assert reached
        found = pipeline.trainer.model
        assert (found.nl_factor >= 0).all()
        torch.testing.assert_close(
            found.xtalk.detach().view(-1)[free], chip.xtalk.detach().view(-1)[free], atol=5e-4, rtol=0
        )

    @pytest.mark.parametrize("arch", [Bell, Clements])
    def test_non_linear_factors_stay_positive(self, arch, tmp_path):
        """Even when the phases of the chip grow less than the squared current, and negative factors would fit better."""
        torch.manual_seed(5)
        chip = arch(6, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float32, verbose=False)
        with torch.no_grad():
            values = generate_random_calibration(chip)
            values[2].neg_()
            for param, value in zip((chip.static_phases, chip.xtalk, chip.nl_factor, chip.sigma), values):
                param.copy_(value)
            currents = torch.rand(3000, chip.n_phases) * 10
            power = chip(currents) ** 2
        pipeline = _pipeline(arch, tmp_path, seed=1, max_epochs=400)
        loader = DataLoader(currents, power, torch.zeros_like(power), n_params=chip.training_parameters)
        pipeline.run(loader)
        assert pipeline.trainer.model.nl_factor.requires_grad  # they were trained
        assert (pipeline.trainer.model.nl_factor >= 0).all() and (pipeline.best_weights["nl_factor"] >= 0).all()

    def test_counts_starts_and_repairs(self, synthetic_file, tmp_path):
        """What the training had to do, for the report. ``repair_crosstalk`` always finds 2 bad coefficients here."""
        arch, path, _ = synthetic_file
        pipeline = _pipeline(arch, tmp_path, seed=1, max_epochs=20)
        pipeline.config.finetune_patience = pipeline.config.check_interval = 1
        pipeline.config.min_loss_rel_delta = 1.0  # nothing counts as progress
        pipeline.config.max_escape_attempts = 3
        pipeline.trainer.evaluate = lambda currents, target: 0.97  # good for a start, not for the free cross-talk
        loader = DataLoader.from_file(path, n_params=pipeline.trainer.model.training_parameters)
        start = pipeline._start
        with patch("calippo.calibration.repair_crosstalk", return_value=2) as repair, patch.object(
            pipeline, "_start", side_effect=start
        ) as starts:
            pipeline.run(loader)
        assert repair.call_count > 1 and starts.call_count > 1
        stats = pipeline.export_stats()
        assert stats["random_starts"] == starts.call_count
        assert stats["repaired_crosstalk"] == 2 * repair.call_count

    def test_same_seed_does_not_start_at_the_truth(self, synthetic_file, tmp_path):
        arch, _, truth = synthetic_file
        pipeline = _pipeline(arch, tmp_path, seed=42, max_epochs=1)
        pipeline._set_seeds(42)
        reinitialize_model_parameters(pipeline.trainer.model, 10.0)
        error = (pipeline.trainer.model.static_phases.detach().cpu() - truth)[truth != 0]
        error = torch.remainder(error + torch.pi, 2 * torch.pi) - torch.pi
        assert error.abs().mean() > 0.5  # 1.57 for random phases

    def test_reaches_target_with_the_data_seed(self, synthetic_file, tmp_path):
        arch, path, _ = synthetic_file
        pipeline = _pipeline(arch, tmp_path, seed=42, max_epochs=1000)
        reached, _, fidelity = pipeline.run(DataLoader.from_file(path, n_params=pipeline.trainer.model.training_parameters))
        assert reached and 0.99999 <= fidelity <= 1 + 1e-6
        # the weights to export are those that reached the target
        assert pipeline.best_overall_fidelity == fidelity
        state = pipeline.trainer.model.state_dict()
        assert all(torch.equal(value, state[name].cpu()) for name, value in pipeline.best_weights.items())

    @pytest.mark.parametrize("fidelity, n_starts", [(0.97, 2), (0.995, 1)])
    def test_restarts_when_stuck_with_free_crosstalk(self, synthetic_file, tmp_path, fidelity, n_starts):
        """Heaters with a static phase wrong by pi look healthy, and stop the training below 0.99."""
        arch, path, _ = synthetic_file
        pipeline = _pipeline(arch, tmp_path, seed=1, max_epochs=6)  # free, 3 reductions, restart
        pipeline.config.finetune_patience = pipeline.config.check_interval = 1
        pipeline.config.min_loss_rel_delta = 1.0  # nothing counts as progress
        trainer, start, starts = pipeline.trainer, pipeline._start, []
        trainer.evaluate = lambda currents, target: fidelity
        pipeline._start = lambda: (starts.append(trainer.structure), start())
        with patch("calippo.calibration.repair_crosstalk", return_value=0):
            pipeline.run(DataLoader.from_file(path, n_params=trainer.model.training_parameters))
        assert len(starts) == n_starts
        assert (trainer.structure is None) == (n_starts == 1)
        if n_starts == 2:
            assert trainer.lr == pipeline.config.initial_lr

    def test_stops_at_the_smallest_learning_rate(self, synthetic_file, tmp_path):
        """Halved from 0.1 to the last value that is not below ``min_lr``, then nothing is left to try."""
        arch, path, _ = synthetic_file
        pipeline = _pipeline(arch, tmp_path, seed=1, max_epochs=100)
        pipeline.config.finetune_patience = pipeline.config.check_interval = 1
        pipeline.config.min_loss_rel_delta = 1.0  # nothing counts as progress
        pipeline.config.min_lr, pipeline.config.max_restarts = 0.02, 0
        pipeline.trainer.evaluate = lambda currents, target: 0.995
        with patch("calippo.calibration.repair_crosstalk", return_value=0):
            reached, last, _ = pipeline.run(
                DataLoader.from_file(path, n_params=pipeline.trainer.model.training_parameters)
            )
        assert not reached and last < 10
        assert sorted(set(pipeline.eval_history["lr"])) == pytest.approx([0.025, 0.05, 0.1])

    @staticmethod
    def _start_epochs(tmp_path, n_modes, fidelity, loss_of_start, max_epochs, redundant=False):
        """Epochs at which the pipeline makes a new start, and whether the cross-talk is still structured at the end.
        Nothing is trained: the loss is ``loss_of_start(start, epochs since then)`` and the fidelity is constant."""
        model = Bell(n_modes, dtype=torch.float32, device="cpu", verbose=False, redundant=redundant)
        config = TrainingConfig(max_epochs=max_epochs, check_interval=1, checkpoint_dir=str(tmp_path))
        trainer = Trainer(model, config)
        pipeline = TrainingPipeline(trainer, config)
        start, starts, epoch = pipeline._start, [], iter(range(max_epochs))

        def train_one_epoch(batches):
            now = next(epoch)
            return loss_of_start(len(starts), now - starts[-1])

        # A new start is made at the end of an epoch, so the next one is its first
        pipeline._start = lambda: (starts.append(pipeline.eval_history["epoch"][-1] + 1 if starts else 0), start())
        trainer.train_one_epoch, trainer.evaluate = train_one_epoch, lambda currents, target: fidelity
        data = torch.ones(4, model.n_phases), torch.ones(4, n_modes, n_modes)
        pipeline.run(types.SimpleNamespace(get_full_train=lambda: data, get_full_test=lambda: data, train=None, batch_size=4))
        return starts, trainer.structure is not None

    def test_every_start_gets_the_same_time(self, tmp_path):
        """A new start must not compete with the best loss of the one before, reached after many more epochs."""
        starts, _ = self._start_epochs(
            tmp_path, 6, 0.8, lambda start, epoch: start * 0.98 ** min(epoch, 150), max_epochs=600
        )
        assert len(starts) == 4
        assert starts[2] - starts[1] == starts[1] - starts[0] == starts[3] - starts[2] > 150

    @pytest.mark.parametrize("n_modes, patience", [(6, 25), (16, 100), (32, 400)])
    def test_large_meshes_get_more_patience(self, tmp_path, n_modes, patience):
        starts, _ = self._start_epochs(tmp_path, n_modes, 0.8, lambda start, epoch: 1.0, max_epochs=patience + 20)
        assert starts == [0, patience + 1]

    def test_restarts_when_the_repairs_never_end(self, tmp_path):
        """A start freed with some wrong static phases can need a repair at every check, without getting better."""
        with patch("calippo.calibration.repair_crosstalk", return_value=1):
            starts, _ = self._start_epochs(tmp_path, 6, 0.97, lambda start, epoch: 1.0, max_epochs=600)
        assert len(starts) == 2
        assert starts[1] > 20 * 25  # after all the attempts

    @pytest.mark.parametrize("n_modes, fidelity, good", [(20, 0.94, False), (32, 0.90, False), (32, 0.93, True)])
    def test_good_start_depends_on_the_number_of_modes(self, tmp_path, n_modes, fidelity, good):
        """At N=32 two cross-talk numbers reach 0.94 at best: a plateau there frees the matrix, it does not restart."""
        starts, structured = self._start_epochs(tmp_path, n_modes, fidelity, lambda start, epoch: 1.0, max_epochs=30)
        assert starts == [0]
        assert structured != good

    @pytest.mark.parametrize("redundant", [False, True])
    def test_good_start_of_a_redundant_chip(self, tmp_path, redundant):
        """The measured chip with 20 modes stops at 0.924 with two cross-talk numbers."""
        _, structured = self._start_epochs(tmp_path, 20, 0.92, lambda start, epoch: 1.0, 30, redundant)
        assert structured != redundant

    @staticmethod
    def _trainer_with_random_model(training_config):
        torch.manual_seed(0)
        model = Bell(6, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float64, device="cpu", verbose=False)
        with torch.no_grad():
            model.static_phases.copy_(6 * torch.rand(model.n_phases) * model.static_phases_mask)
            model.nl_factor.copy_(2e-3 * torch.rand(model.n_phases) * model.static_phases_mask)
        for param in model.parameters():
            param.requires_grad_(True)
        trainer = Trainer(model, training_config)
        batches = _random_batches(model)
        trainer.set_current_statistics(next(batches)[0])
        return model, trainer, batches

    def test_step_without_learning_rate_changes_nothing(self, training_config):
        """The step works in other variables: going there and back must give the same parameters."""
        model, trainer, batches = self._trainer_with_random_model(training_config)
        before = [p.detach().clone() for p in model.parameters()]
        for group in trainer.optimizer.param_groups:
            group["lr"] = 0.0
        trainer.train_one_epoch(batches)
        for param, old in zip(model.parameters(), before):
            torch.testing.assert_close(param.detach(), old)

    def test_overfitting_does_not_stop_the_start(self, synthetic_file, tmp_path):
        arch, path, _ = synthetic_file
        pipeline = _pipeline(arch, tmp_path, seed=1, max_epochs=21)
        loader = DataLoader.from_file(path, n_params=pipeline.trainer.model.training_parameters)
        with patch.object(TrainingPipeline, "_is_overfitting", return_value=True):
            _, epoch, _ = pipeline.run(loader)
        assert pipeline.trainer.structure is not None
        assert epoch == 20

    def test_crosstalk_step_keeps_the_mean_phases(self, training_config):
        """A cross-talk update must not move the average phases, or Adam crawls."""
        model, trainer, batches = self._trainer_with_random_model(training_config)
        for group in trainer.optimizer.param_groups:
            if group["name"] != "xtalk":
                group["lr"] = 0.0
        xtalk = model.xtalk.detach().clone()
        mean_phases = (model.static_phases + xtalk @ trainer.center).detach()
        for _ in range(3):
            trainer.train_one_epoch(batches)
        assert not torch.allclose(model.xtalk, xtalk)
        torch.testing.assert_close((model.static_phases + model.xtalk @ trainer.center).detach(), mean_phases)

    @pytest.mark.parametrize("arch", [Bell, Clements])
    def test_chunks_give_the_same_gradient(self, arch, training_config):
        model = arch(6, non_linear=True, unbalanced_beam_splitters=True, dtype=torch.float64, device="cpu", verbose=False)
        trainer = Trainer(model, training_config)
        for param in model.parameters():
            param.requires_grad_(True)
        trainer._step = lambda: None  # keep the gradients, no update
        currents, target = next(_random_batches(model, n=50))
        results = []
        for size, n_chunks in ((10**9, 1), (50 * 36 // 7, 7)):  # 7 uneven chunks
            training_config.cpu_chunk_size = size
            assert trainer._n_chunks(currents) == n_chunks
            loss = trainer.train_one_epoch(iter([(currents, target)] * 4))
            results.append([torch.tensor(loss), *(p.grad.clone() for p in model.parameters())])
        for whole, chunked in zip(*results):
            torch.testing.assert_close(chunked, whole)

    def test_accumulation_gives_the_mean_loss_and_gradient(self, training_config):
        model, trainer, _ = self._trainer_with_random_model(training_config)
        trainer._step = lambda: None  # keep the gradients, no update
        currents, target = next(_random_batches(model, n=40))
        results = []
        for steps, batches in ((1, [(currents, target)]), (2, list(zip(currents.chunk(2), target.chunk(2))))):
            training_config.accumulation_steps = steps
            loss = trainer.train_one_epoch(iter(batches))
            results.append([torch.tensor(loss), *(p.grad.clone() for p in model.parameters())])
        for whole, accumulated in zip(*results):
            torch.testing.assert_close(accumulated, whole)

    @pytest.mark.parametrize("arch", [Bell, Clements])
    def test_structured_crosstalk_has_two_parameters(self, arch, training_config, dtype):
        model = arch(6, dtype=dtype, verbose=False)
        trainer = Trainer(model, training_config)
        trainer.start_structured()
        trainer.init_optimizer(0.1)
        start = trainer.structure.detach().clone()
        for _ in range(3):
            trainer.train_one_epoch(_random_batches(model))
        assert not torch.allclose(trainer.structure, start)
        ampl, decay = 2 * torch.pi / 100 * trainer.structure[0].exp(), trainer.structure[1].sigmoid()
        expected = arch.compute_crosstalk_matrix(6, ampl.item(), decay.item(), dtype=dtype) * model.xtalk_mask.cpu()
        torch.testing.assert_close(model.xtalk.detach().cpu(), expected)

    @pytest.mark.parametrize("epochs", [30, 200])  # structured cross-talk, everything unfrozen
    def test_resume_keeps_the_fidelity(self, synthetic_file, tmp_path, epochs):
        arch, path, _ = synthetic_file
        first = _pipeline(arch, tmp_path, seed=1, max_epochs=epochs + 1)
        first.config.target_fidelity = 2.0  # never reached: both run to their last epoch
        params = first.trainer.model.training_parameters
        first.run(DataLoader.from_file(path, n_params=params))
        first._save_checkpoint(epochs)
        state = {k: v.clone() for k, v in first.trainer.model.state_dict().items()}
        structured = first.trainer.structure is not None

        second = _pipeline(arch, tmp_path, seed=1, max_epochs=epochs + 11)
        second.config.target_fidelity = 2.0
        loader = DataLoader.from_file(path, n_params=params)
        test = loader.get_full_test()
        before = first.trainer.evaluate(*test)
        second._load_checkpoint(next(iter(tmp_path.glob(f"*epoch_{epochs}.pkl"))))
        assert (second.trainer.structure is not None) == structured
        assert all(torch.equal(v, state[k]) for k, v in second.trainer.model.state_dict().items())
        _, last, _ = second.run(loader, resume_from=str(next(iter(tmp_path.glob(f"*epoch_{epochs}.pkl")))))
        assert second.trainer.evaluate(*test) > before - 0.005
        # the epochs go on from those of the checkpoint, and max_epochs is the total
        assert last == epochs + 10
        assert second.n_starts == first.n_starts and second.n_repairs >= first.n_repairs
        history = first.eval_history["epoch"]
        assert history[-1] == epochs
        assert second.eval_history["epoch"] == [*history, *range(epochs + 5, last + 1, 5)]
        assert second.loss_history["epoch"] == second.eval_history["epoch"]

    def test_resume_a_finished_training(self, synthetic_file, tmp_path):
        """No epochs left: nothing changes."""
        arch, path, _ = synthetic_file
        first, second = (_pipeline(arch, tmp_path, seed=1, max_epochs=21) for _ in range(2))
        loader = DataLoader.from_file(path, n_params=first.trainer.model.training_parameters)
        first.run(loader)
        first._save_checkpoint(20)
        reached, last, fidelity = second.run(loader, resume_from=str(next(tmp_path.glob("*epoch_20.pkl"))))
        assert not reached and last == 20
        assert fidelity == pytest.approx(first.trainer.evaluate(*loader.get_full_test()), abs=1e-6)
        assert second.eval_history == first.eval_history
