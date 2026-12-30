"""Tests of the scripts that are run from the terminal."""

import importlib.util
import pathlib
import pickle
import sys

import pytest

from calippo.calibration import Trainer
from calippo.dataloader import DataLoader
from calippo.models import Clements
from calippo.simulation import generate_synthetic_dataset
from calippo.tools import amplitude_fidelity

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def calibrate(monkeypatch, tmp_path):
    """Run ``calibrate.py`` with some arguments in an empty folder. Returns its folder and its results."""
    spec = importlib.util.spec_from_file_location("calibrate_script", SCRIPTS / "calibrate.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.chdir(tmp_path)

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["calibrate.py", *arguments, "--device", "cpu"])
        script.main()
        (out,) = (tmp_path / "outputs" / "calibrations").iterdir()
        with open(out / "results.pkl", "rb") as f:
            return out, pickle.load(f)

    return run


def test_calibrate_prints_and_saves_every_seed(calibrate, capsys):
    out, results = calibrate("clements", "6", "--seeds", "1", "2")
    assert [row["seed"] for row in results["rows"]] == [1, 2]
    assert all(row["reached"] and row["fidelity"] > 0.99999 for row in results["rows"])

    printed = capsys.readouterr().out
    assert printed.count("target reached") == 2 and "median" in printed and str(out.name) in printed

    # The saved calibration predicts the chip as well as the table says
    loader = DataLoader.from_file(results["settings"]["data"], batch_size=0, device="cpu")
    currents, amplitudes = loader.get_full_test()
    mesh = Clements(6, non_linear=True, unbalanced_beam_splitters=True, device="cpu", verbose=False)
    mesh.load_calibration(out / "calibration_2.pkl")
    assert amplitude_fidelity(amplitudes, mesh(currents)).mean() > 0.99998


def test_calibrate_interrupted(calibrate, capsys, monkeypatch):
    evaluate, calls = Trainer.evaluate, []

    def interrupted(self, *args):
        calls.append(1)
        if len(calls) > 10:
            raise KeyboardInterrupt
        return evaluate(self, *args)

    monkeypatch.setattr(Trainer, "evaluate", interrupted)
    out, results = calibrate("clements", "6", "--seeds", "1", "2")
    (row,) = results["rows"]  # the second training does not start
    assert row["interrupted"] and row["epochs"] > 0 and 0 < row["fidelity"] < 1
    assert (out / "calibration_1.pkl").exists()
    printed = capsys.readouterr().out
    assert "interrupted" in printed and "median" not in printed


@pytest.mark.parametrize("arguments", [["5"], ["6", "--data", "nothing.pkl"]], ids=["odd", "no file"])
def test_calibrate_wrong_arguments(calibrate, arguments):
    with pytest.raises(SystemExit):
        calibrate("bell", *arguments)


@pytest.mark.parametrize("redundant", [False, True])
def test_calibrate_wrong_heaters(calibrate, tmp_path, capsys, redundant):
    """The file and ``--redundant`` must agree: the message says what to do."""
    _, data = generate_synthetic_dataset(6, num_samples=20, seed=1, folder=tmp_path, redundant=not redundant)
    with pytest.raises(SystemExit):
        calibrate("bell", "6", "--data", str(data), *["--redundant"] * redundant)
    assert ("leave out --redundant" if redundant else "use --redundant") in capsys.readouterr().err
