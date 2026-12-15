import pickle
import subprocess
import sys
from argparse import Namespace

import pytest

from nmma.joint.main import changed_args, find_data_dump

RUN_TIMEOUT = 300


class TestFindDataDump:
    labels = ("first", "second")
    changes = dict(sampler="pocomc")

    def setup_method(self) -> None:
        self.single = self.outdir / "single"
        self.several = self.outdir / "several"
        for outdir, labels in [
            (self.single, self.labels[:1]),
            (self.several, self.labels),
        ]:
            (outdir / "data").mkdir(parents=True, exist_ok=True)
            for label in labels:
                with open(self.data_dump_file(outdir, label), "wb") as file:
                    pickle.dump(dict(args=Namespace(label=label)), file)

    def data_dump_file(self, outdir, label: str):
        return outdir / "data" / f"{label}_data_dump.pickle"

    def test_data_dump_given_as_outdir(self) -> None:
        label = self.labels[1]
        file = self.data_dump_file(self.several, label)
        data_dump, changes = find_data_dump(str(file), **self.changes)
        assert data_dump["args"].label == label
        assert changes == self.changes | dict(outdir=str(self.several))

    def test_label_selects_data_dump(self) -> None:
        for label in self.labels:
            data_dump, changes = find_data_dump(str(self.several), label)
            assert data_dump["args"].label == label
            assert changes == dict(outdir=str(self.several), label=label)

    def test_only_data_dump_without_label(self) -> None:
        data_dump, changes = find_data_dump(str(self.single))
        assert data_dump["args"].label == self.labels[0]
        assert changes == dict(outdir=str(self.single))

    def test_data_dump_is_left_unchanged(self) -> None:
        data_dump, _ = find_data_dump(str(self.single), **self.changes)
        assert vars(data_dump["args"]) == dict(label=self.labels[0])

    def test_several_data_dumps_without_label_are_ambiguous(self) -> None:
        with pytest.raises(ValueError, match="--label"):
            find_data_dump(str(self.several))

    def test_missing_data_dump(self) -> None:
        with pytest.raises(FileNotFoundError):
            find_data_dump(str(self.single), self.labels[1])
        with pytest.raises(FileNotFoundError):
            find_data_dump(str(self.outdir / "no_generation"))


class TestChangedArgs:
    stored = dict(label="stored", plot=False, sampler_kwargs=dict(nlive=100, dlogz=0.1))
    changes = dict(plot=True, sampler_kwargs=dict(dlogz=0.5))

    def test_changes_replace_stored_args(self) -> None:
        args = changed_args(Namespace(**self.stored), self.changes)
        assert (args.label, args.plot) == (self.stored["label"], self.changes["plot"])

    def test_sampler_kwargs_are_updated(self) -> None:
        args = changed_args(Namespace(**self.stored), self.changes)
        assert args.sampler_kwargs == dict(nlive=100, dlogz=0.5)

    def test_stored_args_are_left_unchanged(self) -> None:
        stored_args = Namespace(**self.stored)
        changed_args(stored_args, self.changes)
        assert vars(stored_args) == self.stored


class TestNMMAAnalysis:
    target_names = ("first_outdir", "second_outdir")

    def setup_method(self) -> None:
        self.targets = [self.outdir / name for name in self.target_names]
        for target in self.targets:
            target.mkdir(exist_ok=True)

    def test_second_target_is_rejected(self) -> None:
        entry_point = "from nmma.joint.main import nmma_analysis; nmma_analysis()"
        completed = subprocess.run(
            [sys.executable, "-c", entry_point, *map(str, self.targets)],
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT,
        )
        assert completed.returncode != 0
        assert f"unrecognized argument: {self.targets[1]}" in completed.stderr
