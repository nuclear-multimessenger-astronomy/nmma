import json
import shutil
import signal
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import psutil
import pytest
import yaml
from bilby.core.likelihood import Likelihood
from bilby.core.prior import PriorDict, Uniform

from nmma.core import parallel_sampler
from nmma.core.parallel_sampler import set_pool_worker
from nmma.core.parsing import nmma_base_parsing
from nmma.core.runners import (
    build_pool_worker,
    distribute_sub_runs,
    init_pool_worker,
    multi_analysis_loop,
    pbilby_sampling,
    split_sweep,
    sub_run_args,
    sub_run_changes,
)

N_PHYSICAL_CORES = psutil.cpu_count(logical=False) or 1
MIN_MPI_RANKS = 3
MAX_MPI_RANKS = 6
N_MPI_RANKS = max(MIN_MPI_RANKS, min(N_PHYSICAL_CORES, MAX_MPI_RANKS))
# local processes, as many as the pool workers under mpirun
N_LOCAL_PROCESSES = N_MPI_RANKS - 1
RUN_TIMEOUT = 600
needs_mpirun = pytest.mark.skipif(
    shutil.which("mpirun") is None or N_PHYSICAL_CORES < N_MPI_RANKS,
    reason=f"needs mpirun with {N_MPI_RANKS} slots (physical cores)",
)
EXAMPLE_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "example_files"
    / "multi_config_analysis"
    / "config.yaml"
)
INJECTION_TABLE = (
    Path(__file__).resolve().parents[2]
    / "example_files"
    / "sim_events"
    / "injections.dat"
)


class BoundedGaussianLikelihood(Likelihood):
    """Gaussian log-likelihood in x, returning ``outside_value`` instead for
    x < ``cut`` (like a likelihood constraint), so that the rejection of bad
    values has something real to act on."""

    meta_data = {}

    def __init__(
        self, mean: float, sigma: float, cut: float, outside_value: float = -np.inf
    ):
        super().__init__()
        self.mean = mean
        self.sigma = sigma
        self.cut = cut
        self.outside_value = outside_value

    def log_likelihood(self, parameters=None) -> float:
        if parameters["x"] < self.cut:
            return self.outside_value
        return -0.5 * ((parameters["x"] - self.mean) / self.sigma) ** 2

    def noise_log_likelihood(self) -> float:
        return 0.0

    def posterior_conversion(self, posterior):
        return posterior


def assert_succeeded(completed: subprocess.CompletedProcess, err_tail=2000) -> None:
    """The run in ``completed`` exited with 0; shows its stderr otherwise."""
    assert completed.returncode == 0, completed.stderr[-err_tail:]


def parse_analysis_args(cli_args):
    "Arguments of a lightcurve analysis, parsed from ``cli_args``"
    # imported here, as importing nmma.em initialises JAX, which must not happen
    # in this module run as the script of the local pool runs (see __main__)
    from nmma.em.em_parsing import multi_wavelength_analysis_parser

    return nmma_base_parsing(multi_wavelength_analysis_parser, cli_args=cli_args)


class PoolWorkerSetup:
    """A small real prior and likelihood, and the pool worker built from them;
    shared by the tests of the pool worker and of the samplers."""

    seed = 1
    parameter_names = ["x", "phi", "psi"]
    x_range = (-1.0, 1.0)
    # BoundedGaussianLikelihood: Gaussian in x, and outside_value below x_cut
    x_mean = 0.3
    x_sigma = 0.1
    x_cut = -0.5
    label = "worker_test"
    termination_signals = (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)

    @classmethod
    def setup_class(cls) -> None:
        # one Namespace per test class, built from the class's own outdir,
        # which starts empty and is shared by the tests of the class
        cls.args = Namespace(outdir=str(cls.outdir), label=cls.label)

    def setup_method(self) -> None:
        # handlers installed by a test must not outlive it
        self.original_handlers = {
            s: signal.getsignal(s) for s in self.termination_signals
        }
        self.prior = self.build_prior(self.x_range)
        self.likelihood_kwargs = dict(
            mean=self.x_mean, sigma=self.x_sigma, cut=self.x_cut
        )
        self.likelihood = BoundedGaussianLikelihood(**self.likelihood_kwargs)
        self.worker = build_pool_worker(
            self.args, self.prior, self.likelihood, injection_parameters=None
        )
        self.rstate = np.random.default_rng(self.seed)

    def teardown_method(self) -> None:
        for signum, handler in self.original_handlers.items():
            signal.signal(signum, handler)

    def build_prior(self, x_range: tuple[float, float]) -> PriorDict:
        """Uniform prior over ``parameter_names``: x in ``x_range``, with a
        periodic phi and a reflective psi."""
        x, phi, psi = self.parameter_names
        return PriorDict(
            {
                x: Uniform(*x_range, name=x),
                phi: Uniform(0.0, 2 * np.pi, name=phi, boundary="periodic"),
                psi: Uniform(0.0, np.pi, name=psi, boundary="reflective"),
            }
        )


class TestBuildPoolWorker(PoolWorkerSetup):
    def test_setup(self) -> None:
        assert self.worker.outdir == str(self.outdir)
        assert self.worker.label == self.label
        assert self.worker._search_parameter_keys == self.parameter_names

    def test_meta_data_holds_likelihood_meta_data(self) -> None:
        # compared by bilby with the meta data of a cached result
        assert self.worker.meta_data == dict(likelihood=self.likelihood.meta_data)

    def test_termination_signal_handlers(self) -> None:
        for signum in self.termination_signals:
            assert signal.getsignal(signum) == signal.SIG_IGN

    def test_init_pool_worker_sets_the_worker_of_the_pool_functions(self) -> None:
        init_pool_worker(
            self.args, self.prior, self.likelihood, injection_parameters=None
        )
        try:
            assert parallel_sampler.worker.label == self.label
            assert parallel_sampler.worker is not self.worker
        finally:
            set_pool_worker(None)


@needs_mpirun
class TestIdlingMPIPool:
    def test_map(self) -> None:
        # just do a very silly test of the mapping
        tasks = [-1, -2, -3, -4, -5]
        script = (
            "from nmma.core.runners import IdlingMPIPool\n"
            "with IdlingMPIPool() as pool:\n"
            f"    print(pool.map(abs, {tasks}))\n"
        )

        completed = subprocess.run(
            ["mpirun", "-n", str(N_MPI_RANKS), sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT,
        )
        assert_succeeded(completed)
        assert completed.stdout.strip() == str([abs(t) for t in tasks])


class TestMultiAnalysisLoop:
    """Expansion of --multi/--matrix sweeps into sub-runs, their distribution over
    MPI ranks, and writing them as configs and scripts, without sampling. Sweeps
    written from a config use the example base config of a lightcurve analysis."""

    label = "sweep"
    swept_argument = "nlive"
    swept_values = [100, 200, 300]
    matrix = {"sampler": ["dynesty", "pocomc"], "nlive": [100, 200]}
    long_value = "a_value_much_longer_than_twenty_characters"
    sampler_matrix = {"n_active": [128, 256, 512], "pytorch_threads": [1, 4, 8]}
    n_ranks = 2
    rank = 1
    named_run = "seed_43"
    n_injections = 3
    stored_sampler_kwargs = {"n_active": 16, "n_total": 64}
    multi_sampler_kwargs = {"n_total": 128}
    matrix_sampler_kwargs = [{"n_active": 32}, {"flow_passes": 3}]
    template = (
        "#!/bin/bash\n#SBATCH --job-name={{label}}\n"
        "mpirun lightcurve-analysis {{config}} # results in {{outdir}}\n"
    )

    def setup_method(self):
        self.args = parse_analysis_args([])
        self.args.label = self.label
        self.base_config = yaml.safe_load(EXAMPLE_CONFIG.read_text())
        self.named_runs = self.base_config["multi"]

    def copy_example_config(self, directory: Path, **extra) -> Path:
        "The example config in ``directory``, with ``extra`` settings added"
        config = directory / EXAMPLE_CONFIG.name
        shutil.copy(EXAMPLE_CONFIG, config)
        if extra:
            config.write_text(yaml.safe_dump(self.base_config | extra, sort_keys=False))
        return config

    def written_config(self, label: str, injection_num: int | None = None) -> Path:
        outdir = Path(self.base_config["outdir"])
        if injection_num is not None:
            outdir /= str(injection_num)
        return outdir / f"{label}.yaml"

    def per_injection_config(self, directory: Path, **extra) -> Path:
        """The example config in ``directory``, sweeping over the first
        ``n_injections`` rows of the example injection table instead of ``multi``,
        and written with the template"""
        injection_file = directory / INJECTION_TABLE.name
        with open(INJECTION_TABLE) as table:
            head = [next(table) for _ in range(self.n_injections + 1)]
        injection_file.write_text("".join(head))
        template = directory / "template.sh"
        template.write_text(self.template)
        self.base_config = {
            key: value for key, value in self.base_config.items() if key != "multi"
        }
        settings = {
            "injection-file": str(injection_file),
            "per-injection": True,
            "bash-template": str(template),
        }
        return self.copy_example_config(directory, **(settings | extra))

    def test_without_sweep_a_single_unchanged_run(self):
        assert sub_run_changes(self.label) == [(self.label, {})]

    def test_multi_sweeps_one_argument_over_its_values(self):
        runs = sub_run_changes(self.label, {self.swept_argument: self.swept_values})
        assert runs == [
            (f"{self.label}_{i}", {self.swept_argument: value})
            for i, value in enumerate(self.swept_values)
        ]

    def test_multi_runs_named_variants(self):
        runs = sub_run_changes(self.label, self.named_runs)
        assert runs == [
            (f"{self.label}_reference", {}),
            (f"{self.label}_seed_43", {"generation_seed": 43}),
            (f"{self.label}_small_error", {"em_error_budget": 0.1}),
            (f"{self.label}_gr_only", {"filters": ["ztfg", "ztfr"]}),
        ]

    def test_multi_runs_a_single_named_variant(self):
        single = {self.named_run: self.named_runs[self.named_run]}
        runs = sub_run_changes(self.label, single)
        assert runs == [(f"{self.label}_{self.named_run}", {"generation_seed": 43})]

    def test_multi_of_neither_form_is_rejected(self):
        with pytest.raises(ValueError):
            sub_run_changes(self.label, {"nlive": 100, "sampler": "dynesty"})

    def test_matrix_runs_every_combination(self):
        runs = sub_run_changes(self.label, matrix=self.matrix)
        assert runs == [
            (f"{self.label}_dynesty_100", {"sampler": "dynesty", "nlive": 100}),
            (f"{self.label}_dynesty_200", {"sampler": "dynesty", "nlive": 200}),
            (f"{self.label}_pocomc_100", {"sampler": "pocomc", "nlive": 100}),
            (f"{self.label}_pocomc_200", {"sampler": "pocomc", "nlive": 200}),
        ]

    def test_long_matrix_values_are_labelled_by_index(self):
        matrix = {"prior-file": ["short", self.long_value]}
        labels = [label for label, _ in sub_run_changes(self.label, matrix=matrix)]
        assert labels == [f"{self.label}_short", f"{self.label}_prior_file_1"]

    def test_multi_and_matrix_are_crossed(self):
        matrix = {"sampler": self.matrix["sampler"]}
        runs = sub_run_changes(self.label, self.named_runs, matrix)
        assert len(runs) == len(self.named_runs) * len(matrix["sampler"])
        assert runs[3] == (
            f"{self.label}_seed_43_pocomc",
            {"generation_seed": 43, "sampler": "pocomc"},
        )

    def test_split_sweep_splits_the_matrix_by_argument(self):
        cheap = {self.swept_argument}
        expensive_sweep, cheap_sweep = split_sweep(
            None, self.matrix, cheap.__contains__
        )
        assert expensive_sweep == (None, {"sampler": self.matrix["sampler"]})
        assert cheap_sweep == (None, {"nlive": self.matrix["nlive"]})

    def test_split_sweep_keeps_multi_whole(self):
        cheap = {self.swept_argument, "generation_seed"}
        # the runs of named_runs also change em_error_budget and filters
        mixed_split = split_sweep(self.named_runs, None, cheap.__contains__)
        assert mixed_split == ((self.named_runs, None), (None, None))
        cheap_multi = {self.swept_argument: self.swept_values}
        cheap_split = split_sweep(cheap_multi, None, cheap.__contains__)
        assert cheap_split == ((None, None), (cheap_multi, None))

    def test_sweep_of_unknown_arguments_sweeps_sampler_kwargs(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        template = tmp_path / "template.sh"
        template.write_text(self.template)
        self.base_config = {
            key: value for key, value in self.base_config.items() if key != "multi"
        }
        settings = {
            "bash-template": str(template),
            "matrix": self.sampler_matrix,
            "sampler-kwargs": self.stored_sampler_kwargs,
        }
        base = self.copy_example_config(tmp_path, **settings)
        multi_analysis_loop(parse_analysis_args([str(base)]), analysis_setup=None)

        written = [
            yaml.safe_load(config.read_text())["sampler-kwargs"]
            for config in Path(self.base_config["outdir"]).glob("*.yaml")
        ]
        expected = [
            self.stored_sampler_kwargs | dict(n_active=n_active, pytorch_threads=n)
            for n_active in self.sampler_matrix["n_active"]
            for n in self.sampler_matrix["pytorch_threads"]
        ]
        assert sorted(written, key=str) == sorted(expected, key=str)

    def test_dashes_in_sampler_kwargs_are_underscores(self):
        self.args.sampler_kwargs = self.stored_sampler_kwargs
        changes = {"sampler_kwargs": {"n-active": self.sampler_matrix["n_active"][0]}}
        run_args = sub_run_args(self.args, self.label, changes)
        assert run_args.sampler_kwargs == self.stored_sampler_kwargs | {
            "n_active": self.sampler_matrix["n_active"][0]
        }

    def test_sub_run_args_are_changed_copies(self):
        changes = {self.swept_argument: self.swept_values[0]}
        run_args = sub_run_args(self.args, f"{self.label}_0", changes)
        assert run_args.label == f"{self.label}_0"
        assert run_args.nlive == self.swept_values[0]
        assert self.args.label == self.label
        assert self.args.nlive != self.swept_values[0]

    def test_sub_run_sampler_kwargs_are_merged(self):
        self.args.sampler_kwargs = self.stored_sampler_kwargs
        changes = {"sampler_kwargs": self.multi_sampler_kwargs}
        run_args = sub_run_args(self.args, f"{self.label}_0", changes)
        assert run_args.sampler_kwargs == (
            self.stored_sampler_kwargs | self.multi_sampler_kwargs
        )
        assert self.args.sampler_kwargs == self.stored_sampler_kwargs

    def test_sampler_kwargs_of_multi_and_matrix_are_merged(self):
        multi = {"larger": {"sampler-kwargs": self.multi_sampler_kwargs}}
        matrix = {"sampler-kwargs": self.matrix_sampler_kwargs}
        runs = sub_run_changes(self.label, multi, matrix)
        assert [changes for _, changes in runs] == [
            {"sampler_kwargs": self.multi_sampler_kwargs | matrix_kwargs}
            for matrix_kwargs in self.matrix_sampler_kwargs
        ]

    def test_independent_runs_are_dealt_out_to_the_ranks(self):
        sub_runs = [
            sub_run_args(self.args, label, changes)
            for label, changes in sub_run_changes(self.label, matrix=self.matrix)
        ]
        own_runs, rank, use_mpi = distribute_sub_runs(
            sub_runs, self.rank, self.n_ranks, independent=True
        )
        assert own_runs == sub_runs[self.rank :: self.n_ranks]
        assert (rank, use_mpi) == (0, False)
        assert all(run_args.cpus == 1 for run_args in own_runs)

    def test_shared_runs_keep_rank_and_mpi(self):
        sub_runs = [self.args]
        distributed = distribute_sub_runs(
            sub_runs, self.rank, self.n_ranks, independent=False
        )
        assert distributed == (sub_runs, self.rank, True)

    def test_writing_sub_runs_replaces_running_them(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        template = tmp_path / "template.sh"
        template.write_text(self.template)
        base = self.copy_example_config(tmp_path, **{"bash-template": str(template)})
        args = parse_analysis_args([str(base)])

        # analysis_setup is never called when the sub-runs are only written
        assert multi_analysis_loop(args, analysis_setup=None) is None

        label = f"{self.base_config['label']}_{self.named_run}"
        expected = {
            key: value for key, value in self.base_config.items() if key != "multi"
        }
        expected |= {"label": label, "generation-seed": 43}
        config = self.written_config(label).resolve()
        assert yaml.safe_load(config.read_text()) == expected
        assert list(yaml.safe_load(config.read_text())) == list(expected)
        script = config.with_suffix(".sh").read_text()
        assert script == (
            f"#!/bin/bash\n#SBATCH --job-name={label}\n"
            f"mpirun lightcurve-analysis {config} "
            f"# results in {self.base_config['outdir']}\n"
        )
        for name in self.named_runs:
            label = f"{self.base_config['label']}_{name}"
            assert self.written_config(label).with_suffix(".sh").is_file()

    def test_written_configs_parse_to_the_sub_run_args(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        template = tmp_path / "template.sh"
        template.write_text(self.template)
        base = self.copy_example_config(tmp_path)
        args = parse_analysis_args([str(base), "--bash-template", str(template)])
        multi_analysis_loop(args, analysis_setup=None)

        compared = ("label", "outdir", "generation_seed", "em_error_budget", "nlive")
        for label, changes in sub_run_changes(args.label, self.named_runs):
            written = parse_analysis_args([str(self.written_config(label))])
            expected = sub_run_args(args, label, changes)
            for key in compared:
                assert getattr(written, key) == getattr(expected, key)
            assert written.injection is True
            assert written.multi is None
            assert written.bash_template is None

    def test_written_sampler_kwargs_are_merged(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        template = tmp_path / "template.sh"
        template.write_text(self.template)
        multi = {"larger": {"sampler-kwargs": self.multi_sampler_kwargs}}
        settings = {
            "bash-template": str(template),
            "multi": multi,
            # a string, as the sampler settings are given on the command line
            "sampler-kwargs": yaml.safe_dump(self.stored_sampler_kwargs),
        }
        base = self.copy_example_config(tmp_path, **settings)
        multi_analysis_loop(parse_analysis_args([str(base)]), analysis_setup=None)

        label = f"{self.base_config['label']}_larger"
        written = yaml.safe_load(self.written_config(label).read_text())
        assert written["sampler-kwargs"] == (
            self.stored_sampler_kwargs | self.multi_sampler_kwargs
        )

    def test_per_injection_writes_each_injection_to_its_own_outdir(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        args = parse_analysis_args([str(self.per_injection_config(tmp_path))])
        multi_analysis_loop(args, analysis_setup=None)

        for injection_num in range(self.n_injections):
            label = f"{self.base_config['label']}_{injection_num}"
            config = self.written_config(label, injection_num)
            outdir = config.parent
            written = yaml.safe_load(config.read_text())
            assert written["injection-num"] == injection_num
            assert written["outdir"] == str(outdir)
            assert "per-injection" not in written
            assert f"# results in {outdir}\n" in config.with_suffix(".sh").read_text()
        n_written = len(list(Path(self.base_config["outdir"]).rglob("*.yaml")))
        assert n_written == self.n_injections

    def test_written_per_injection_configs_parse_to_a_single_run(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        args = parse_analysis_args([str(self.per_injection_config(tmp_path))])
        multi_analysis_loop(args, analysis_setup=None)

        injection_num = self.n_injections - 1
        label = f"{self.base_config['label']}_{injection_num}"
        written = parse_analysis_args([str(self.written_config(label, injection_num))])
        assert written.injection_num == injection_num
        assert written.outdir == str(
            Path(self.base_config["outdir"], str(injection_num))
        )
        assert written.per_injection is False
        assert written.bash_template is None

    def test_per_injection_is_crossed_with_multi(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        named_runs = self.named_runs
        config = self.per_injection_config(tmp_path, multi=named_runs)
        multi_analysis_loop(parse_analysis_args([str(config)]), analysis_setup=None)

        injection_num = self.n_injections - 1
        label = f"{self.base_config['label']}_{self.named_run}_{injection_num}"
        written = yaml.safe_load(self.written_config(label, injection_num).read_text())
        assert (
            written["generation-seed"] == named_runs[self.named_run]["generation-seed"]
        )
        assert written["injection-num"] == injection_num
        n_written = len(list(Path(self.base_config["outdir"]).rglob("*.yaml")))
        assert n_written == self.n_injections * len(named_runs)

    def test_writing_sub_runs_requires_a_config_file(self, tmp_path):
        self.args.multi = self.named_runs
        self.args.bash_template = str(tmp_path / "template.sh")
        with pytest.raises(ValueError):
            multi_analysis_loop(self.args, analysis_setup=None)


if __name__ == "__main__":
    # executed by every rank of NMMASamplerTestContainer.run_under_mpi, or by the
    # master of NMMASamplerTestContainer.run_with_processes (test_parallel_sampler),
    # once per label of the config, one after the other as sub-runs are
    config = json.loads(sys.argv[1])
    for label in config["labels"]:
        pbilby_sampling(
            BoundedGaussianLikelihood(**config["likelihood_kwargs"]),
            PriorDict.from_json(config["prior_file"]),
            Namespace(**config["args"] | dict(label=label)),
            None,
        )
