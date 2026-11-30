"""Tests for the console scripts declared in ``[project.scripts]``.

Scripts are called in-process with a patched ``sys.argv``, exactly as the
console wrapper calls them. Each script is followed only until it hands its
parsed arguments to the function doing the work, which is tested in the module
of that function.
"""

import importlib
import inspect
import tomllib
from importlib.metadata import entry_points

import pytest
from helpers import (
    DATA_DIR,
    EOS_MACRO_DIR,
    KILONOVA_MODEL,
    KILONOVA_PRIOR,
    KILONOVA_TRANSIENT_CLASS,
    N_EOS_MACRO,
    PRIOR_DIR,
    REPO_DIR,
)

PROJECT_SCRIPTS = tomllib.loads((REPO_DIR / "pyproject.toml").read_text())["project"][
    "scripts"
]


class ReachedTarget(BaseException):
    """Raised by the patched target. A BaseException, so that broad
    ``except Exception`` blocks in the scripts cannot swallow it."""


def resolve_attribute(dotted: str):
    """Owner and attribute name of ``pkg.module[.Class].attr``."""
    path, attr = dotted.rsplit(".", 1)
    try:
        return importlib.import_module(path), attr
    except ImportError:
        module, cls = path.rsplit(".", 1)
        return getattr(importlib.import_module(module), cls), attr


def load_script(target: str):
    """The function a ``module:function`` script target points to."""
    module, func = target.split(":")
    return getattr(importlib.import_module(module), func)


def run_script(monkeypatch, script: str, argv: list):
    """Call ``script`` like its console wrapper does."""
    monkeypatch.setattr("sys.argv", [script, *map(str, argv)])
    return load_script(PROJECT_SCRIPTS[script])()


def call_reaching(monkeypatch, script: str, argv: list, target: str) -> dict:
    """The arguments, by parameter name, with which ``script`` calls ``target``;
    ``target`` itself is not run."""
    owner, attr = resolve_attribute(target)
    signature = inspect.signature(getattr(owner, attr))
    received = {}

    def record(*args, **kwargs):
        received.update(signature.bind(*args, **kwargs).arguments)
        raise ReachedTarget

    monkeypatch.setattr(owner, attr, record)
    with pytest.raises(ReachedTarget):
        run_script(monkeypatch, script, argv)
    return received


def lookup(received: dict, path: str):
    """The value at ``path`` (e.g. ``args.label``) in the received arguments,
    through attributes, keys or positions."""
    value = received
    for key in path.split("."):
        if isinstance(value, dict):
            value = value[key]
        elif key.isdigit():
            value = value[int(key)]
        else:
            value = getattr(value, key)
    return value


class TestProjectScripts:
    """Checks that apply to every declared script alike."""

    @pytest.mark.parametrize("script", sorted(PROJECT_SCRIPTS))
    def test_entry_point_resolves(self, script):
        assert callable(load_script(PROJECT_SCRIPTS[script]))

    def test_installed_entry_points_match_pyproject(self):
        installed = {
            ep.name: ep.value
            for ep in entry_points(group="console_scripts")
            if ep.dist is not None and ep.dist.name == "nmma"
        }
        if not installed:
            pytest.skip("nmma is not installed as a distribution")
        assert installed == PROJECT_SCRIPTS, (
            "installed scripts are stale, run `pip install -e .`"
        )

    @pytest.mark.parametrize("script", sorted(PROJECT_SCRIPTS))
    def test_help(self, monkeypatch, capsys, script):
        with pytest.raises(SystemExit) as exc:
            run_script(monkeypatch, script, ["--help"])
        assert exc.value.code in (None, 0), capsys.readouterr().err[-2000:]


class TestScriptDispatch:
    """A minimal invocation of every script hands its parsed arguments to the
    function doing the work. ``cases`` holds, per script, its argv, that target
    and the values expected among the target's arguments"""

    label = "smoke"
    cases = {
        "nmma-generation": (
            ["{outdir}/config.ini"],
            "nmma.joint.generation.NMMADataGenerationInput",
            {"args.label": label, "args.em_model": [KILONOVA_MODEL]},
        ),
        "nmma-analysis": (
            ["--data-dump", "{outdir}/smoke_data_dump.pickle"],
            "nmma.joint.main.analysis_runner",
            {"data_dump": "{outdir}/smoke_data_dump.pickle"},
        ),
        "lightcurve-analysis": (
            [
                "--em-model", KILONOVA_MODEL,
                "--em-transient-class", KILONOVA_TRANSIENT_CLASS,
                "--prior", KILONOVA_PRIOR,
                "--injection",
                "--filters", "ztfr",
                "--outdir", "{outdir}",
                "--label", label,
            ],
            "nmma.em.analysis.multi_analysis_loop",
            {"args.label": label, "args.injection": True, "args.filters": ["ztfr"]},
        ),
        "lightcurve-analysis-lbol": (
            [
                "--em-model", "Arnett_modified",
                "--data", "{outdir}/bbdata.csv",
                "--trigger-time", 60168.79041667,
                "--outdir", "{outdir}",
                "--label", label,
            ],
            "nmma.em.analysis.multi_analysis_loop",
            {"args.label": label, "args.trigger_time": "60168.79041667"},
        ),
        "lightcurve-generation": (
            [
                "--em-model", KILONOVA_MODEL,
                "--em-transient-class", KILONOVA_TRANSIENT_CLASS,
                "-f", "{outdir}/injection.json",
                "--filters", "ztfr",
                "-o", "{outdir}",
                "--label", label,
            ],
            "nmma.em.model.create_light_curve_model_from_args",
            {"args.injection_file": "{outdir}/injection.json", "args.label": label},
        ),
        "nmma-create-injection": (
            [
                "--prior-file", KILONOVA_PRIOR,
                "-n", 2,
                "-e", "json",
                "-f", "{outdir}/injection",
                "--eos-file", EOS_MACRO_DIR / "1.dat",
                "-o", "{outdir}",
            ],
            "nmma.joint.injection_handling.NMMAInjectionCreator",
            {"args.n_injection": 2, "args.eos_file": str(EOS_MACRO_DIR / "1.dat")},
        ),
        "gwem-resampling": (
            [
                "--outdir", "{outdir}",
                "--GWsamples", "{outdir}/GWsamples.dat",
                "--GWprior", PRIOR_DIR / "GWBNS.prior",
                "--EMsamples", "{outdir}/EMsamples.dat",
                "--EMprior", "{outdir}/EM.prior",
                "--eos-data", EOS_MACRO_DIR,
            ],
            "nmma.post_processing.resampling.gwem_resampling",
            {"args.eos_data": str(EOS_MACRO_DIR)},
        ),
        "combine-EOS": (
            [
                "--outdir", "{outdir}",
                "--label", label,
                "--gwR14trend", "{outdir}/trend.dat",
                "--GWEMsamples", "{outdir}",
                "--Neos", N_EOS_MACRO,
                "--EOS-prior", "{outdir}/eos_prior.txt",
                "--EOSpath", EOS_MACRO_DIR,
                "--pdet", "{outdir}/pdet.txt",
                "-d", "{outdir}/detectable.txt",
            ],
            "nmma.post_processing.ns_characteristics.estimate_R14_trend",
            {"args.Neos": N_EOS_MACRO, "args.EOSpath": str(EOS_MACRO_DIR)},
        ),
        "gwem-Hubble-estimate": (
            [
                "--outdir", "{outdir}",
                "--output-label", label,
                "--GWsamples", "{outdir}",
                "--EMsamples", "{outdir}",
                "--injection", "{outdir}/injection.json",
                "--inject-Hubble", 70,
                "-d", "{outdir}/detectable.txt",
            ],
            "nmma.post_processing.hubble_estimates.estimate_H0_trend",
            {"args.inject_Hubble": 70.0, "args.injection": "{outdir}/injection.json"},
        ),
        "svdmodel-download": (
            [
                "--model", "Bu2019lm",
                "--filters", "ztfr", "ztfg",
                "--svd-path", "{outdir}",
            ],
            "nmma.core.gitlab.get_model",
            {"model_name": "Bu2019lm", "filters": ["ztfr", "ztfg"]},
        ),
        "resample-grid": (
            [
                "--gridpath", DATA_DIR / "lowmass_collapsar_updated.h5",
                "--base-dirname", "{outdir}/resampled",
                "--downsample",
                "--factor", 5,
            ],
            "nmma.em.lightcurve_handling.Grid",
            {
                "gridpath": str(DATA_DIR / "lowmass_collapsar_updated.h5"),
                "base_dirname": "{outdir}/resampled",
            },
        ),
        "convert-skyportal-lcs": (
            ["--filepath", "{outdir}/skyportal.csv"],
            "nmma.em.io.Table.read",
            {"args.0": "{outdir}/skyportal.csv"},
        ),
    }  # fmt: skip
    generation_config = {
        "label": label,
        "prior-file": KILONOVA_PRIOR,
        "em-model": KILONOVA_MODEL,
        "em-transient-class": KILONOVA_TRANSIENT_CLASS,
        "injection": True,
        "filters": "ztfr",
    }

    @classmethod
    def setup_class(cls):
        "nmma-generation reads its config file while parsing"
        settings = cls.generation_config | {"outdir": cls.outdir}
        (cls.outdir / "config.ini").write_text(
            "".join(f"{key} = {val}\n" for key, val in settings.items())
        )

    def fill_in(self, value):
        return value.format(outdir=self.outdir) if isinstance(value, str) else value

    def test_scripts_are_covered(self):
        assert set(self.cases) == set(PROJECT_SCRIPTS)

    @pytest.mark.parametrize("script", cases)
    def test_script_reaches_its_target(self, monkeypatch, script):
        argv, target, expected = self.cases[script]
        received = call_reaching(
            monkeypatch, script, [self.fill_in(arg) for arg in argv], target
        )
        for path, value in expected.items():
            assert lookup(received, path) == self.fill_in(value), path
