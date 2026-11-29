import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from bilby.core.prior import PriorDict, WeightedCategorical
from bilby.core.result import Result
from helpers import (
    DATA_DIR,
    EOS_MACRO_DIR,
    EOS_MICRO_DIR,
    N_EOS_MACRO,
    eos_macro_generator,
)

from nmma.core.parsing import nmma_base_parsing
from nmma.eos.eos_processing import EoSConverter
from nmma.post_processing import maximum_mass_constraint as mmc
from nmma.post_processing.parser import maximum_mass_parser

PRIOR_FILE = DATA_DIR / "maximum_mass_resampling.prior"
JOINT_POSTERIOR_FILE = DATA_DIR / "GW+KN+GRB_posterior.dat"


def read_columns(eos_file: Path, usecols: list[int]) -> np.ndarray:
    "The given columns of an EOS table, one row per column"
    return np.loadtxt(eos_file, usecols=usecols).T


def parse_maximum_mass_args(outdir: Path, label: str):
    "Arguments of a postmerger inference on the test data"
    return nmma_base_parsing(
        maximum_mass_parser,
        [
            "--outdir", str(outdir),
            "--label", label,
            "--prior", str(PRIOR_FILE),
            "--joint-posterior", str(JOINT_POSTERIOR_FILE),
            "--eos-path-macro", str(EOS_MACRO_DIR),
            "--eos-path-micro", str(EOS_MICRO_DIR),
        ],
    )  # fmt: skip


class TestTabulatedMicroEoS:
    eos_index = 3
    macro_columns = [0, 1, 3]  # radius, mass, central pressure
    micro_columns = [0, 1, 2]  # density, energy density, pressure

    @classmethod
    def setup_class(cls) -> None:
        cls.micro_eos = mmc.TabulatedMicroEoS(EOS_MICRO_DIR, EOS_MACRO_DIR)
        cls.eos_file = f"{cls.eos_index + 1}.dat"

    def test_init_reads_all_tables(self) -> None:
        assert self.micro_eos.Neos == N_EOS_MACRO
        assert len(self.micro_eos.tables) == N_EOS_MACRO
        assert len(self.micro_eos.macro_tables) == N_EOS_MACRO

    def test_tables_hold_the_selected_columns(self) -> None:
        expected_macro = read_columns(EOS_MACRO_DIR / self.eos_file, self.macro_columns)
        expected_micro = read_columns(EOS_MICRO_DIR / self.eos_file, self.micro_columns)
        np.testing.assert_array_equal(
            self.micro_eos.macro_tables[self.eos_index], expected_macro
        )
        np.testing.assert_array_equal(
            self.micro_eos.tables[self.eos_index], expected_micro
        )

    def test_call_selects_the_micro_table(self) -> None:
        (table,) = self.micro_eos({"EOS": self.eos_index})
        np.testing.assert_array_equal(table, self.micro_eos.tables[self.eos_index])

    def test_tov_baryonic_mass_is_cached(self) -> None:
        tov_mass = self.micro_eos.macro_tables[self.eos_index][1].max()
        expected = self.micro_eos.baryonic_mass(tov_mass, self.eos_index)

        assert self.micro_eos.tov_baryonic_mass(self.eos_index) == expected
        assert self.micro_eos._tov_baryonic_masses[self.eos_index] == expected


class TestPostmergerLikelihood:
    sample_index = 0
    # a disk of a solar mass leaves too little baryonic mass for a collapse
    log10_mdisk_too_heavy = 0.0
    n_posterior_eos_draws = 50

    @classmethod
    def setup_class(cls) -> None:
        cls.posterior = pd.read_csv(JOINT_POSTERIOR_FILE, header=0, delimiter=" ")
        eos_converter = EoSConverter(generator=eos_macro_generator())
        micro_eos = mmc.TabulatedMicroEoS(EOS_MICRO_DIR, EOS_MACRO_DIR)
        cls.likelihood = mmc.PostmergerLikelihood(
            cls.posterior, eos_converter, micro_eos
        )

    def setup_method(self) -> None:
        kde_params = self.likelihood.kde_params
        sample = self.posterior.iloc[self.sample_index][kde_params]
        self.parameters = sample.to_dict()
        self.kde_point = [self.parameters[key] for key in kde_params]

    def test_collapsing_remnant_gives_the_kde_density(self) -> None:
        expected = self.likelihood.KDE.logpdf(self.kde_point).item()
        assert self.likelihood.log_likelihood(self.parameters) == expected

    def test_light_remnant_is_rejected(self) -> None:
        self.parameters["log10_mdisk"] = self.log10_mdisk_too_heavy
        log_l = self.likelihood.log_likelihood(self.parameters)
        assert log_l == np.nan_to_num(-np.inf)

    def test_pickled_likelihood_agrees(self) -> None:
        unpickled = pickle.loads(pickle.dumps(self.likelihood))
        assert unpickled.log_likelihood(self.parameters) == (
            self.likelihood.log_likelihood(self.parameters)
        )

    def test_final_diagnostics_plots_the_tov_mass(self) -> None:
        label = "diagnostics"
        eos_draws = np.arange(self.n_posterior_eos_draws) % N_EOS_MACRO
        result = Result(posterior=pd.DataFrame({"EOS": eos_draws}))
        args = parse_maximum_mass_args(self.outdir, label)
        assert self.likelihood.final_diagnostics({}, args) is None
        self.likelihood.final_diagnostics({}, args, result)
        assert (self.outdir / f"{label}_TOV_mass.png").is_file()


class TestMaximumMassResampling:
    """The inference reaches bilby_sampling with priors over the tabulated EOSs
    and a likelihood of the joint posterior; sampling itself is tested with the
    samplers, and the diagnostics with the likelihood."""

    kepler_parameters = ["ratio_R", "delta"]
    label = "maximum_mass_test"
    sample_index = 0

    def test_postmerger_priors_add_a_categorical_eos(self) -> None:
        priors = mmc.setup_postmerger_priors(PriorDict(str(PRIOR_FILE)), N_EOS_MACRO)
        assert isinstance(priors["EOS"], WeightedCategorical)
        assert priors["EOS"].ncategories == N_EOS_MACRO
        assert set(priors) == set(mmc.PostmergerLikelihood.kde_params)

    def test_kepler_priors_are_required_with_use_M_max(self) -> None:
        prior = PriorDict(str(PRIOR_FILE))
        with pytest.raises(ValueError, match="|".join(self.kepler_parameters)):
            mmc.setup_postmerger_priors(prior, N_EOS_MACRO, use_M_max=True)

    def test_main_reaches_sampling(self, monkeypatch) -> None:
        reached = {}

        def record(likelihood, priors, args):
            reached.update(likelihood=likelihood, priors=priors, args=args)

        monkeypatch.setattr(mmc, "bilby_sampling", record)
        args = parse_maximum_mass_args(self.outdir, self.label)
        mmc.main(args)

        assert reached["args"] is args
        assert reached["priors"]["EOS"].ncategories == N_EOS_MACRO
        posterior = pd.read_csv(JOINT_POSTERIOR_FILE, header=0, delimiter=" ")
        sample = posterior.iloc[self.sample_index][list(reached["priors"])]
        assert np.isfinite(reached["likelihood"].log_likelihood(sample.to_dict()))
