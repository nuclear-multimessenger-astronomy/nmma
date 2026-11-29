import pickle
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest
from bilby.core.prior import PriorDict, Uniform
from bilby.core.result import Result
from helpers import EOS_MACRO_DIR, N_EOS_MACRO, eos_macro_generator

from nmma.core.parsing import nmma_base_parsing
from nmma.eos.eos_processing import EoSConverter
from nmma.post_processing import resampling as rs
from nmma.post_processing.parser import resampling_parser


class ResamplingSetup:
    "Synthetic GW and EM posteriors and the priors of a BNS resampling"

    seed = 42
    n_samples = 2000
    distance = 40.0
    chirp_mass = 1.1975
    mass_ratio_range = (0.7, 1.0)
    log10_mej_dyn = -2.3
    log10_mej_wind = -1.5
    em_width = 0.2
    gw_prior_ranges = dict(chirp_mass=(1.18, 1.21), mass_ratio=(0.5, 1.0))
    em_prior_ranges = dict(alpha=(1e-4, 1e-2), zeta=(1e-3, 0.5))

    @classmethod
    def setup_class(cls) -> None:
        n = cls.n_samples
        rng = np.random.default_rng(cls.seed)
        cls.gw_samples = pd.DataFrame(
            dict(
                EOS=rng.integers(0, N_EOS_MACRO, n),
                luminosity_distance=rng.normal(cls.distance, 0.05 * cls.distance, n),
                chirp_mass=rng.normal(cls.chirp_mass, 1e-3 * cls.chirp_mass, n),
                mass_ratio=rng.uniform(*cls.mass_ratio_range, n),
            )
        )
        cls.em_samples = pd.DataFrame(
            dict(
                log10_mej_dyn=rng.normal(cls.log10_mej_dyn, cls.em_width, n),
                log10_mej_wind=rng.normal(cls.log10_mej_wind, cls.em_width, n),
            )
        )
        cls.gw_prior = PriorDict(
            {k: Uniform(*lims, name=k) for k, lims in cls.gw_prior_ranges.items()}
        )
        cls.em_prior = PriorDict(
            {k: Uniform(*lims, name=k) for k, lims in cls.em_prior_ranges.items()}
        )


class TestEjectaResamplingLikelihood(ResamplingSetup):
    eos_index = 4
    allowed_parameters = dict(chirp_mass=1.187, mass_ratio=0.9, alpha=1e-3, zeta=0.1)
    # the primary of such an unequal binary lies above every TOV mass
    unequal_mass_ratio = 0.3
    n_posterior_samples = 50

    @classmethod
    def setup_class(cls) -> None:
        super().setup_class()
        eos_converter = EoSConverter(generator=eos_macro_generator())
        cls.likelihood = rs.EjectaResamplingLikelihood(
            cls.gw_samples, cls.em_samples, eos_converter, withNSBH=False
        )

    def setup_method(self) -> None:
        self.parameters = dict(self.allowed_parameters, EOS=self.eos_index)

    def test_allowed_binary_has_finite_log_likelihood(self) -> None:
        assert np.isfinite(self.likelihood.log_likelihood(self.parameters))

    def test_primary_above_tov_mass_is_rejected(self) -> None:
        self.parameters["mass_ratio"] = self.unequal_mass_ratio
        log_l = self.likelihood.log_likelihood(self.parameters)
        assert log_l == np.nan_to_num(-np.inf)

    def test_pickled_likelihood_agrees(self) -> None:
        unpickled = pickle.loads(pickle.dumps(self.likelihood))
        assert unpickled.log_likelihood(self.parameters) == (
            self.likelihood.log_likelihood(self.parameters)
        )

    def test_final_diagnostics_writes_corner_plot(self) -> None:
        posterior = pd.DataFrame(self.gw_prior.sample(self.n_posterior_samples))
        posterior = posterior.join(
            pd.DataFrame(self.em_prior.sample(self.n_posterior_samples))
        )
        posterior["EOS"] = self.gw_samples.EOS[: self.n_posterior_samples]
        args = Namespace(outdir=self.outdir, label="resampling_test")

        self.likelihood.final_diagnostics({}, args, Result(posterior=posterior))
        assert (self.outdir / "resampling_test_resampling_corner.png").is_file()


class TestUtilities(ResamplingSetup):
    out_of_range_index = 10.0

    def test_eos_sample_counts(self) -> None:
        counts = rs.eos_sample_counts(self.gw_samples.EOS, N_EOS_MACRO)
        expected = [np.sum(self.gw_samples.EOS == i) for i in range(N_EOS_MACRO)]
        np.testing.assert_array_equal(counts, expected)

    def test_eos_sample_counts_reject_unknown_eos(self) -> None:
        eos_indices = self.gw_samples.EOS.astype(float)
        eos_indices.iloc[0] = self.out_of_range_index
        with pytest.raises(ValueError, match="outside"):
            rs.eos_sample_counts(eos_indices, N_EOS_MACRO)

    def test_eos_prior_is_weighted_by_the_counts(self) -> None:
        counts = rs.eos_sample_counts(self.gw_samples.EOS, N_EOS_MACRO)
        priors = rs.setup_resampling_priors(
            self.gw_prior, self.em_prior, counts, withNSBH=False
        )
        np.testing.assert_allclose(
            priors["EOS"].prob(np.arange(N_EOS_MACRO)), counts / counts.sum()
        )
        assert set(priors) == {"chirp_mass", "mass_ratio", "alpha", "zeta", "EOS"}


class TestMainResampling(ResamplingSetup):
    """The resampling reaches bilby_sampling with priors over the tabulated EOSs
    and a likelihood of the given posteriors; sampling itself is tested with the
    samplers, and the diagnostics with the likelihood."""

    label = "resampling_test"
    max_samples = 100
    sampled_parameters = {"chirp_mass", "mass_ratio", "EOS", "alpha", "zeta"}
    allowed_parameters = TestEjectaResamplingLikelihood.allowed_parameters
    eos_index = TestEjectaResamplingLikelihood.eos_index

    @classmethod
    def setup_class(cls) -> None:
        super().setup_class()
        files = {}
        for name, data in [("GW", cls.gw_samples), ("EM", cls.em_samples)]:
            files[name] = cls.outdir / f"{name}_samples.dat"
            data.to_csv(files[name], sep=" ", index=False)
        for name, prior in [("GW", cls.gw_prior), ("EM", cls.em_prior)]:
            files[f"{name}prior"] = cls.outdir / f"{name}.prior"
            prior.to_file(cls.outdir, name)

        cls.args = nmma_base_parsing(
            resampling_parser,
            [
                "--outdir", str(cls.outdir / "out"),
                "--label", cls.label,
                "--GWsamples", str(files["GW"]),
                "--EMsamples", str(files["EM"]),
                "--GWprior", str(files["GWprior"]),
                "--EMprior", str(files["EMprior"]),
                "--eos-data", str(EOS_MACRO_DIR),
                "--max-samples", str(cls.max_samples),
            ],
        )  # fmt: skip

    def test_main_reaches_sampling(self, monkeypatch) -> None:
        reached = {}

        def record(likelihood, priors, args):
            reached.update(likelihood=likelihood, priors=priors, args=args)

        monkeypatch.setattr(rs, "bilby_sampling", record)
        rs.main_resampling(self.args)

        assert reached["args"] is self.args
        assert set(reached["priors"]) == self.sampled_parameters
        assert reached["priors"]["EOS"].ncategories == N_EOS_MACRO
        sub_model = reached["likelihood"].sub_model
        assert sub_model.mcKDE.n == self.max_samples  # the down-sampled GW samples
        parameters = dict(self.allowed_parameters, EOS=self.eos_index)
        assert np.isfinite(reached["likelihood"].log_likelihood(parameters))
