import numpy as np
from helpers import (
    EOS_MACRO_DIR,
    KILONOVA_MODEL,
    KILONOVA_PRIOR,
    KILONOVA_TRANSIENT_CLASS,
)

from nmma.core.parsing import parsing_and_logging
from nmma.em import analysis, em_parsing
from nmma.eos.eos_likelihood import tabulated_eos_setup
from nmma.eos.eos_parsing import tabulated_eos_parsing
from nmma.joint.joint_likelihood import MultiMessengerLikelihood


class TestMultiMessengerLikelihood:
    """An injected kilonova combined with TOV mass constraints on the tabulated
    test EOSs, as in a joint EM + EOS analysis."""

    filters = "ztfr"
    injected_eos = 7
    settings = dict(
        em_transient_class=KILONOVA_TRANSIENT_CLASS,
        em_model=KILONOVA_MODEL,
        prior_file=str(KILONOVA_PRIOR),
        injection=True,
        em_error_budget=0.1,
        eos_data=EOS_MACRO_DIR,
        upper_mtov={"upper_dummy": {"mass": 2.23, "error": 0.02}},
        lower_mtov={"lower_dummy": {"mass": 2.17, "error": 0.02}},
        label="joint",
    )

    @classmethod
    def setup_class(cls):
        args = parsing_and_logging(
            (em_parsing.multi_wavelength_analysis_parser, tabulated_eos_parsing), []
        )
        for key, value in (cls.settings | dict(filters=cls.filters)).items():
            setattr(args, key, value)
        args.outdir = str(cls.outdir)
        priors, cls.em_likelihood, injection = analysis.analysis_setup(args)
        eos_priors, cls.eos_likelihood, _ = tabulated_eos_setup(args)
        priors.update(eos_priors)
        cls.priors = priors
        cls.injection = injection | {"EOS": cls.injected_eos}
        cls.likelihood = MultiMessengerLikelihood(
            [cls.em_likelihood, cls.eos_likelihood], priors
        )

    def test_conversions_of_both_messengers_are_chained(self):
        # bilby's JointLikelihood holds copies of the messenger likelihoods
        em_likelihood, eos_likelihood = self.likelihood.likelihoods
        instructions = self.likelihood.conversion_instructions
        assert instructions["em"].__self__ is em_likelihood
        assert instructions["eos"].__self__ is eos_likelihood

    def test_log_likelihood_sums_the_messengers(self):
        parameters = self.likelihood.parameter_conversion(dict(self.injection))
        joint = self.likelihood.sub_log_likelihood(parameters)
        separate = [
            lhood.sub_log_likelihood(parameters)
            for lhood in self.likelihood.likelihoods
        ]
        assert np.isfinite(joint)
        assert joint == sum(separate)
        assert np.isfinite(self.likelihood.log_likelihood(dict(self.injection)))
