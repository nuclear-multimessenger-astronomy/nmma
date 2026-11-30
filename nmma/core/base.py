import inspect
from ast import literal_eval

import h5py
import numpy as np
import pandas as pd
from bilby.core.likelihood import Likelihood
from bilby.core.prior import (
    ConditionalPriorDict,
    Constraint,
    Interped,
    MultivariateGaussian,
    MultivariateGaussianDist,
    Prior,
    PriorDict,
)

from .constants import set_cosmology
from .conversion import CosmologyConverter
from .utils import input_obj_to_str, read_bestfit_from_posterior


def initialisation_args_from_signature_and_namespace(
    _callable, namespace, prefixes=None
):
    """Build kwargs for ``_callable`` from ``namespace``, matching each of
    its signature parameters (with or without a default) against a
    same-named (optionally prefixed) attribute on ``namespace``.

    Parameters
    ----------
    _callable: callable
        Whose signature parameters to fill in.
    namespace: argparse.Namespace
        Source of values, e.g. parsed CLI args.
    prefixes: list of str, optional
        Attribute-name prefixes to also try (e.g. ``em_`` to match
        ``namespace.em_tmin`` for a ``tmin`` parameter), tried in order,
        first match wins. The bare (unprefixed) name is always tried too.

    Returns
    -------
    dict
        kwargs for ``_callable``: signature defaults, overridden by
        matching namespace attributes that aren't None.
    """
    if prefixes is None:
        prefixes = [""]
    if "" not in prefixes:
        prefixes.append("")
    elif isinstance(prefixes, str):
        prefixes = prefixes.split(",")
    signature = inspect.signature(_callable)
    # step 1: get all default kwargs from the signature
    default_kwargs = {
        key: val.default
        for key, val in signature.parameters.items()
        if val.default is not inspect.Parameter.empty
    }

    # step 2: get all available kwargs from the namespace
    for key in signature.parameters.keys():
        # this checks if further parameters from args-Namespace are only used as shorthands in the class definition (e.g. tmin, tmax)
        for prefix in prefixes:
            if hasattr(namespace, prefix + key):
                kwarg = getattr(namespace, prefix + key)
                if kwarg is not None:
                    default_kwargs[key] = kwarg
                break
    return default_kwargs


class NMMALikelihoodMixin:
    """Shared likelihood contract: constraint handling and the
    likelihood/log-likelihood interface. Mixed into ``NMMALikelihood``
    and, separately, the EOS ``JointEoSConstraint`` hierarchy.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @property
    def priors(self):
        """The sampling priors. Setting this also extracts
        ``constraints`` from it and runs
        ``check_parameter_equivalencies`` on the remaining
        (non-constraint) keys."""
        return self._priors

    @priors.setter
    def priors(self, value):
        self.constraints = value
        sampling_keys = [k for k in value.keys() if k not in self.constraints]
        self.check_parameter_equivalencies(sampling_keys)
        self._priors = value

    @property
    def constraints(self):
        """Dict of ``bilby.core.prior.Constraint`` used by
        ``evaluate_constraints``."""
        return self._constraints

    @constraints.setter
    def constraints(self, value):
        """Normalise ``value`` -- a PriorDict (filtered to its
        Constraint entries), a single Constraint, or a dict of
        Constraints -- into ``self._constraints``."""
        if isinstance(value, PriorDict):
            constr = {k: v for k, v in value.items() if isinstance(v, Constraint)}
        elif isinstance(value, Constraint):
            constr = {value.name: value}
        elif isinstance(value, dict):
            constr = value
            assert all(isinstance(v, Constraint) for v in value.values()), (
                "All entries in constraints dict must be of type Constraint"
            )
        else:
            raise TypeError(f"{value} is not a valid type for constraints")
        self._constraints = constr

    def evaluate_constraints(self, out_sample):
        """Product of each constraint's ``.prob(value)`` for
        ``out_sample`` -- 0 if any constraint is violated, else the
        joint probability."""
        return np.prod([con.prob(out_sample[k]) for k, con in self.constraints.items()])

    def identity_conversion(self, parameters):
        """No-op parameter conversion; returns ``parameters`` unchanged."""
        return parameters

    def __call__(self, parameters):
        """``exp(self.log_likelihood(parameters))`` -- the plain (not
        log) likelihood."""
        return np.exp(self.log_likelihood(parameters))

    def log_likelihood(self, parameters):
        """Convert ``parameters``, then ``sub_log_likelihood`` if
        constraints and sanity checks pass, else -inf."""
        parameters = self.parameter_conversion(parameters)
        if self.evaluate_constraints(parameters) and self.sanity_checks():
            return self.sub_log_likelihood(parameters)
        else:
            return np.nan_to_num(-np.inf)

    def sanity_checks(self):
        """Always True; subclasses override for messenger-specific
        checks."""
        return True

    def final_diagnostics(self, bestfit_params, args, result=None):
        """Delegate to ``self.sub_model.final_diagnostics``, if it has
        one (e.g. an M-R plot for EOS, a light-curve plot for EM);
        returns None if the sub-model doesn't define it.

        Parameters
        ----------
        bestfit_params: dict
            Best-fit parameters to plot.
        args: argparse.Namespace
            Forwarded to the sub-model's ``final_diagnostics``.
        result: bilby.core.result.Result, optional
            Forwarded to the sub-model's ``final_diagnostics``.

        Returns
        -------
        fig: matplotlib.figure.Figure or None
        """
        try:
            return self.sub_model.final_diagnostics(bestfit_params, args, result)
        except AttributeError:
            pass

    def post_process_bestfit(self, args, result=None):
        """Read the best-fit sample from the saved result on disk
        (via ``read_bestfit_from_posterior(args)``, not from
        ``result``), convert it, and hand it to ``final_diagnostics``."""
        bestfit_params = read_bestfit_from_posterior(args)
        bestfit_params = self.parameter_conversion(bestfit_params)
        return self.final_diagnostics(bestfit_params, args, result)

    def check_parameter_equivalencies(self, parameter_names):
        """Check for equivalent parameters and terminate if found"""
        # NOTE: to be extended
        single_equivalency_groups = [
            ["inclination_EM", "KNtheta", "theta_jn", "cos_theta_jn", "thetaObs"],
        ]
        for group in single_equivalency_groups:
            intersection = set(parameter_names).intersection(set(group))
            if len(intersection) > 1:
                raise ValueError(
                    f"Multiple equivalent parameters found: {intersection}. Please only provide one of these."
                )

        double_equivalency_groups = [
            [
                "redshift",
                "luminosity_distance",
                "Hubble_constant",
            ],  # FIXME: this would be ok if Omega_matter is investigated
            [
                "mass_1",
                "mass_1_source",
                "chirp_mass",
                "mass_ratio",
                "eta",
                "mass_2",
                "mass_2_source",
            ],
        ]
        for group in double_equivalency_groups:
            intersection = set(parameter_names).intersection(set(group))
            if len(intersection) > 2:
                raise ValueError(
                    f"Mutually dependent parameters found: {intersection}. Please only provide up to two of these."
                )


class NMMALikelihood(NMMALikelihoodMixin, Likelihood):
    """The base likelihood object for modular multi-messenger analysis

    Parameters
    ----------
    sub_model: bilby.core.likelihood.Likelihood
        The submodel to be used in each messenger. Must have a log_likelihood method.
    priors: dict
        The analysis priors, required for marginalization in some submodels
    **kwargs
        Currently unused -- accepted for subclass constructor
        compatibility, but not forwarded anywhere.

    """

    sub_model_choice_parameter = "sub_model"

    def __init__(self, sub_model, priors, **kwargs):
        super().__init__()

        self.conv_functions = []
        self.priors = priors

        if isinstance(sub_model, list):
            # NOTE: preliminary, to provide access for plotting and diagnostics
            # this requires special care when setting up messengers
            self.sub_model = sub_model[0]
            self.sub_models = sub_model
            self.sub_logl_method = self.multi_submodel_log_likelihood
        else:
            self.sub_model = sub_model
            self.sub_logl_method = self.sub_model.log_likelihood
        self.setup_submodel_conversion()
        self.set_noise_log_likelihood()

    def __repr__(self):
        """``"{class_name} with {sub_model!r}"``."""
        return self.__class__.__name__ + " with " + self.sub_model.__repr__()

    def setup_parameter_conversion(self):
        """Register base conversion methods to be evaluated first.
        Called from ``check_priors_and_likelihood_for_nmma``,
        after all messenger likelihoods are set up.
        """
        # FUTURE: add more standard conversions here
        if "Hubble_constant" in self.priors:
            cosmo_converter = CosmologyConverter.from_priors(self.priors)
            self.conv_functions.append(cosmo_converter)

    def setup_submodel_conversion(self):
        """No-op by default; subclasses override to register their
        sub_model's own parameter conversion into ``conv_functions``."""
        pass

    def parameter_conversion(self, parameters):
        """Apply ``conv_functions`` in reverse order -- conversions
        added last (e.g. by ``setup_submodel_conversion``, called in
        ``__init__``) run first, ahead of ones added later (e.g. by
        ``setup_parameter_conversion``)."""
        # reverse because "main conversion" are added last
        for conv in reversed(self.conv_functions):
            parameters = conv(parameters)
        return parameters

    def posterior_conversion(self, parameters):
        """Alias for ``parameter_conversion``."""
        return self.parameter_conversion(parameters)

    def sub_log_likelihood(self, parameters):
        """``self.sub_model.log_likelihood(parameters)``, clamped to
        -inf if non-finite."""
        logL_model = self.sub_logl_method(parameters)
        if not np.isfinite(logL_model):
            return np.nan_to_num(-np.inf)
        return logL_model

    def multi_submodel_log_likelihood(self, parameters):
        """Dispatch to one of the available sub-models."""
        use_model = int(parameters[self.sub_model_choice_parameter])
        return self.sub_models[use_model].log_likelihood(parameters)

    def noise_log_likelihood(self):
        """Cached noise log-likelihood from ``self.sub_model``, or 0. if
        it doesn't define one."""
        return self._noise_logl

    def set_noise_log_likelihood(self):
        """Compute and cache the noise log-likelihood from
        ``self.sub_model``, or 0. if it doesn't define one."""
        try:
            self._noise_logl = self.sub_model.noise_log_likelihood()
        except AttributeError:
            self._noise_logl = 0.0


class NMMADummyPrior(Prior):
    """A dummy prior that can be read from a prior-file into a prior dict, but is set to be replaced later

    Parameters
    ----------
    setup_props: dict
        Arbitrary properties needed to build the real prior later, via
        ``adjust_priors_for_nmma`` (dispatched on the dict key this is
        stored under, e.g. containing "h5" or "hubble").
    """

    def __init__(self, setup_props):
        super().__init__(name="NMMADummyPrior")
        self.setup_props = setup_props

    @classmethod
    def from_repr(cls, repr_str: str):
        """Reconstruct from a saved prior file, e.g.
        ``key = nmma.core.base.NMMADummyPrior(setup_props={...})``.

        Parameters
        ----------
        repr_str: str
            The constructor-args portion of the repr.

        Returns
        -------
        NMMADummyPrior
        """
        repr_str = repr_str.replace("setup_props", "").strip().lstrip("=")
        setup_props = literal_eval(repr_str)
        return cls(setup_props)


def adjust_priors_for_nmma(priors, logger=None):
    """Replace any ``NMMADummyPrior`` placeholders in ``priors`` with the
    real prior their key implies (a multivariate Gaussian from an HDF5
    file for a key containing "h5", or a Hubble-weighted Interped prior
    for a key containing "hubble").

    Parameters
    ----------
    priors: dict | str
        The analysis priors, or a path to a prior file.
    logger: logging.Logger, optional
        The logger to use for logging messages.

    Returns
    -------
    dict
        The adjusted priors dictionary.
    """
    if isinstance(priors, str):
        priors = PriorDict(priors)
    for key, prior in priors.copy().items():
        if not isinstance(prior, NMMADummyPrior):
            continue
        elif "h5" in key:
            priors.pop(key)  # Remove the dummy prior
            if logger:
                logger.info(
                    f"Replacing dummy prior for {key} with multivariate Gaussian prior from HDF5 file"
                )
            priors = h5_to_multivar_prior(prior.setup_props, priors)
        elif "hubble" in key.lower():
            priors.pop(key)  # Remove the dummy prior
            if logger:
                logger.info(
                    f"Replacing dummy prior for {key} with Interped prior from Hubble weighting file"
                )
            priors = adjust_hubble_prior(priors, prior.setup_props, logger)
        # to be extended
    return priors


def adjust_hubble_prior(priors, args, logger=None):
    """Set the cosmology (if sampling over the Hubble constant) and, if
    a precomputed weighting file is given, replace
    ``priors["Hubble_constant"]`` with an Interped prior built from it.

    Parameters
    ----------
    priors: dict
        The analysis priors, updated in place (and returned).
    args: argparse.Namespace | dict
        Must provide "Hubble_weight" (path to a whitespace-delimited
        file, with or without a "Hubble prior_weight" header) and,
        optionally, "Hubble"/"cosmology".
    logger: logging.Logger, optional

    Returns
    -------
    dict
        ``priors``, with "Hubble_constant" replaced if a weighting file
        was given.
    """
    if getattr(args, "Hubble", False) or "Hubble_constant" in priors:
        set_cosmology(getattr(args, "cosmology", None))

    hubble_weight = input_obj_to_str(args, "Hubble_weight")
    if hubble_weight:
        if logger:
            logger.info("Sampling over Hubble constant with pre-calculated prior")
            logger.info("Overwriting any Hubble prior in the prior file")
        try:
            Hubble_prior_data = pd.read_csv(hubble_weight, delimiter=" ", header=0)
            xx = Hubble_prior_data.Hubble.to_numpy()
            yy = Hubble_prior_data.prior_weight.to_numpy()
        except:  # noqa: E722
            xx, yy = np.loadtxt(hubble_weight).T

        Hmin = xx[0]
        Hmax = xx[-1]

        priors["Hubble_constant"] = Interped(
            xx, yy, minimum=Hmin, maximum=Hmax, name="Hubble_constant"
        )
    return priors


def h5_to_multivar_prior(h5_file_path, priors=None):
    """Build a MultivariateGaussian prior over each dataset in an HDF5
    file (mean/covariance estimated from the stored samples), merged
    into ``priors`` (upgraded to a ConditionalPriorDict if it wasn't one
    already).

    Parameters
    ----------
    h5_file_path: str
        Path to an HDF5 file whose top-level datasets are the
        parameters' posterior samples.
    priors: dict, optional
        Priors to merge the new ones into.

    Returns
    -------
    ConditionalPriorDict
    """
    if priors is None:
        priors = ConditionalPriorDict()

    h5_file_path = input_obj_to_str(h5_file_path, "h5 file path")
    with h5py.File(h5_file_path, "r") as f:
        # Load the data from the HDF5 file
        keys = list(f.keys())
        if len(keys) < 2:
            raise ValueError(f"Require at least 2 datasets in {h5_file_path}")
        data_array = np.column_stack([f[key][:] for key in keys])
    mean = np.mean(data_array, axis=0)
    cov = np.cov(data_array, rowvar=False)

    eos_dist = MultivariateGaussianDist(keys, mus=[mean], covs=[cov])
    priors.update({key: MultivariateGaussian(eos_dist, key) for key in keys})

    # We need "at least" a conditional Prior Dict, but should not "downgrade" CBC-dicts
    if isinstance(priors, ConditionalPriorDict):
        return priors
    return ConditionalPriorDict(priors)


def check_priors_and_likelihood_for_nmma(priors, likelihood):
    """Final pre-sampling adjustments to priors and likelihood.

    Parameters
    ----------
    priors: bilby.core.prior.PriorDict
    likelihood: NMMALikelihood

    Returns
    -------
    priors, likelihood
    """
    # remove constraints from priors and add to likelihood (should have happened already, but just in case)
    constraints = {
        k: priors.pop(k)
        for k in priors.copy().keys()
        if isinstance(priors[k], Constraint)
    }
    likelihood.constraints.update(constraints)

    test_draw = priors.sample(1)
    test_conversion = priors.conversion_function(test_draw)
    if len(test_draw) != len(test_conversion):
        # make sure any conversions are only done by likelihood
        prior_conv = priors.conversion_function
        likelihood.conv_functions.append(prior_conv)

    # add final conversions
    likelihood.setup_parameter_conversion()
    return priors, likelihood
