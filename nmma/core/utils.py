import json
import logging
import os
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from astropy import time
from bilby.core.prior import PriorDict
from bilby.core.result import read_in_result
from bilby.core.utils import (
    decode_bilby_json,
    random as bilby_random,
    setup_logger as bilby_setup_logger,
)


def setup_logger(log_level="INFO", outdir=Path.cwd(), label=None):
    try:
        level = getattr(logging, log_level.upper())
    except:
        raise ValueError(
            f"log_level {log_level} not understood. Must either bei 'debug', 'info', or 'warning'."
        )

    logger = logging.getLogger("nmma")
    logger.setLevel(level)

    bilby_setup_logger(log_level=level)

    if not any([isinstance(h, logging.StreamHandler) for h in logger.handlers]):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(name)s %(levelname)-8s: %(message)s", datefmt="%H:%M"
            )
        )
        stream_handler.setLevel(level)
        logger.addHandler(stream_handler)
    for handler in [h for h in logger.handlers if isinstance(h, logging.FileHandler)]:
        if (
            label
            and Path(handler.baseFilename) != Path(outdir, f"{label}.log").absolute()
        ):
            # another run of this process, e.g. of a sweep, logs to its own file
            logger.removeHandler(handler)
            handler.close()
    if not any([isinstance(h, logging.FileHandler) for h in logger.handlers]):
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        if label:
            log_file = outdir / f"{label}.log"
            file_handler = logging.FileHandler(str(log_file))
            file_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s %(levelname)-8s: %(message)s", datefmt="%H:%M"
                )
            )

            file_handler.setLevel(level)
            logger.addHandler(file_handler)
        bilby_setup_logger(outdir=str(outdir), label=label, log_level=level)

    for handler in logger.handlers:
        handler.setLevel(level)
    return logger


logger = setup_logger()


def _to_json(x):
    "Small helper to make numpy objects JSON serialisable"
    if hasattr(x, "tolist"):
        return x.tolist()
    raise TypeError(x)


def load_yaml(file_path):
    """
    Load a YAML file and return the parsed content.
    """
    return yaml.safe_load(os.path.expandvars(Path(file_path).read_text()))


def read_trigger_time(parameters=None, args=None, out_format="mjd"):
    trigger_time = None

    # get trigger time from parameters if available
    if parameters is not None:
        if "trigger_time" in parameters:
            trigger_time = time.Time(parameters["trigger_time"], format="mjd")
        elif "geocent_time_x" in parameters:
            trigger_time = time.Time(parameters["geocent_time_x"], format="gps")
        elif "geocent_time" in parameters:
            trigger_time = time.Time(parameters["geocent_time"], format="gps")

        # set the trigger time in args if available
        if trigger_time is not None and args is not None:
            args.trigger_time = getattr(trigger_time, out_format)

    # otherwise get trigger time from args if available
    if args is not None and trigger_time is None:
        if getattr(args, "gps", None):
            trigger_time = time.Time(args.gps, format="gps")
        elif args.trigger_time is not None:
            if getattr(args, "time_format", None) is not None:
                trigger_time = time.Time(args.trigger_time, format=args.time_format)
            else:
                try:
                    trigger_time = time.Time(args.trigger_time, format="mjd")
                    # this fails if not a valid time
                    trigger_time.datetime
                except ValueError:
                    trigger_time = time.Time(args.trigger_time, format="gps")

    if trigger_time is None:
        logger.warning(
            "Neither trigger_time, geocent_time nor geocent_time_x provided. This is a required argument. If you don't know the exact trigger time, use a free timeshift prior."
        )
        return None

    return getattr(trigger_time, out_format)


def read_injection_file(file):
    # work for both file-str and Namespace
    if isinstance(file, Namespace):
        if isinstance(file.injection, str):
            file.injection_file = file.injection
        file.injection_file = str(file.injection_file)
        if not file.injection_file.endswith(".json"):
            test_loc = Path(file.outdir) / f"{file.injection_file}.json"
            if test_loc.is_file():
                file.injection_file = test_loc
        inj_file = file.injection_file
    else:
        inj_file = file
    suffix = Path(inj_file).suffix
    if suffix in (".dat", ".csv"):
        # plain tables of injections, e.g. from GW simulations
        return pd.read_csv(inj_file, sep=r"\s+" if suffix == ".dat" else ",")
    with open(inj_file, "r") as f:
        injection_dict = json.load(f, object_hook=decode_bilby_json)
    return injection_dict["injections"]


def injection_from_args(args):
    if getattr(args, "injection", False) is True and not getattr(
        args, "injection_file", None
    ):
        return injection_from_prior(args)
    else:
        return injection_from_file(args)


def injection_from_file(args):
    injection_df = read_injection_file(args)
    return injection_df.iloc[args.injection_num].to_dict()


def injection_from_prior(args):
    bilby_random.seed(args.generation_seed)
    prior = getattr(args, "prior_file") or getattr(args, "prior")
    prior = PriorDict(prior)
    return prior.sample()


def set_filename(basename, args, identifier=""):
    outdir = Path(args.outdir)
    path = Path(basename)
    if not path.suffix:
        ext = getattr(args, "extension", "json")
        return outdir / f"{path.name}{identifier}.{ext}"

    elif path.suffix not in [".json", ".csv", ".dat"]:
        raise ValueError(f"Unsupported output file type: {path.suffix}")

    if path.parent == Path("."):
        outdir.mkdir(parents=True, exist_ok=True)
        return outdir / f"{path.stem}{identifier}{path.suffix}"

    return path.parent / f"{path.stem}{identifier}{path.suffix}"


def get_posteriors(posterior_samples, outdir=None):
    """
    Load posterior samples from a file or DataFrame.
    """
    if isinstance(posterior_samples, pd.DataFrame):
        return posterior_samples
    elif isinstance(posterior_samples, dict):
        return pd.DataFrame(posterior_samples)

    if isinstance(posterior_samples, Namespace):
        possible_suffixes = [".hdf5", ".json", ".h5"]
        base_name = Path(posterior_samples.label + "_result")
        if outdir is None:
            outdir = posterior_samples.outdir
        outdir = Path(outdir)
        for suff in possible_suffixes:
            out_path = base_name.with_suffix(suff)
            if out_path.exists():
                return read_in_result(out_path).posterior
            elif (outdir / out_path).exists():
                return read_in_result(outdir / out_path).posterior
        raise FileNotFoundError(
            f"Could not find {base_name} in {outdir} with suffixes {possible_suffixes}."
        )

    posterior_samples = Path(posterior_samples)
    if not posterior_samples.is_file():
        posterior_samples = Path(outdir) / posterior_samples
        assert posterior_samples.is_file(), (
            f"Posterior samples file {posterior_samples} not found."
        )

    stem, suffix = posterior_samples.stem, posterior_samples.suffix

    if stem.endswith("result"):
        result = read_in_result(posterior_samples)
        return result.posterior

    elif suffix in [".csv", ".txt", ".dat"]:
        posterior_samples = pd.read_csv(posterior_samples, sep=r"\s+", header=0)
    elif suffix == ".json":
        with open(posterior_samples, "r") as f:
            samples_dict = json.load(f, object_hook=decode_bilby_json)
        posterior_samples = pd.DataFrame(samples_dict["posterior"])
    elif suffix == ".hdf5":
        with h5py.File(posterior_samples, "r") as f:
            posterior_group = f["posterior"]
            posterior_samples = pd.DataFrame(
                {key: np.array(posterior_group[key]) for key in posterior_group.keys()}
            )
    else:
        raise ValueError("Unsupported file format, must be csv, txt, dat, json or hdf5")
    return posterior_samples


def read_bestfit_from_posterior(args, mode="max_likelihood", return_posterior=False):
    posterior_samples = get_posteriors(args)
    if mode == "max_likelihood":
        bestfit = posterior_samples.loc[posterior_samples.log_likelihood.idxmax()]
    elif mode == "max_posterior":
        bestfit = posterior_samples.loc[
            (posterior_samples.log_likelihood + posterior_samples.log_prior).idxmax()
        ]
    else:
        raise ValueError(
            f"Mode {mode} not recognized. Use 'max_likelihood' or 'max_posterior'."
        )
    bestfit_params = bestfit.to_dict()
    bestfit_idx = bestfit.name
    bestfit_params["best_fit_index"] = int(bestfit_idx)

    return (bestfit_params, posterior_samples) if return_posterior else bestfit_params


def read_bestfit_from_json(bestfit_file_json, cols, verbose=False):
    df = pd.read_json(bestfit_file_json, typ="series")
    truths = np.array([df[col] for col in cols if col in df])
    if verbose:
        print("\nLoaded Bestfit:")
        print(f"Truths from bestfit: {truths}")
    return truths.flatten()


def rejection_sample(posterior, weights, rng):
    keep = weights > rng.uniform(0, max(weights), weights.shape)
    return np.array(posterior)[keep], keep


def sig_lims(values, quantiles=None, sig_unc=2):
    "get limits to significant figures"
    if quantiles is None:
        quantiles = [0.16, 0.5, 0.84]
    q_low, q_mean, q_high = np.quantile(values, quantiles)
    low_err = q_mean - q_low
    high_err = q_high - q_mean
    error_of_interest = min(low_err, high_err)
    log_err = np.log10(error_of_interest)
    int_log = int(log_err) - 1 if log_err < 0 else int(log_err)
    ord_error = sig_unc - 1 - int_log
    if error_of_interest / 10.0**int_log > 3:
        ord_error -= 1
    if ord_error >= 0:
        fmt = f".{ord_error}f"
        return f"${{{q_mean:{fmt}}}}_{{-{low_err:{fmt}}}}^{{+{high_err:{fmt}}}}$"
    else:
        q_mean, low_err, high_err = np.around([q_mean, low_err, high_err], ord_error)
        return f"${{{int(q_mean)}}}_{{-{int(low_err)}}}^{{+{int(high_err)}}}$"


def input_obj_to_str(input_obj, ref_name=None):
    """Convert input object to string representation.

    Parameters
    ----------
    input_obj: str, list, dict, Namespace
        The input object to convert.

    Returns
    -------
    str
        String representation of the input object.
    """
    if isinstance(input_obj, Namespace):
        return getattr(input_obj, ref_name, None)
    if isinstance(input_obj, dict):
        try:
            return input_obj[ref_name]
        except KeyError:
            input_obj = list(input_obj.values())
    if isinstance(input_obj, list):
        input_obj = input_obj[0]

    if isinstance(input_obj, str):
        return input_obj
    else:
        raise TypeError("Input object could not be identified.")


def nan_level(data, level, weights=None):
    nans, clean_data = np.isnan(data), data[~np.isnan(data)]
    if weights is not None:
        weights = np.array(weights)[~nans]
        weights = weights / np.sum(weights)
    nan_share = np.sum((nans)) / len(data)
    if nan_share > level:
        return [np.nan, np.nan]
    rest_level = level - nan_share
    low = np.quantile(
        clean_data, (1 - rest_level) / 2, weights=weights, method="inverted_cdf"
    )
    up = np.quantile(
        clean_data, 1 - (1 - rest_level) / 2, weights=weights, method="inverted_cdf"
    )
    return [low, up]
