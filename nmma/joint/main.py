import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pickle
from argparse import Namespace
from pathlib import Path

try:
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
except ImportError:
    rank = 0

if rank != 0:
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)

from bilby.core.prior import PriorDict

from ..core.parsing import PARALLEL_SAMPLERS
from ..core.runners import bilby_sampling, pbilby_sampling
from ..core.utils import logger
from .joint_likelihood import MultiMessengerLikelihood
from .multi_parsing import parse_analysis_args


def find_data_dump(
    outdir: str, label: str | None = None, **changes
) -> tuple[dict, dict]:
    """The data dump that ``nmma-generation`` wrote for ``outdir`` and
    ``label``: ``outdir`` itself if it is a data dump, else
    ``<outdir>/data/<label>_data_dump.pickle``, or, without ``label``, the
    only data dump in ``<outdir>/data``.

    Parameters
    ----------
    outdir : str
        The outdir of the generation, or the path of its data dump.
    label : str, optional
        The label of the data dump.
    **changes
        Further changes to the arguments stored in the data dump.

    Returns
    -------
    dict
        The loaded data dump.
    dict
        ``changes``, with the outdir of the data dump (the parent of its
        ``data`` directory), and ``label`` if given.

    Raises
    ------
    FileNotFoundError
        If there is no such data dump.
    ValueError
        If ``<outdir>/data`` holds several data dumps and no ``label``
        selects one.
    """
    if outdir.endswith("_dump.pickle"):
        file = Path(outdir)
    elif label:
        file = Path(outdir, "data", f"{label}_data_dump.pickle")
    else:
        found = sorted(Path(outdir, "data").glob("*_dump.pickle"))
        if len(found) > 1:
            raise ValueError(
                f"Several data dumps in {outdir}/data: {[f.name for f in found]}. "
                "Select one with --label, or give its path."
            )
        file = found[0] if found else Path(outdir, "data", "*_dump.pickle")
    if not file.is_file():
        raise FileNotFoundError(f"No data dump {file}.")

    with open(file, "rb") as f:
        data_dump = pickle.load(f)
    changes = changes | dict(outdir=str(file.parent.parent))
    if label:
        changes["label"] = label
    return data_dump, changes


def changed_args(args: Namespace, changes: dict) -> Namespace:
    """A copy of ``args`` with ``changes`` applied; ``sampler_kwargs`` are
    updated instead of replaced."""
    sampler_kwargs = dict(getattr(args, "sampler_kwargs", None) or {})
    sampler_kwargs |= changes.get("sampler_kwargs", {})
    changes["sampler_kwargs"] = sampler_kwargs
    return Namespace(**vars(args) | changes)


def analysis_runner(data_dump: dict, **changes):
    """
    Run the analysis described by a data dump.

    Rebuilds the priors and the likelihood from the data dump, with the
    arguments stored in it changed by ``changes`` (see ``changed_args``), and
    samples with ``pbilby_sampling`` when ``args.sampler`` is ``"dynesty"``
    or ``"pocomc"`` and ``bilby_sampling`` otherwise.

    Parameters
    ----------
    data_dump : dict
        The data dump written by ``nmma-generation``.
    **changes
        Changes to the arguments stored in the data dump.

    Returns
    -------
    The return value of ``pbilby_sampling`` or ``bilby_sampling``.
    """
    args = changed_args(data_dump["args"], changes)
    priors = PriorDict.from_json(data_dump["prior_file"])

    ## Set up the likelihood
    likelihood = MultiMessengerLikelihood.setup_from_args(
        data_dump, priors, args, logger
    )

    ## adjust meta data to storable format
    meta_data = data_dump.copy()
    waveform_generator = meta_data.pop("waveform_generator", None)
    if waveform_generator is not None:
        meta_data["waveform_generator"] = waveform_generator.__repr__()
    ifo_list = meta_data.pop("ifo_list", None)
    if ifo_list is not None:
        meta_data["ifo_list"] = [ifo.__repr__() for ifo in ifo_list]

    shared = (likelihood, priors, args, data_dump.get("injection_parameters", None))
    if args.sampler in PARALLEL_SAMPLERS:
        return pbilby_sampling(*shared, meta_data=meta_data)
    return bilby_sampling(*shared, rank)


def nmma_analysis():
    """
    Entry point for ``nmma-analysis``: run a previously generated analysis,
    with some updated settings.
    """
    changes = parse_analysis_args()
    data_dump, changes = find_data_dump(**changes)
    analysis_runner(data_dump, **changes)
