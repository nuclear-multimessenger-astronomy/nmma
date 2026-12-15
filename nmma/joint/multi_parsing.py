import argparse
import sys
from pathlib import Path

import bilby
from bilby_pipe import parser as bp_parser

from nmma.core.parsing import (
    base_analysis_parsing,
    check_for_config,
    sampling_parsing,
    sweep_parsing,
    yaml_parse,
)
from nmma.core.runners import with_sampler_kwargs
from nmma.em.em_parsing import em_analysis_parsing
from nmma.eos.eos_parsing import eos_parsing, tabulated_eos_parsing
from nmma.gw.gw_parsing import gw_parsing
from nmma.joint.joint_parsing import joint_likelihood_parsing

from .. import __version__  # noqa: E402

logger = bilby.core.utils.logger


def em_settings_parsing(parser):
    # general args
    """
    Add ``--light-curve-data`` in an "EM analysis input arguments" group.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the argument to.

    Returns
    -------
    argparse.ArgumentParser
        The same parser, with the arguments added.
    """
    em_input_parser = parser.add_argument_group(title="EM analysis input arguments")
    em_input_parser.add(
        "--light-curve-data", help="Path to the observed light curve data"
    )
    return parser


def main_analysis_parsing(parser):
    """
    Build the parser for ``nmma-analysis``: the settings of the run and of
    the sampling, which may change after ``nmma_generation``, without
    defaults, so that only the settings given change those of the data dump.

    Abbreviations are not matched, so that unknown options remain unknown
    instead of being taken as abbreviations of known ones (see
    :func:`parse_analysis_args`).

    Returns
    -------
    argparse.ArgumentParser
        The newly created parser.
    """
    parser = sampling_parsing(parser)

    run_group = parser.add_argument_group(title="Setting for the Main run")
    run_group.add_argument(
        "--sampler",
        default="dynesty",
        choices=["dynesty", "pocomc", "pymultinest"],
        help="The parallelised sampler to use (default: dynesty)",
    )
    run_group.add_argument("--permit-unknown", action="store_true")
    run_group.add_argument(
        "--outdir",
        help="The outdir of the run; in nmma-analysis, where the data dump of "
        "nmma-generation is found (<outdir>/data), or the data dump itself",
    )
    run_group.add_argument(
        "--label",
        help="The label of the run; in nmma-analysis, that of the data dump, "
        "if <outdir>/data holds several",
    )
    run_group.add_argument(
        "--result-format", default="hdf5", help="Format to save the result"
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s={__version__}\nbilby={bilby.__version__}",
    )
    return parser


def remove_argument_from_parser(parser, arg):
    """
    Remove an argument from ``parser`` by its destination.

    ``arg`` is matched with ``-`` replaced by ``_`` against each
    ``action.dest``. A ``ValueError`` raised during removal is caught and
    logged as a warning.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to remove the argument from.
    arg : str
        Argument name without leading dashes.
    """
    for action in parser._actions:
        if action.dest == arg.replace("-", "_"):
            try:
                parser._handle_conflict_resolve(None, [("--" + arg, action)])
            except ValueError as e:
                logger.warning(f"Error removing {arg}: {e}")
                logger.debug(f"{arg} not found in bilby_pipe args")


def _create_reduced_bilby_pipe_parser():
    """
    Build the ``bilby_pipe`` parser with a fixed list of arguments removed.

    The removed names cover versioning, scheduler and submission settings,
    post-processing hooks, sampler selection and the plotting options.

    Returns
    -------
    The parser from ``bilby_pipe.parser.create_parser`` with
    ``top_level=False``, after the removals.
    """
    bilby_pipe_parser = bp_parser.create_parser(top_level=False)
    bilby_pipe_arguments_to_ignore = [
        "version",
        "accounting",
        "local",
        "local-generation",
        "local-plot",
        "request-memory",
        "request-memory-generation",
        "request-cpus",
        "singularity-image",
        "scheduler",
        "scheduler-args",
        "scheduler-module",
        "scheduler-env",
        # "transfer-files",
        "online-pe",
        "osg",
        "email",
        "postprocessing-executable",
        "postprocessing-arguments",
        "sampler",
        "sampling-seed",
        "sampler-kwargs",
        "sampler_kwargs",
        "plot-calibration",
        "plot-corner",
        "plot-format",
        "plot-marginal",
        "plot-skymap",
        "plot-waveform",
    ]
    for arg in bilby_pipe_arguments_to_ignore:
        remove_argument_from_parser(bilby_pipe_parser, arg)

    return bilby_pipe_parser


def create_nmma_generation_parser():
    """
    Build the parser for ``nmma_generation``.

    Returns
    -------
    argparse.ArgumentParser
    """
    bilby_pipe_parser = _create_reduced_bilby_pipe_parser()
    generation_parser = argparse.ArgumentParser(
        "base", parents=[bilby_pipe_parser], conflict_handler="resolve"
    )

    generation_parser = em_settings_parsing(generation_parser)
    generation_parser = base_analysis_parsing(generation_parser)
    generation_parser = em_analysis_parsing(generation_parser)
    generation_parser = gw_parsing(generation_parser)
    generation_parser = joint_likelihood_parsing(generation_parser)
    generation_parser = tabulated_eos_parsing(generation_parser)
    generation_parser = eos_parsing(generation_parser)
    generation_parser = main_analysis_parsing(generation_parser)
    generation_parser = sweep_parsing(generation_parser)
    return generation_parser


def parse_generation_args(cli_args=[""]):
    """
    Parse arguments for ``nmma_generation``.

    Parameters
    ----------
    cli_args : list of str, default=[""]
        Arguments to parse, passed through
        :func:`nmma.core.parsing.check_for_config` first.

    Returns
    -------
    argparse.Namespace
        The parsed arguments.
    argparse.ArgumentParser
        The parser they were parsed with, as returned by
        :func:`nmma.core.parsing.check_for_config`.
    """
    generation_parser = create_nmma_generation_parser()
    generation_parser, cli_args = check_for_config(cli_args, [generation_parser], False)
    args = generation_parser.parse_args(args=cli_args)
    return args, generation_parser


def create_nmma_analysis_parser():
    analysis_parser = argparse.ArgumentParser(
        "nmma-analysis",
        allow_abbrev=False,
        description="Run the analysis of the data dump written by nmma-generation. "
        "Options unknown here, e.g. --n-active 512, are settings of the sampler, "
        "updating --sampler-kwargs.",
    )
    analysis_parser = main_analysis_parsing(analysis_parser)
    for action in analysis_parser._actions:
        action.default = argparse.SUPPRESS
    return analysis_parser


def parse_analysis_args(cli_args=[]) -> dict:
    """
    Parse the arguments of ``nmma-analysis`` into the changes to the
    arguments stored in the data dump.

    The run is located by ``outdir`` (and ``label``), which the first
    argument may give: an outdir of ``nmma_generation`` or a data dump stands
    for ``--outdir``, a config file (e.g. that of the generation) gives its
    settings known to ``analysis_parser``, ignoring all others. Unknown
    options update ``sampler_kwargs``.

    Parameters
    ----------
    cli_args : list of str
        Arguments to parse.

    Returns
    -------
    dict
        The settings given, among them ``outdir``.
    """
    analysis_parser = create_nmma_analysis_parser()
    cli_args = list(cli_args or sys.argv[1:])
    if cli_args and (
        cli_args[0].endswith("_dump.pickle") or Path(cli_args[0]).is_dir()
    ):
        cli_args.insert(0, "--outdir")
    parser, cli_args = check_for_config(
        cli_args,
        [analysis_parser],
        ignore_unknown_config_file_keys=True,
        allow_abbrev=False,
    )
    args, unknown = parser.parse_known_args(cli_args)
    if "outdir" not in args:
        raise ValueError("Give the outdir, data dump or config of a run.")
    changes = {k: v for k, v in vars(args).items() if k != "base_config"}
    # unknown options are settings of the sampler
    known = {action.dest for action in analysis_parser._actions}
    return with_sampler_kwargs(changes | unknown_to_skwargs(unknown), known)


def unknown_to_skwargs(unknown) -> dict:
    """
    The options in ``unknown`` as keyword arguments: ``--key value`` and
    ``--key=value`` with the value parsed as YAML, ``--key`` alone as True,
    and dashes in keys replaced by underscores.

    Parameters
    ----------
    unknown : list of str
        The unknown arguments, as left by ``parse_known_args``.

    Returns
    -------
    dict
    """
    kwargs = {}
    key = None
    for item in unknown:
        if item.startswith("--"):
            name, has_value, value = item[2:].partition("=")
            kwargs[name.replace("-", "_")] = yaml_parse(value) if has_value else True
            key = None if has_value else name.replace("-", "_")
        elif key is not None:
            kwargs[key] = yaml_parse(item)
            key = None
        else:
            raise ValueError(f"unrecognized argument: {item}")
    return kwargs
