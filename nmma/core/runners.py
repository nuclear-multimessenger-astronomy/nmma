import logging
import os
import signal
import sys
from argparse import Namespace
from copy import deepcopy
from itertools import product
from pathlib import Path
from time import sleep, time

import yaml
from bilby import run_sampler as run_bilby_sampler
from bilby.core.result import FileMovedError
from bilby.core.sampler import base_sampler as bs
from schwimmbad import MPIPool, MultiPool, SerialPool

from .base import check_priors_and_likelihood_for_nmma
from .parallel_sampler import (
    TERMINATION_SIGNALS,
    Dynesty,
    bilby_init_kwargs,
    sampler_settings_from_args,
    set_pool_worker,
)
from .parsing import (
    NLIVE_KWARGS,
    PARALLEL_SAMPLERS,
    nmma_base_parsing,
    single_messenger_analysis_parsing,
)
from .utils import logger, read_injection_file


# setup runs with args
def multi_analysis_loop(args, analysis_setup):
    """Run one or more analyses, expanding the ``multi``/``matrix`` sweep of
    ``args`` into separate sub-runs first (see ``sub_run_changes``). With
    ``per_injection``, every row of the injection file is a sub-run of its own,
    crossed with any ``multi``/``matrix`` sweep.

    With ``bash_template``, the sub-runs are not run, but written as a config
    and a script each (see ``write_sub_runs``). With ``independent_runs`` under
    MPI, every rank runs its share of the sub-runs on its own, with one process
    each, instead of all ranks running every sub-run together.

    Parameters
    ----------
    args: argparse.Namespace
        May provide ``multi``, ``matrix``, ``per_injection`` (with
        ``injection_file``), ``bash_template`` and ``independent_runs``.
    analysis_setup: callable
        Builds one run's priors, likelihood, and injection parameters
        from its (possibly modified) args.

    Returns
    -------
    bilby.core.result.Result or None
        From the last sub-run of this process; None if it ran none, or the
        sub-runs were only written.

    Raises
    ------
    KeyError
        If the sweep changes an argument that ``args`` does not have.
    """
    matrix = getattr(args, "matrix", None)
    if getattr(args, "per_injection", False):
        # one sub-run per row of the injection file, crossed with any other sweep
        n_injections = len(read_injection_file(args))
        matrix = (matrix or {}) | {"injection_num": list(range(n_injections))}
    runs = sub_run_changes(args.label, getattr(args, "multi", None), matrix)
    unknown = {key for _, changes in runs for key in changes} - set(vars(args))
    if unknown:
        raise KeyError(f"{sorted(unknown)} not known arguments... please remove")
    if getattr(args, "bash_template", None):
        write_sub_runs(args, runs)
        return None

    rank, size = 0, 1
    try:
        from mpi4py import MPI

        rank, size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
    except:  # noqa: E722
        pass
    sub_runs = [sub_run_args(args, label, changes) for label, changes in runs]
    sub_runs, rank, use_mpi = distribute_sub_runs(
        sub_runs, rank, size, getattr(args, "independent_runs", False)
    )

    if rank != 0 and not getattr(args, "verbose", False):
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)

    out = None
    for run_args in sub_runs:
        priors, likelihood, injection_parameters = analysis_setup(run_args)
        priors, likelihood = check_priors_and_likelihood_for_nmma(priors, likelihood)
        # dynesty and pocomc run in parallel under MPI or with several --cpus
        # (None: all available), otherwise through bilby
        parallel = use_mpi or getattr(run_args, "cpus", 1) != 1
        if run_args.sampler in PARALLEL_SAMPLERS and parallel:
            run_function = pbilby_sampling
        else:
            run_function = bilby_sampling
        out = run_function(
            likelihood, priors, run_args, injection_parameters, rank=rank
        )
    return out


def sub_run_changes(label, multi=None, matrix=None) -> list[tuple[str, dict]]:
    """Label and argument changes of each sub-run of a sweep.

    Parameters
    ----------
    label: str
        Label of the sweep, which the labels of the sub-runs extend.
    multi: dict, optional
        Either one argument mapped to a list of values, run as ``<label>_<i>``,
        or run names mapped to dicts of argument changes, run as
        ``<label>_<name>``.
    matrix: dict, optional
        Arguments mapped to lists of values; every combination is a sub-run,
        labelled by its values (or by argument name and index, for long values).
        Combined with ``multi``, every run of ``multi`` is crossed with every
        combination.

    Returns
    -------
    list of tuple
        (label, {argument: value}) of each sub-run, with argument names as in an
        ``argparse.Namespace``; a single unchanged run without a sweep.
    """
    runs = [(label, {})]
    if multi:
        runs = [(label + suffix, changes) for suffix, changes in multi_variants(multi)]
    if matrix:
        runs = [
            (run_label + suffix, run_changes | changes)
            for run_label, run_changes in runs
            for suffix, changes in matrix_variants(matrix)
        ]
    return runs


def multi_variants(multi: dict) -> list[tuple[str, dict]]:
    "Label suffix and argument changes of each run of a ``multi`` sweep"
    values = list(multi.values())
    if len(multi) == 1 and isinstance(values[0], list):
        key = argument_name(next(iter(multi)))
        return [(f"_{i}", {key: value}) for i, value in enumerate(values[0])]
    if all(isinstance(changes, dict) for changes in values):
        return [
            (f"_{name}", {argument_name(k): v for k, v in changes.items()})
            for name, changes in multi.items()
        ]
    raise ValueError(
        "multi must map one argument to a list of values, or run names to "
        "dicts of argument changes"
    )


def matrix_variants(matrix: dict) -> list[tuple[str, dict]]:
    "Label suffix and argument changes of each combination of a ``matrix`` sweep"
    keys = [argument_name(key) for key in matrix]
    variants = []
    for combination in product(*(enumerate(values) for values in matrix.values())):
        suffix = ""
        for key, (index, value) in zip(keys, combination):
            part = f"_{value}"
            suffix += part if len(part) <= 20 else f"_{key}_{index}"
        changes = {key: value for key, (_, value) in zip(keys, combination)}
        variants.append((suffix, changes))
    return variants


def argument_name(key: str) -> str:
    "Namespace name of an argument given by its option or config key"
    return key.lstrip("-").replace("-", "_")


def write_sub_runs(args, runs: list[tuple[str, dict]]) -> list[Path]:
    """Write a config and a script for each sub-run into its outdir.

    ``<label>.yaml`` is the base config of ``args`` with the sweep arguments
    removed and the label, outdir and changes of the sub-run applied, and
    ``<label>.sh`` is the ``bash_template`` with ``{{config}}`` (absolute path of
    that config), ``{{label}}`` and ``{{outdir}}`` replaced. All other content of
    the template, e.g. the SLURM settings and the command running the analysis,
    is kept as is. Relative paths in the configs are left unchanged, so the
    scripts must run from the working directory of the base config.

    Parameters
    ----------
    args: argparse.Namespace
        Must provide ``base_config``, the config file it was parsed from,
        ``bash_template`` and ``outdir``.
    runs: list of tuple
        (label, {argument: value}) of each sub-run, see ``sub_run_changes``.

    Returns
    -------
    list of Path
        The written scripts.

    Raises
    ------
    ValueError
        If ``args`` were not parsed from a config file.
    """
    base_config = getattr(args, "base_config", None)
    if base_config is None:
        raise ValueError("Writing sub-runs requires a config file as first argument")
    # the raw config, as configargparse reads it, without expanding variables
    base = yaml.safe_load(Path(base_config).read_text()) or {}
    bash_template = Path(args.bash_template).read_text()

    scripts = []
    for label, changes in runs:
        outdir = sub_run_outdir(args.outdir, changes)
        outdir.mkdir(parents=True, exist_ok=True)
        changes = changes | {"outdir": str(outdir)}
        config = (outdir / f"{label}.yaml").resolve()
        with open(config, "w") as f:
            yaml.safe_dump(sub_run_config(base, label, changes), f, sort_keys=False)
        bash_script = bash_template
        tokens = {"config": config, "label": label, "outdir": outdir}
        for token, value in tokens.items():
            bash_script = bash_script.replace(f"{{{{{token}}}}}", str(value))
        script = outdir / f"{label}.sh"
        script.write_text(bash_script)
        scripts.append(script)
    return scripts


def sub_run_outdir(outdir: str, changes: dict) -> Path:
    """Outdir of a sub-run: its own, if the sweep changes it, else ``outdir``;
    within it ``<injection_num>/``, if the sweep changes the injection."""
    run_outdir = Path(changes.get("outdir", outdir))
    if "injection_num" in changes:
        return run_outdir / str(changes["injection_num"])
    return run_outdir


def sub_run_config(base: dict, label: str, changes: dict) -> dict:
    """The ``base`` config with the sweep arguments removed, and the ``label`` and
    argument ``changes`` of a sub-run applied, under the spelling of the base
    config where it has the argument."""
    # arguments controlling a sweep, left out of the configs of its sub-runs
    sweep_args = (
        "multi",
        "matrix",
        "per_injection",
        "bash_template",
        "independent_runs",
    )
    config = {k: v for k, v in base.items() if argument_name(k) not in sweep_args}
    spelling = {argument_name(key): key for key in config}
    for key, value in ({"label": label} | changes).items():
        config[spelling.get(key, key.replace("_", "-"))] = value
    return config


def sub_run_args(args, label: str, changes: dict):
    "A copy of ``args`` with the ``label`` and argument ``changes`` of a sub-run"
    run_args = deepcopy(args)
    run_args.label = label
    for key, value in changes.items():
        setattr(run_args, key, value)
    return run_args


def distribute_sub_runs(sub_runs: list, rank: int, size: int, independent: bool):
    """The sub-runs this process takes part in, its rank within them, and whether
    they run under MPI. Independent sub-runs are dealt out to the ``size`` ranks
    in turn and run with a single process each; otherwise every rank takes part
    in every sub-run."""
    if not independent:
        return sub_runs, rank, size > 1
    own_runs = sub_runs[rank::size]
    for run_args in own_runs:
        run_args.cpus = 1
    return own_runs, 0, False


def bilby_sampling(likelihood, priors, args, injection_parameters=None, rank=0):
    """Run bilby's run_sampler and post-process the result: convert the
    posterior, save it, plot a corner plot, and (if requested) produce
    best-fit diagnostics.

    Parameters
    ----------
    likelihood: NMMALikelihood
    priors: bilby.core.prior.PriorDict
    args: argparse.Namespace | dict
        If a dict, merged onto ``nmma_base_parsing``'s defaults first.
        Must provide ``sampler``, ``nlive`` (or ``reactive_sampling=True``
        with ``sampler="ultranest"``), ``outdir``, ``label``,
        ``sampling_seed``, ``soft_init``, ``cpus``, ``skip_sampling``,
        and, for post-processing, ``bestfit``/``plot``.
    injection_parameters: dict, optional
        True parameter values, restricted to varying columns before
        being passed to ``plot_corner``.
    rank: int, default 0
        MPI rank; only rank 0 does any post-processing (others return
        None immediately after sampling).

    Returns
    -------
    bilby.core.result.Result or None
        None on non-zero rank.
    """
    if isinstance(args, dict):
        def_args = nmma_base_parsing(single_messenger_analysis_parsing)
        def_args.__dict__.update(args)
        args = def_args

    # all settings of the sampler itself; bilby splits them up and fills in
    # its defaults
    # a copy, so that args stay as given; nlive in it takes priority over args
    sampler_kwargs = dict(getattr(args, "sampler_kwargs", None) or {})
    if not NLIVE_KWARGS & set(sampler_kwargs):
        sampler_kwargs["nlive"] = args.nlive
    print("Running with the following sampler_kwargs:")
    print(sampler_kwargs)
    check_point_delta_t = getattr(args, "check_point_delta_t", None)
    if check_point_delta_t is None:
        check_point_delta_t = 3600

    if args.skip_sampling:
        print("Sampling for 1 iteration and plotting checkpointed results.")
        if args.sampler == "pymultinest":
            sampler_kwargs["max_iter"] = 1
        elif args.sampler == "ultranest":
            sampler_kwargs["niter"] = 1
        elif args.sampler == "dynesty":
            sampler_kwargs["maxiter"] = 1

    cpus = getattr(args, "cpus", None) or os.cpu_count()

    result = run_bilby_sampler(
        likelihood,
        priors,
        sampler=args.sampler,
        outdir=args.outdir,
        label=args.label,
        seed=args.sampling_seed,
        soft_init=args.soft_init,
        queue_size=cpus,
        check_point_delta_t=check_point_delta_t,
        save=False,
        **sampler_kwargs,
    )

    if rank != 0:
        return

    try:
        result.posterior = likelihood.posterior_conversion(result.posterior)
        result.save_to_file()
        result.save_posterior_samples()
    except FileMovedError:
        # We assume the result was only moved here, no need to save
        result.outdir = args.outdir
        result.label = args.label
        result.parameter_labels_with_unit = None
        result_prior = result.priors.copy()
        for k, v in result_prior.items():
            if k in priors:
                v.latex_label = priors[k].latex_label
                result_prior[k] = v
        result.priors = result_prior
        # result.save_posterior_samples()

    if injection_parameters:
        var_columns = {
            col for col in result.posterior if len(result.posterior[col].unique()) > 1
        }
        injection_parameters = {
            k: v for k, v in injection_parameters.items() if k in var_columns
        }
    try:
        result.plot_corner(injection_parameters, priors)
    except RuntimeError:
        result.parameter_labels_with_unit = None
        for k, v in priors.copy().items():
            v.latex_label = None
            priors[k] = v
        result.priors = priors
        result.plot_corner(injection_parameters, priors)

    if args.bestfit or args.plot:
        result.posterior = likelihood.posterior_conversion(result.posterior)
        likelihood.post_process_bestfit(args, result)
    return result


def pbilby_sampling(
    likelihood,
    prior,
    args,
    injection_parameters,
    meta_data=None,
    **kwargs,
):
    """Run dynesty or pocomc (``args.sampler``) in parallel, along one of
    three paths that share ``run_pooled_sampler``: under MPI (``run_under_mpi``),
    with ``args.cpus`` local processes (``run_with_processes``; None: all
    CPUs), or, for a single CPU, serially (``run_serially``).

    Parameters
    ----------
    likelihood, prior
        As elsewhere in NMMA.
    args: argparse.Namespace
        CLI args, left unchanged.
    injection_parameters: dict, optional
    meta_data: dict, optional
    **kwargs
        Merged onto a copy of ``args`` (kwargs take priority), so CLI args can
        be overridden at the call site.

    Returns
    -------
    bilby.core.result.Result
        The formatted result (on the master only).
    """
    # kwargs > args in priority, so that command line arguments can override the config
    args = Namespace(**(vars(args) | kwargs))
    run_args = (likelihood, prior, args, injection_parameters, meta_data or {})
    try:
        from mpi4py import MPI

        if MPI.COMM_WORLD.Get_size() > 1:
            return run_under_mpi(*run_args)
    except ImportError:
        pass
    cpus = getattr(args, "cpus", None) or os.cpu_count()
    if cpus > 1:
        return run_with_processes(*run_args, cpus=cpus)
    return run_serially(*run_args)


class ReusableMPIPool(MPIPool):
    """``schwimmbad.MPIPool`` that tells its workers to quit only once, so
    that several pools can follow each other in one process (e.g. for
    sub-runs): schwimmbad closes every pool again at exit, which would message
    the workers once more while they finalise MPI."""

    def close(self) -> None:
        """Tell all the workers to quit, and forget them, so that the close
        at exit messages no one."""
        super().close()
        self.workers = set()


class IdlingMPIPool(ReusableMPIPool):
    """``ReusableMPIPool`` whose idle workers sleep instead of
    busy-polling.

    A waiting worker spins on ``Iprobe`` for ``spin_time`` seconds, so the
    back-to-back tasks of one ``map`` are picked up without delay, and then
    only polls every ``sleep_time`` seconds. This frees the cores of idle
    workers, e.g. for pocomc's flow training on the master.
    """

    spin_time = 0.01
    sleep_time = 0.001

    def wait(self, callback=None) -> None:
        """Serve tasks from the master until it sends None (see
        ``schwimmbad.MPIPool.wait``), idling via ``wait_for_task``."""
        if self.is_master():
            return

        from mpi4py import MPI

        status = MPI.Status()
        while True:
            self.wait_for_task(MPI.ANY_TAG)
            task = self.comm.recv(source=self.master, tag=MPI.ANY_TAG, status=status)
            if task is None:
                break

            func, arg = task
            self.comm.ssend(func(arg), self.master, status.tag)

        if callback is not None:
            callback()

    def wait_for_task(self, tag: int) -> None:
        """Block until a message from the master is available."""
        start = time()
        while not self.comm.Iprobe(source=self.master, tag=tag):
            if time() - start > self.spin_time:
                sleep(self.sleep_time)


def run_pooled_sampler(pool, likelihood, prior, args, injection_parameters, meta_data):
    """Build the driver of ``args.sampler`` ("dynesty" or "pocomc"), and run it
    on ``pool`` unless it has a cached result.

    The driver is also the worker of its own process, on which the pool
    functions run in a ``SerialPool``.

    Returns
    -------
    bilby.core.result.Result
        The formatted (or cached) result.
    """
    run_control_kwargs, sampler_kwargs = sampler_settings_from_args(args)
    if args.sampler == "dynesty":
        sampler_class = Dynesty
    elif args.sampler == "pocomc":
        # imported here, so that only the master ever loads torch
        from .pocomc import PocoMC as sampler_class

    driver = sampler_class(
        args,
        prior,
        likelihood,
        injection_parameters,
        sampler_kwargs=sampler_kwargs,
        meta_data=meta_data,
        **run_control_kwargs,
    )
    set_pool_worker(driver)
    if driver.cached_result is not None:
        logger.info(f"Using the cached result of {driver.label}.")
        return driver.cached_result
    driver.meta_data["pool"] = dict(kind=type(pool).__name__, size=pool.size)
    driver.start_sampler(pool)
    driver.run_sampler()
    return driver.format_result()


def init_pool_worker(args, prior, likelihood, injection_parameters) -> None:
    """Build the pool worker of this process (see ``build_pool_worker``), and
    make it the worker of the pool functions."""
    set_pool_worker(build_pool_worker(args, prior, likelihood, injection_parameters))


def init_local_pool_worker(*worker_args) -> None:
    """Initializer of each process of a ``MultiPool``: silence its logging and
    initialise its pool worker from ``worker_args`` (see ``init_pool_worker``),
    as the MPI ranks other than 0 do in ``run_under_mpi``."""
    for name in ("nmma", "bilby"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    init_pool_worker(*worker_args)


def build_pool_worker(args, prior, likelihood, injection_parameters) -> bs.Sampler:
    """The plain bilby Sampler on which a process of the pool (an MPI rank
    other than 0, or a ``MultiPool`` process) evaluates the likelihood and prior,
    with the driver's ``bilby_init_kwargs``.

    The process ignores termination signals: the master handles them, and
    needs the pool until it has checkpointed.
    """
    for signum in TERMINATION_SIGNALS:
        signal.signal(signum, signal.SIG_IGN)
    return bs.Sampler(
        likelihood,
        prior,
        skip_import_verification=True,
        **bilby_init_kwargs(args, likelihood, injection_parameters),
    )


def run_under_mpi(likelihood, prior, args, injection_parameters, meta_data):
    """The MPI path. The ranks other than 0 build their pool worker.
      Rank 0 runs the sampler.
    A failure on rank 0, or its exit with a non-zero code after an
    interruption, aborts all ranks, so that mpirun reports it.
    """
    from mpi4py import MPI

    is_worker = MPI.COMM_WORLD.Get_rank() != 0
    if is_worker:
        # each rank evaluates the likelihood it built itself, so that the
        # emulators keep their compiled state across evaluations
        init_pool_worker(args, prior, likelihood, injection_parameters)

    pool_class = IdlingMPIPool if args.sampler == "pocomc" else ReusableMPIPool
    try:
        with pool_class() as pool:
            return run_pooled_sampler(
                pool, likelihood, prior, args, injection_parameters, meta_data
            )
    except SystemExit as exit_info:
        # schwimmbad's pool exits the other ranks with 0 once rank 0 closes it,
        # and rank 0 exits with a code after an interruption
        if is_worker and not exit_info.code:
            return None
        if exit_info.code:
            MPI.COMM_WORLD.Abort(exit_info.code)
        raise
    except Exception:
        logger.exception("Sampling failed on the master.")
        MPI.COMM_WORLD.Abort(1)


def run_with_processes(
    likelihood, prior, args, injection_parameters, meta_data, cpus: int
):
    """The path with ``cpus`` local processes: a ``MultiPool`` forks them
    before the driver exists. Errors propagate; leaving the pool's context ends
    its processes.

    Raises
    ------
    RuntimeError
        If JAX's backend is already initialised in this process, since the
        forked processes would deadlock (run under mpirun instead).
    """
    if "jax" in sys.modules:
        raise RuntimeError(
            "JAX is already initialised in this process (e.g. by a fiesta "
            "model), so forked pool processes would deadlock. Run under mpirun "
            "instead of with --cpus > 1."
        )
    worker_args = (args, prior, likelihood, injection_parameters)
    with MultiPool(
        processes=cpus, initializer=init_local_pool_worker, initargs=worker_args
    ) as pool:
        return run_pooled_sampler(
            pool, likelihood, prior, args, injection_parameters, meta_data
        )


def run_serially(likelihood, prior, args, injection_parameters, meta_data):
    """The path without further processes: the driver evaluates everything
    itself, in a ``SerialPool``."""
    with SerialPool() as pool:
        # SerialPool reports 0 workers, but dynesty's queue needs at least 1
        pool.size = 1
        return run_pooled_sampler(
            pool, likelihood, prior, args, injection_parameters, meta_data
        )
