import numpy as np
import pytest
import torch
from bilby.core.prior import PriorDict, Uniform
from pocomc.flow import Flow
from pocomc_bilby.plugin import PocoMC as BilbyPocoMC
from pocomc_bilby.prior import PriorWrapper
from schwimmbad import SerialPool
from test_parallel_sampler import NMMASamplerTestContainer
from test_runners import needs_mpirun

from nmma.core.pocomc import (
    NMMAPocoMCSampler,
    PocoMC,
    StopSampling,
    build_flow,
)


class TestNMMAPocoMCSampler:
    seed = 5
    n_total = 256
    n_effective = 64
    n_active = 32
    pytorch_threads = 1
    training_threads = 2
    posterior_train_frequency = 3
    parameter_names = ["a", "b", "c"]
    parameter_range = (-1.0, 1.0)

    def setup_method(self) -> None:
        # pocomc sets the torch threads of the whole process
        self.threads_before = torch.get_num_threads()
        self.iterations_in_hook = []
        self.prior = PriorDict(
            {
                name: Uniform(*self.parameter_range, name=name)
                for name in self.parameter_names
            }
        )
        self.sampler = self.build_sampler()

    def build_sampler(self, **sampler_overrides) -> NMMAPocoMCSampler:
        kwargs = dict(
            n_effective=self.n_effective,
            n_active=self.n_active,
            random_state=self.seed,
            pytorch_threads=self.pytorch_threads,
        )
        return NMMAPocoMCSampler(
            prior=PriorWrapper(self.prior, self.parameter_names, False),
            likelihood=self.dummy_log_likelihood,
            iteration_hook=self.record_iteration,
            **(kwargs | sampler_overrides),
        )

    @staticmethod
    def dummy_log_likelihood(theta) -> float:
        return -0.5 * np.sum(((np.asarray(theta) - 0.3) / 0.1) ** 2)

    def record_iteration(self) -> None:
        self.iterations_in_hook.append(self.sampler.t)

    def stop_sampling(self) -> None:
        raise StopSampling

    def test_log_likelihood_notwrapped(self) -> None:
        assert self.sampler.log_likelihood is self.dummy_log_likelihood

    def test_run_calls_hook_at_every_iteration_boundary(self) -> None:
        self.sampler.run(n_total=self.n_total, progress=False)
        first, *_ = self.iterations_in_hook
        expected = list(range(first, self.sampler.t))
        assert self.iterations_in_hook == expected

    def test_hook_stops_run(self) -> None:
        self.sampler.iteration_hook = self.stop_sampling
        with pytest.raises(StopSampling):
            self.sampler.run(n_total=self.n_total, progress=False)

    def test_pytorch_threads_leave_sampling_single_threaded(self) -> None:
        self.sampler = self.build_sampler(pytorch_threads=self.training_threads)
        assert torch.get_num_threads() == 1
        self.sampler.run(n_total=self.n_total, progress=False)
        assert torch.get_num_threads() == 1


class TestPocoMC(NMMASamplerTestContainer):
    sampler_class = PocoMC
    bilby_class = BilbyPocoMC
    mpi_pool_kind = "IdlingMPIPool"
    n_effective = 64
    n_active = 32
    n_total = 256
    sampler_args = dict(
        sampler_kwargs=dict(
            n_effective=n_effective,
            n_active=n_active,
            n_total=n_total,
            n_evidence=512,
            progress=False,
            balance_particles=False,
            posterior_train_frequency=1,
        ),
    )

    def setup_method(self) -> None:
        super().setup_method()
        self.coupling_passes = PocoMC.nmma_default_kwargs["flow_passes"]
        self.n_workers = 12
        # (n_active, n_effective) -> balanced to n_workers
        self.balanced_particle_numbers = {
            (30, 64): (24, 51),
            (256, 512): (252, 504),
            (5, 10): (12, 24),
            (24, 48): (24, 48),
        }
        self.changed_x_range = (-2.0, 2.0)
        self.runs["changed_prior"] = dict(
            run=self.run_under_mpi,
            starts_from="stopped",
            prior=self.build_prior(self.changed_x_range),
        )
        # pocomc_bilby's settings that the sampler controls itself
        self.enforced_run_settings = ("save_every", "resume_state_path")
        # settings of pocomc.Sampler that the sampler passes itself
        self.call_site_init_keys = (
            "n_dim",
            "periodic",
            "reflective",
            "output_dir",
            "output_label",
        )

    def particle_numbers(self, sampler: PocoMC) -> tuple[int, int]:
        kwargs = sampler.external_init_kwargs
        return kwargs["n_active"], kwargs["n_effective"]

    def build_with_particle_numbers(
        self, n_active: int | None, n_effective: int | None, **sampler_overrides
    ) -> PocoMC:
        particle_numbers = dict(n_active=n_active, n_effective=n_effective)
        return self.build_sampler(
            sampler_overrides=particle_numbers | sampler_overrides
        )

    def test_external_init_kwargs(self) -> None:
        init_kwargs = self.sampler.external_init_kwargs
        assert self.particle_numbers(self.sampler) == (self.n_active, self.n_effective)
        assert init_kwargs["random_state"] is None
        for key in [*self.call_site_init_keys]:
            assert key not in init_kwargs

    def test_boundaries(self) -> None:
        periodic = self.sampler._get_pocomc_boundaries("periodic")
        reflective = self.sampler._get_pocomc_boundaries("reflective")
        assert periodic == [self.parameter_names.index("phi")]
        assert reflective == [self.parameter_names.index("psi")]

    def test_external_run_kwargs(self) -> None:
        run_kwargs = self.sampler.external_run_kwargs
        assert run_kwargs["n_total"] == self.n_total
        for key in self.enforced_run_settings:
            assert key not in run_kwargs

    def test_init_sampler_kwargs_derives_missing_particle_number(self) -> None:
        derived_n_active = self.build_with_particle_numbers(None, self.n_effective)
        assert self.particle_numbers(derived_n_active) == (
            self.n_effective // 2,
            self.n_effective,
        )
        derived_n_effective = self.build_with_particle_numbers(self.n_active, None)
        assert self.particle_numbers(derived_n_effective) == (
            self.n_active,
            2 * self.n_active,
        )

    def test_init_sampler_kwargs_derives_omitted_particle_number(self) -> None:
        sampler_kwargs = self.sampler_args["sampler_kwargs"]
        for omitted, expected in [
            ("n_active", (self.n_effective // 2, self.n_effective)),
            ("n_effective", (self.n_active, 2 * self.n_active)),
        ]:
            given_kwargs = {k: v for k, v in sampler_kwargs.items() if k != omitted}
            sampler = self.build_sampler(sampler_kwargs=given_kwargs)
            assert self.particle_numbers(sampler) == expected, omitted

    def test_restore_random_states_includes_torch(self) -> None:
        states = self.sampler.random_states()
        draws = torch.rand(self.n_draws)
        self.build_sampler().restore_random_states(states)
        assert torch.equal(torch.rand(self.n_draws), draws)

    def started_sampler(self, **sampler_overrides) -> PocoMC:
        """The sampler after ``start_sampler`` on a serial pool, with
        ``sampler_overrides`` in its settings."""
        threads_before = torch.get_num_threads()
        sampler = self.build_sampler(sampler_overrides=sampler_overrides)
        pool = SerialPool()
        # as in run_serially, which counts the master as the one worker
        pool.size = 1
        sampler.start_sampler(pool)
        # pocomc sets the torch threads of the whole process
        torch.set_num_threads(threads_before)
        return sampler

    def flow_passes(self, sampler: PocoMC) -> set[int]:
        """The numbers of passes of the inverse of the flow of ``sampler``."""
        transforms = sampler.sampler.flow.flow.transform.transforms
        return {transform.passes for transform in transforms}

    def test_start_sampler_builds_coupling_flow(self) -> None:
        sampler = self.started_sampler()
        assert self.flow_passes(sampler) == {self.coupling_passes}

    def test_start_sampler_with_bilby_defaults_builds_pocomc_flow(self) -> None:
        sampler = self.started_sampler(bilby_defaults=True)
        assert self.flow_passes(sampler) == {len(self.parameter_names)}

    def test_start_sampler_passes_pytorch_threads(self) -> None:
        custom_pytorch_threads = 3
        sampler = self.started_sampler(pytorch_threads=custom_pytorch_threads)
        assert sampler.sampler.pytorch_threads == custom_pytorch_threads

    def test_balance_to_pool(self) -> None:
        for given, balanced in self.balanced_particle_numbers.items():
            sampler = self.build_with_particle_numbers(*given, balance_particles=True)
            sampler.balance_to_pool(self.n_workers)
            assert self.particle_numbers(sampler) == balanced, given

    @needs_mpirun
    def test_resume_rejects_changed_prior(self) -> None:
        completed = self.completed_run("changed_prior")
        assert "different prior" in completed.stderr
        assert not self.result_file("changed_prior").is_file()
        # the failure must also reach the scheduler, via mpirun's exit code
        assert completed.returncode != 0


class TestBuildFlow:
    n_dim = 5
    n_samples = 64
    seed = 3
    coupling_passes = 2
    pocomc_flows = ("maf3", "nsf6")
    # float32 precision of a flow's forward and inverse round trip
    round_trip_tolerance = 1e-4

    def setup_method(self) -> None:
        torch.manual_seed(self.seed)
        self.samples = torch.randn(self.n_samples, self.n_dim)

    def parameter_shapes(self, flow) -> dict:
        return {name: tuple(p.shape) for name, p in flow.state_dict().items()}

    def test_without_passes_leaves_flow_to_pocomc(self) -> None:
        for flow_name in self.pocomc_flows:
            assert build_flow(flow_name, self.n_dim, None) == flow_name

    def test_fully_autoregressive_flow_matches_pocomc_architecture(self) -> None:
        for flow_name in self.pocomc_flows:
            built = build_flow(flow_name, self.n_dim, self.n_dim)
            pocomc_flow = Flow(self.n_dim, flow_name).flow
            assert type(built) is type(pocomc_flow), flow_name
            assert self.parameter_shapes(built) == self.parameter_shapes(pocomc_flow), (
                flow_name
            )

    def test_coupling_flow_inverse_inverts_forward(self) -> None:
        for flow_name in self.pocomc_flows:
            flow = Flow(
                self.n_dim, build_flow(flow_name, self.n_dim, self.coupling_passes)
            )
            latent, _ = flow.forward(self.samples)
            recovered, _ = flow.inverse(latent)
            assert torch.allclose(
                recovered, self.samples, atol=self.round_trip_tolerance
            ), flow_name

    def test_passes_reject_unknown_flow(self) -> None:
        unknown_flow = "realnvp4"
        with pytest.raises(ValueError, match=unknown_flow):
            build_flow(unknown_flow, self.n_dim, self.coupling_passes)
