import warnings

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.cosmology import Planck15, z_at_value
from bilby.core.prior import DeltaFunction, PriorDict, Uniform
from bilby.gw.prior import UniformComovingVolume
from helpers import eos_macro_tables

from nmma.core.constants import default_cosmology, set_cosmology
from nmma.core.conversion import (
    BNSEjectaFitting,
    CosmologyConverter,
    DisjointMassGrid,
    KilonovaEjectaFitting,
    MassGrid,
    ascending,
    eos_to_system_parameters,
    interpolate_on_mass_nodes,
    lagrange_stencil,
)


class TestCosmologyConverter:
    """Tests for CosmologyConverter."""

    alternative_cosmology = Planck15
    standard_z = 0.05
    standard_distance = 200.0
    standard_H0 = 70.0
    standard_Om0 = 0.3
    dlum_bounds = (10.0, 1000.0)  # Mpc
    z_bounds = (0.001, 0.5)
    H0_bounds = (60.0, 80.0)
    luminosity_distance_prior = Uniform(*dlum_bounds, name="luminosity_distance")
    alt_dlum_prior = UniformComovingVolume(
        *dlum_bounds, cosmology=alternative_cosmology, name="luminosity_distance"
    )
    peak_dlum_prior = DeltaFunction(peak=standard_distance, name="luminosity_distance")
    redshift_prior = Uniform(*z_bounds, name="redshift")
    peak_z_prior = DeltaFunction(peak=standard_z, name="redshift")
    Hubble_prior = Uniform(*H0_bounds, name="Hubble_constant")

    def setup_method(self):
        set_cosmology()
        self.converter = CosmologyConverter()

    def teardown_method(self):
        set_cosmology(default_cosmology)

    def true_redshift(self, distance, cosmology=default_cosmology):
        """Helper to compute the true redshift for a given luminosity distance
        using the default cosmology.
        """
        return z_at_value(cosmology.luminosity_distance, distance * u.Mpc).value

    def true_distance(self, redshift, cosmology=default_cosmology):
        """Helper to compute the true luminosity distance for a given redshift
        using the default cosmology.
        """
        return cosmology.luminosity_distance(redshift).value

    def test_setup(self):
        assert self.converter.cosmology == default_cosmology
        assert self.converter.conversion_function == self.converter.convert

        converter = CosmologyConverter(cosmology=self.alternative_cosmology)
        assert converter.cosmology.name == self.alternative_cosmology.name

    def test_default_conversion(self):
        parameters = {
            "luminosity_distance": self.standard_distance,
            "redshift": self.standard_z,
        }
        result_0 = self.converter(parameters)
        assert result_0 is parameters

        result_1 = self.converter({"redshift": self.standard_z})
        assert result_1["redshift"] == pytest.approx(self.standard_z)
        assert result_1["luminosity_distance"] == pytest.approx(
            self.true_distance(self.standard_z)
        )

        result_2 = self.converter({"luminosity_distance": self.standard_distance})
        assert result_2["luminosity_distance"] == pytest.approx(self.standard_distance)
        assert result_2["redshift"] == pytest.approx(
            self.true_redshift(self.standard_distance)
        )

        with pytest.raises(ValueError):
            self.converter.convert({"Hubble_constant": self.standard_H0})

    def test_inversion(self):
        dlum_1 = self.converter.luminosity_distance(self.standard_z)
        dlum_2 = self.converter.luminosity_distance(
            self.standard_z, cosmology=self.alternative_cosmology
        )
        assert dlum_1 != pytest.approx(dlum_2)

        inverted_z_1 = self.converter.redshift(dlum_1)
        inverted_z_2 = self.converter.redshift(
            dlum_2, cosmology=self.alternative_cosmology
        )
        assert inverted_z_1 == pytest.approx(self.standard_z)
        assert inverted_z_2 == pytest.approx(self.standard_z)

        redshift_1 = self.converter.redshift(self.standard_distance)
        redshift_2 = self.converter.redshift(
            self.standard_distance, cosmology=self.alternative_cosmology
        )
        assert redshift_1 != pytest.approx(redshift_2)

        inverted_dlum_1 = self.converter.luminosity_distance(redshift_1)
        inverted_dlum_2 = self.converter.luminosity_distance(
            redshift_2, cosmology=self.alternative_cosmology
        )
        assert inverted_dlum_1 == pytest.approx(self.standard_distance)
        assert inverted_dlum_2 == pytest.approx(self.standard_distance)

    def test_redshift_computation(self):
        distances = np.linspace(*self.dlum_bounds, 100)
        expected = self.true_redshift(distances)

        # interpolsation based
        redshifts = self.converter.redshift(distances)
        assert redshifts == pytest.approx(expected, rel=1e-3)

        # check pandas input
        distances = pd.Series(distances)
        redshifts = self.converter.redshift(distances)
        assert redshifts == pytest.approx(expected, rel=1e-3)

        # direct computation
        direct_redshifts = self.converter.redshift(distances[:40])
        assert direct_redshifts == pytest.approx(expected[:40])

    def test_distmod(self):
        assert self.converter.distmod(1e-5) == pytest.approx(0.0)  # 10 pc in Mpc
        distance_pc = self.standard_distance * 1e6
        assert self.converter.distmod(self.standard_distance) == pytest.approx(
            5.0 * np.log10(distance_pc / 10.0)
        )

    def test_cosmo_grid(self):
        dmin, dmax = self.dlum_bounds
        dist_grid, z_grid = self.converter.get_cosmo_grids(dmin, dmax)
        assert dist_grid[0] == pytest.approx(dmin)
        assert dist_grid[-1] == pytest.approx(dmax)
        assert z_grid[0] == pytest.approx(self.true_redshift(dmin))
        assert z_grid[-1] == pytest.approx(self.true_redshift(dmax))

    def test_cosmo_grid_interpolation_accuracy(self):
        # the grid replaces the exact inversion in sampling, also for wide priors
        wide_dlum_bounds = (1.0, 5000.0)  # Mpc
        max_relative_error = 1e-4
        dist_grid, z_grid = self.converter.get_cosmo_grids(*wide_dlum_bounds)
        distances = np.geomspace(*wide_dlum_bounds, 50)
        interpolated = np.interp(distances, dist_grid, z_grid)
        assert interpolated == pytest.approx(
            self.true_redshift(distances), rel=max_relative_error
        )

    def test_sampled_cosmology_scalar(self):
        ref_cosmo = default_cosmology.clone(H0=self.standard_H0, Om0=self.standard_Om0)
        test_parameters = {
            "Hubble_constant": self.standard_H0,
            "Omega_matter": self.standard_Om0,
        }
        with pytest.raises(KeyError):
            self.converter.cosmology_to_distance(test_parameters)

        test_parameters_1 = test_parameters | {
            "luminosity_distance": self.standard_distance,
        }
        result_1 = self.converter.cosmology_to_distance(test_parameters_1)
        assert result_1["redshift"] == pytest.approx(
            self.converter.redshift(self.standard_distance, cosmology=ref_cosmo)
        )

        test_parameters_2 = test_parameters | {"redshift": self.standard_z}
        result_2 = self.converter.cosmology_to_distance(test_parameters_2)
        assert result_2["luminosity_distance"] == pytest.approx(
            self.converter.luminosity_distance(self.standard_z, cosmology=ref_cosmo)
        )

    def test_sampled_cosmology_array(self):
        hubble_constants = np.linspace(*self.H0_bounds, 3)
        distances = np.array([self.standard_distance for _ in hubble_constants])
        redshifts = np.array([self.standard_z for _ in hubble_constants])

        result_1 = self.converter.cosmology_to_distance(
            {"Hubble_constant": hubble_constants, "luminosity_distance": distances}
        )
        expect_1 = [
            self.true_redshift(d, default_cosmology.clone(H0=h0))
            for h0, d in zip(hubble_constants, distances)
        ]
        assert result_1["redshift"] == pytest.approx(expect_1)

        result_2 = self.converter.cosmology_to_distance(
            {"Hubble_constant": hubble_constants, "redshift": redshifts}
        )

        expect_2 = [
            self.true_distance(z, self.converter.cosmology.clone(H0=h0))
            for h0, z in zip(hubble_constants, redshifts)
        ]
        assert result_2["luminosity_distance"] == pytest.approx(expect_2)

    def test_from_priors(self):
        # default to absolute mags
        converter = CosmologyConverter.from_priors(PriorDict())
        result_0 = converter({})
        assert result_0["luminosity_distance"] == pytest.approx(1e-5)
        assert result_0["redshift"] == 0.0

        # Hubble_constant alone is rejected
        with pytest.raises(ValueError):
            CosmologyConverter.from_priors({"Hubble_constant": self.Hubble_prior})

        # fixed values
        converter = CosmologyConverter.from_priors({"redshift": self.peak_z_prior})
        result_1 = converter({})
        assert converter.conversion_function == converter._constant_cosmo
        assert result_1["redshift"] == pytest.approx(self.standard_z)
        assert result_1["luminosity_distance"] == pytest.approx(
            self.true_distance(self.standard_z)
        )
        converter = CosmologyConverter.from_priors(
            {"luminosity_distance": self.peak_dlum_prior}
        )
        result_2 = converter({})
        assert converter.conversion_function == converter._constant_cosmo
        assert result_2["luminosity_distance"] == pytest.approx(self.standard_distance)
        assert result_2["redshift"] == pytest.approx(
            self.true_redshift(self.standard_distance)
        )

        # sampled values
        converter = CosmologyConverter.from_priors({"redshift": self.redshift_prior})
        assert converter.conversion_function == converter.convert
        result_3 = converter({"redshift": self.standard_z})
        assert result_3["luminosity_distance"] == pytest.approx(
            self.true_distance(self.standard_z)
        )
        assert result_3["redshift"] == pytest.approx(self.standard_z)

        converter = CosmologyConverter.from_priors(
            {"luminosity_distance": self.luminosity_distance_prior}
        )
        assert converter.conversion_function == converter._grid_cosmo

        result4 = converter({"luminosity_distance": self.standard_distance})

        assert result4["redshift"] == pytest.approx(
            self.true_redshift(self.standard_distance), rel=1e-4
        )
        assert result4["luminosity_distance"] == pytest.approx(self.standard_distance)

    def test_from_cosmological_priors(self):
        converter = CosmologyConverter.from_priors(
            {"luminosity_distance": self.alt_dlum_prior}
        )
        result_0 = converter({"luminosity_distance": self.standard_distance})

        assert converter.cosmology == self.alternative_cosmology
        assert result_0["redshift"] == pytest.approx(
            self.true_redshift(self.standard_distance, self.alternative_cosmology),
            abs=1e-5,
        )
        assert result_0["luminosity_distance"] == pytest.approx(self.standard_distance)

        converter = CosmologyConverter.from_priors(
            {
                "luminosity_distance": self.luminosity_distance_prior,
                "Hubble_constant": self.Hubble_prior,
            }
        )
        assert converter.conversion_function == converter.cosmology_to_distance
        result_1 = converter(
            {
                "luminosity_distance": self.standard_distance,
                "Hubble_constant": self.standard_H0,
            }
        )
        assert result_1["redshift"] == pytest.approx(
            self.true_redshift(
                self.standard_distance,
                self.alternative_cosmology.clone(H0=self.standard_H0),
            )
        )

        converter = CosmologyConverter.from_priors(
            {
                "redshift": self.redshift_prior,
                "Hubble_constant": self.Hubble_prior,
            }
        )
        result_2 = converter(
            {
                "redshift": self.standard_z,
                "Hubble_constant": self.standard_H0,
            }
        )
        assert result_2["luminosity_distance"] == pytest.approx(
            self.true_distance(
                self.standard_z,
                self.alternative_cosmology.clone(H0=self.standard_H0),
            )
        )
        assert result_2["luminosity_distance"] != pytest.approx(
            self.true_distance(self.standard_z)
        )


class TestEoSToSystemParameters:
    """Component properties from EOS values at their masses, here looked up
    linearly in mass on the first test EOS."""

    mass_1_source = np.array([1.2, 1.4, 1.9, 2.1])
    mass_2_source = np.array([1.1, 1.3, 1.25, 1.0])
    spins = np.array([0.0, 0.1, 0.25, 0.35])
    above_spin_limit = 0.45  # above the default chi_lim
    mass_below_table = 0.1
    supramassive_factor = 1.02  # times M_tov

    @classmethod
    def setup_class(cls):
        cls.table = eos_macro_tables()[0]
        cls.tov_mass = cls.table[1].max()
        cls.m_source = np.stack([cls.mass_1_source, cls.mass_2_source], axis=-1)
        cls.chi = np.stack([cls.spins, cls.spins[::-1]], axis=-1)
        cls.radius, cls.ln_lam = cls.table_values(cls.m_source)

    @classmethod
    def table_values(cls, m_source):
        "Radius and ln Lambda of the table at ``m_source``, 0 and -inf outside"
        radii, masses, ln_lams = cls.table
        radius = np.interp(m_source, masses, radii, left=0.0, right=0.0)
        ln_lam = np.interp(m_source, masses, ln_lams, left=-np.inf, right=-np.inf)
        return radius, ln_lam

    def test_neutron_stars_keep_their_values(self) -> None:
        lambdas, radii, is_ns = eos_to_system_parameters(
            self.radius, self.ln_lam, self.m_source, self.chi, self.tov_mass
        )
        np.testing.assert_array_equal(lambdas, np.exp(self.ln_lam))
        np.testing.assert_array_equal(radii, self.radius)
        assert np.all(is_ns == 1)

    def test_black_holes_have_no_values(self) -> None:
        chi = self.chi.copy()
        chi[:, 1] = self.above_spin_limit
        m_max = self.supramassive_factor * self.mass_1_source[:, None]
        # every first component exactly at its maximum mass
        m_max[:, 0] = self.mass_1_source
        lambdas, radii, is_ns = eos_to_system_parameters(
            self.radius, self.ln_lam, self.m_source, chi, m_max
        )
        assert np.all(is_ns == 0)
        assert np.all(lambdas == 0.0)
        assert np.all(radii == 0.0)

    def test_values_outside_the_eos_vanish(self) -> None:
        "Masses outside the EOS remain flagged as NS, with lambda and radius 0"
        m_source = np.array([self.mass_below_table, self.mass_2_source[0]])
        radius, ln_lam = self.table_values(m_source)
        lambdas, radii, is_ns = eos_to_system_parameters(
            radius, ln_lam, m_source, np.zeros(2), self.tov_mass
        )
        assert (lambdas[0], radii[0], is_ns[0]) == (0.0, 0.0, 1)
        assert lambdas[1] > 0.0


class MassGridTestContainer:
    """Behaviour every mass grid must provide; run through the concrete test classes.
    Subclasses define ``make_grid`` and set ``self.tov_masses``,
    ``self.query_masses`` (inside every grid) and ``self.outside_masses`` before
    calling this setup_method."""

    interpolations = ("linear", "quadratic")
    seed = 42

    def setup_method(self) -> None:
        self.grid = self.make_grid()
        self.grids = {
            name: self.make_grid(interpolation=name) for name in self.interpolations
        }
        self.grid_masses = self.grid.masses(self.tov_masses)
        self.node_indices = np.arange(self.grid.n_points)
        self.rng = np.random.default_rng(self.seed)
        self.radii = self.rng.normal(size=self.grid_masses.shape)
        self.ln_lams = self.rng.normal(size=self.grid_masses.shape)
        # as provided by the EoSGenerators, shape (n_eos, 2, n_points)
        self.curves = np.stack([self.radii, self.ln_lams], axis=1)
        # one table: the grid curves of the largest TOV mass
        self.table_masses = self.grid_masses[-1]
        self.table_curves = self.curves[-1]

    def test_masses_span_m_min_to_tov_mass(self) -> None:
        assert self.grid_masses.shape == (len(self.tov_masses), self.grid.n_points)
        assert self.grid_masses[:, 0] == pytest.approx(self.grid.m_min)
        assert self.grid_masses[:, -1] == pytest.approx(self.tov_masses)
        assert np.all(np.diff(self.grid_masses, axis=-1) > 0)

    def test_grid_index_inverts_masses(self) -> None:
        index, outside = self.grid.grid_index(self.grid_masses, self.tov_masses)
        assert index == pytest.approx(np.broadcast_to(self.node_indices, index.shape))
        assert not outside.any()

    def test_grid_index_flags_masses_outside(self) -> None:
        _, outside = self.grid.grid_index(self.outside_masses, self.tov_masses)
        assert outside.all()

    def test_config_round_trip(self) -> None:
        rebuilt = MassGrid.from_config(self.grid.config())
        assert type(rebuilt) is type(self.grid)
        assert rebuilt.config() == self.grid.config()
        assert rebuilt.masses(self.tov_masses) == pytest.approx(self.grid_masses)

    def test_interpolate_reproduces_grid_values(self) -> None:
        for grid in self.grids.values():
            radii, ln_lams = grid.interpolate(
                self.grid_masses, self.tov_masses, self.curves
            )
            assert radii == pytest.approx(self.radii)
            assert ln_lams == pytest.approx(self.ln_lams)

    def test_interpolate_shares_masses_between_eos(self) -> None:
        shared = np.broadcast_to(
            self.query_masses, (len(self.tov_masses), len(self.query_masses))
        )
        values = self.grid.interpolate(self.query_masses, self.tov_masses, self.curves)
        expected = self.grid.interpolate(shared, self.tov_masses, self.curves)
        assert values.shape == (2,) + shared.shape
        np.testing.assert_array_equal(values, expected)

    def test_interpolate_is_nan_outside(self) -> None:
        for grid in self.grids.values():
            values = grid.interpolate(self.outside_masses, self.tov_masses, self.curves)
            assert np.isnan(values).all()

    def test_curves_are_interpolated_independently(self) -> None:
        for grid in self.grids.values():
            values = grid.interpolate(self.query_masses, self.tov_masses, self.curves)
            for j in range(self.curves.shape[1]):
                (single,) = grid.interpolate(
                    self.query_masses, self.tov_masses, self.curves[:, j : j + 1]
                )
                np.testing.assert_array_equal(values[j], single)

    def test_tov_masses_match_shape(self) -> None:
        tov_masses = np.concatenate([self.tov_masses, self.tov_masses])
        for wrong in (tov_masses, self.tov_masses[:1]):
            with pytest.raises(ValueError):
                self.grid.interpolate(self.query_masses, wrong, self.curves)

    def test_resample_reproduces_grid_curves(self) -> None:
        "The TOV mass of a table is its last node mass, so grid curves stay the same"
        for grid in self.grids.values():
            values = grid.resample(self.table_masses, *self.table_curves)
            assert values == pytest.approx(self.table_curves)


class TestMassGrid(MassGridTestContainer):
    n_points = 20
    m_min = 1.0
    power = 1.5
    n_mass_samples = 30
    emulator_grid_config = {"n_points": 40, "m_min": 1.0, "power": 2.0}
    invalid_interpolation = "cubic"

    def make_grid(self, **kwargs) -> MassGrid:
        return MassGrid(self.n_points, self.m_min, self.power, **kwargs)

    def setup_method(self) -> None:
        self.tov_masses = np.array([2.1, 2.6])
        self.query_masses = np.array([1.0, 1.03, 1.4, 1.95, 2.09])
        self.outside_masses = np.array([0.9, 2.7])
        super().setup_method()

    def test_from_n_mass_samples(self) -> None:
        grid = MassGrid.from_n_mass_samples(self.n_mass_samples)
        assert type(grid) is MassGrid
        expected = np.linspace(1.0, self.tov_masses, self.n_mass_samples, axis=-1)
        assert grid.masses(self.tov_masses) == pytest.approx(expected)

    def test_from_config_detects_power_grid(self) -> None:
        grid = MassGrid.from_config(self.emulator_grid_config)
        assert type(grid) is MassGrid
        assert grid.n_points == self.emulator_grid_config["n_points"]

    def test_interpolation_sets_the_order(self) -> None:
        for interpolation, grid in self.grids.items():
            assert grid._order == MassGrid.interpolation_orders[interpolation]
        with pytest.raises(ValueError):
            MassGrid(interpolation=self.invalid_interpolation)

    def test_node_interpolation_matches_grid_on_turnover_grid(self) -> None:
        "A power-2 grid is uniform in sqrt(M_tov - m), so both interpolations agree"
        for interpolation in self.interpolations:
            grid = MassGrid(
                self.n_points, self.m_min, power=2.0, interpolation=interpolation
            )
            masses = grid.masses(self.tov_masses)
            on_grid = grid.interpolate(self.query_masses, self.tov_masses, self.curves)
            for i, (node_masses, curves) in enumerate(zip(masses, self.curves)):
                on_nodes = interpolate_on_mass_nodes(
                    self.query_masses, node_masses, *curves, order=grid._order
                )
                assert on_nodes == pytest.approx(on_grid[:, i], nan_ok=True)


class TestDisjointMassGrid(MassGridTestContainer):
    n_low = 8
    n_high = 12
    split_value = 1.8
    m_min = 1.0
    default_split_value = 2.0

    def make_grid(self, **kwargs) -> DisjointMassGrid:
        return DisjointMassGrid(self.n_low, self.n_high, self.split_value, **kwargs)

    def setup_method(self) -> None:
        # the first TOV mass lies below the split value -> equally spaced fallback
        self.tov_masses = np.array([1.7, 2.1, 2.6])
        self.query_masses = np.array([1.0, 1.25, 1.5, 1.69])
        self.outside_masses = np.array([0.9, 2.7])
        super().setup_method()

    def test_from_n_mass_samples(self) -> None:
        grid = MassGrid.from_n_mass_samples((self.n_low, self.n_high))
        assert type(grid) is DisjointMassGrid
        assert grid.split_value == self.default_split_value
        grid = MassGrid.from_n_mass_samples((self.n_low, self.n_high, self.split_value))
        assert grid.config() == self.grid.config()

    def test_interpolation_is_passed_on(self) -> None:
        for interpolation, grid in self.grids.items():
            assert grid._order == MassGrid.interpolation_orders[interpolation]
            assert grid.power == 1.0

    def test_masses_match_former_disjoint_construction(self) -> None:
        tov_mass = self.tov_masses[-1]
        low = np.linspace(self.m_min, self.split_value, self.n_low)
        high_steps = np.arange(1, self.n_high + 1) / self.n_high
        high = self.split_value + (tov_mass - self.split_value) * high_steps
        assert self.grid.masses(tov_mass) == pytest.approx(np.concatenate([low, high]))

    def test_fallback_below_split_value(self) -> None:
        tov_mass = self.tov_masses[0]
        expected = np.linspace(self.m_min, tov_mass, self.n_low + self.n_high)
        assert self.grid.masses(tov_mass) == pytest.approx(expected)

    def test_grid_index_is_linear_in_mass_between_nodes(self) -> None:
        "Midpoints in mass between grid points lie halfway between their indices"
        tov_masses = self.tov_masses[-1:]
        masses = self.grid.masses(tov_masses[0])
        midpoints = 0.5 * (masses[1:] + masses[:-1])
        (index,), _ = self.grid.grid_index(midpoints, tov_masses)
        assert index == pytest.approx(self.node_indices[:-1] + 0.5)


class TestMassNodeInterpolation:
    """Interpolation of one EOS table on its node masses (interpolate_on_mass_nodes,
    lagrange_stencil) and the validation of node masses (ascending)."""

    orders = (1, 2)
    # polynomials in sqrt(M_tov - m) that each order reproduces exactly
    exact_polynomials = {1: (11.0, 2.0), 2: (11.0, 2.0, -0.5)}
    seed = 42

    def setup_method(self) -> None:
        self.node_masses = np.array([0.8, 1.1, 1.5, 1.8, 2.0, 2.1, 2.15])
        self.m_tov = self.node_masses[-1]
        self.query_masses = np.array([0.8, 1.0, 1.4, 1.95, 2.12, 2.15])
        self.outside_masses = np.array([0.5, 2.2])
        self.rng = np.random.default_rng(self.seed)
        self.curves = self.rng.normal(size=(2, len(self.node_masses)))
        self.rising = np.array([1.0, 1.5, 2.0, 2.2])

    def test_node_values_are_reproduced(self) -> None:
        for order in self.orders:
            values = interpolate_on_mass_nodes(
                self.node_masses, self.node_masses, *self.curves, order=order
            )
            assert values == pytest.approx(self.curves)

    def test_nan_outside_the_table_without_warnings(self) -> None:
        for order in self.orders:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                values = interpolate_on_mass_nodes(
                    self.outside_masses, self.node_masses, *self.curves, order=order
                )
            assert np.isnan(values).all()

    def test_node_masses_must_be_one_ascending_table(self) -> None:
        stacked = np.stack([self.node_masses, self.node_masses])
        for node_masses in (stacked, self.node_masses[::-1]):
            with pytest.raises(ValueError):
                interpolate_on_mass_nodes(self.query_masses, node_masses, *self.curves)

    def test_lagrange_weights_sum_to_one(self) -> None:
        nodes = -np.sqrt(self.m_tov - self.node_masses)
        x = -np.sqrt(self.m_tov - self.query_masses)
        for order in self.orders:
            indices, weights = lagrange_stencil(nodes, x, order + 1)
            assert indices.shape == weights.shape == (len(x), order + 1)
            assert weights.sum(axis=-1) == pytest.approx(1.0)

    def test_ascending(self) -> None:
        assert ascending(self.rising)
        assert not ascending(self.rising[::-1])
        gap = self.rising.copy()
        gap[1] = np.nan
        flat = self.rising.copy()
        flat[1] = flat[0]
        for masses in (gap, flat, self.rising[:1]):
            assert not ascending(masses)


class TestBNSEjectaFitting:
    def test_bns_ejecta_conversion_rejects_non_ns_component(self):
        """FIXME Weizmann: regression test for a bug in BNSEjectaFitting.bns_ejecta_conversion.

        radius_1/radius_2 are 0 (not a real Schwarzschild radius) for a mass
        outside the EOS's tabulated range, so compactness = mass*geom_msun_km/radius
        is inf for that component. dynamic_mass_fitting_KrFo/log10_disk_mass_fitting
        clip negative fit values via np.maximum(0, .), which silently turned that
        inf into a finite mdyn_fit=0.0 before np.isfinite() downstream had any
        chance to notice, log10(0 + alpha) then came out as an ordinary finite
        number for a system that isn't actually a BNS under this EOS. Verified
        directly against the exact formula: with mass_1_source=2.5 (above ALF2's
        ~2.09 Msun TOV mass) and radius_1=0, this used to return a finite
        log10_mej_dyn instead of -inf.
        """
        fitter = BNSEjectaFitting()
        params = dict(
            mass_1_source=np.array([2.5]),
            mass_2_source=np.array([1.3]),
            radius_1=np.array([0.0]),  # outside ALF2's mass range -> not a NS
            radius_2=np.array([13.1]),
            alpha=np.array([0.04]),
            ratio_zeta=np.array([0.5]),
            TOV_mass=np.array([2.0854]),
            R_16=np.array([12.0]),
        )
        (
            log10_mej_dyn,
            log10_mej_wind,
            log10_mej_total,
            _,
        ) = fitter.bns_ejecta_conversion(params)
        assert not np.isfinite(log10_mej_dyn[0]), (
            "log10_mej_dyn should be -inf when mass_1 isn't a real NS under this EOS"
        )
        assert not np.isfinite(log10_mej_wind[0]), (
            "log10_mej_wind should be -inf when mass_1 isn't a real NS under this EOS"
        )
        assert not np.isfinite(log10_mej_total[0])


class TestKilonovaEjectaFitting:
    def test_kn_ejecta_fitting_requires_both_components_to_be_ns(self):
        """FIXME Weizmann: regression test for KilonovaEjectaFitting's routing.

        It used to route to bns_parameter_conversion whenever radius_1>0 alone,
        without also checking radius_2>0. mass_1 >= mass_2 by convention, so
        radius_1>0 usually implies radius_2>0 too (a lighter mass is inside the
        EOS's mass range whenever a heavier one is), but not always: mass_2
        can fall below the EOS table's tabulated minimum while mass_1 is a
        valid NS mass, and that row was still (wrongly) treated as BNS,
        silently publishing a finite ejecta mass instead of -inf.
        """
        # two rows, to force numpy's vectorized np.where routing path (the
        # if/elif scalar path only ever runs for single-injection calls, which
        # the real pipeline, always operating on a whole dataframe, never
        # does; a length-1 array can be truth-tested directly by numpy without
        # raising, so it wouldn't actually exercise the routing bug here)
        fitter = KilonovaEjectaFitting()
        params = dict(
            mass_1_source=np.array([1.8, 1.4]),
            mass_2_source=np.array([1.3, 1.3]),
            radius_1=np.array(
                [13.0, 13.2]
            ),  # row 0: >0, would wrongly route to BNS alone
            radius_2=np.array(
                [0.0, 13.1]
            ),  # row 0: <=0, mass_2 isn't a real NS; row 1: genuine BNS
            alpha=np.array([0.04, 0.04]),
            ratio_zeta=np.array([0.5, 0.5]),
            TOV_mass=np.array([2.0854, 2.0854]),
            R_16=np.array([12.0, 12.0]),
            # np.where evaluates both the bns_ and nsbh_parameter_conversion
            # branches eagerly for every row (only the result is masked
            # afterwards), so nsbh_parameter_conversion's inputs must be valid
            # for all rows too, even the ones that will end up routed to BNS.
            chi_1=np.array([0.0, 0.0]),
        )
        (
            log10_mej_dyn,
            log10_mej_wind,
            log10_mej_total,
            _,
        ) = fitter.ejecta_parameter_conversion(params)
        assert not np.isfinite(log10_mej_dyn[0]), "invalid secondary should give -inf"
        assert not np.isfinite(log10_mej_wind[0]), "invalid secondary should give -inf"
        assert not np.isfinite(log10_mej_total[0]), "invalid secondary should give -inf"
        assert np.isfinite(log10_mej_dyn[1]), (
            "a genuine BNS row should not be affected by the fix"
        )
