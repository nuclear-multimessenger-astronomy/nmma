import numpy as np

from nmma.em.lightcurve_generation import setup_HoNa_params, temp_photosphere_HoNa


class TestHoNaPhotosphere:
    """The photosphere of the Hotokezaka & Nakar model"""

    times = np.logspace(-1, 1, 50)
    parameters = {
        "log10_mej": -2.0,  # 0.01 Msun
        "vej_min": 0.1,
        "vej_max": 0.3,
        "vej_frac": 0.5,
        "log10_kappa_low_vej": -1.0,  # 0.1 cm^2/g
        "log10_kappa_high_vej": np.log10(0.5),  # 0.5 cm^2/g
        "n": 3.5,
    }

    def test_temperature_and_radius_are_positive_at_every_time(self):
        inv_temp, radius = temp_photosphere_HoNa(
            *setup_HoNa_params(self.times, self.parameters), self.parameters["n"]
        )
        assert inv_temp.shape == radius.shape == self.times.shape
        assert np.all(inv_temp > 0)
        assert np.all(radius > 0)
