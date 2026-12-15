import numpy as np
import pandas as pd
import pytest
from bilby.core.prior import PriorDict
from helpers import (
    EXAMPLE_DIR,
    KILONOVA_MODEL,
    KILONOVA_PRIOR,
    KILONOVA_TRANSIENT_CLASS,
    kilonova_model,
    write_injection_file,
)

from nmma.core.utils import read_trigger_time
from nmma.em import em_parsing, io, lightcurve_handling as lch


class TestLcsFromInjectionParameters:
    """lightcurve-generation simulates one light curve per injection; without
    measurement errors it is the detector-frame light curve of the model."""

    filters = ["ztfr", "ztfg"]
    n_injections = 2
    seed = 42
    label = "injection"
    # injection files carry their trigger time, as from nmma-create-injection
    trigger_time = 60000.0

    @classmethod
    def setup_class(cls):
        cls.injections = pd.DataFrame(
            PriorDict(str(KILONOVA_PRIOR)).sample(cls.n_injections)
        ).assign(simulation_id=range(cls.n_injections), trigger_time=cls.trigger_time)
        injection_file = write_injection_file(
            cls.outdir / "injection.json", cls.injections
        )
        cls.argv = [
            "--em-model", KILONOVA_MODEL,
            "--em-transient-class", KILONOVA_TRANSIENT_CLASS,
            "--injection-file", str(injection_file),
            "--filters", ",".join(cls.filters),
            "--injection-error-budget", "0",
            "--ignore-timeshift",
            "--generation-seed", str(cls.seed),
            "--outdir", str(cls.outdir),
            "--label", cls.label,
        ]  # fmt: skip
        lch.lcs_from_injection_parameters(cls.argv)
        cls.args = em_parsing.parsing_and_logging(
            em_parsing.lightcurve_parser, cls.argv
        )
        cls.model = kilonova_model(cls.filters)

    def light_curve_file(self, simulation_id):
        return self.outdir / f"{self.label}_{simulation_id}_lc.json"

    def test_writes_one_light_curve_per_injection(self):
        for simulation_id in self.injections["simulation_id"]:
            assert self.light_curve_file(simulation_id).is_file()

    def test_light_curves_are_the_detector_frame_model(self):
        for _, row in self.injections.iterrows():
            # --ignore-timeshift drops the timeshift before simulating
            injection = row.drop("timeshift").to_dict()
            parameters = self.model.parameter_conversion(injection)
            times, mags = self.model.gen_detector_lc(parameters)
            trigger_time = read_trigger_time(parameters, self.args, "mjd") or 0.0
            written = io.load_em_observations(
                self.light_curve_file(int(row.simulation_id))
            )
            for filt in self.filters:
                observed = np.isfinite(written[filt]["mag"])
                expected = np.interp(
                    written[filt]["time"][observed] - trigger_time, times, mags[filt]
                )
                assert written[filt]["mag"][observed] == pytest.approx(expected)

    def test_rerun_reads_the_written_light_curves(self):
        before = {f: f.stat().st_mtime_ns for f in self.outdir.glob("*_lc.json")}
        lch.lcs_from_injection_parameters(self.argv)
        after = {f: f.stat().st_mtime_ns for f in self.outdir.glob("*_lc.json")}
        assert after == before


class TestValidateLightcurve:
    """ZTF20abwysqy has three ztfg and one ztfr detection, all within 9 days of
    the first observation."""

    data_file = EXAMPLE_DIR / "candidate_data" / "ZTF20abwysqy.dat"
    # filters, min_obs, cutoff_time, expected validity
    cases = {
        "three ztfg detections": (["ztfg"], 3, 0, True),
        "one ztfr detection": (["ztfr"], 1, 0, True),
        "both filters": (["ztfg", "ztfr"], 1, 0, True),
        "filters from the data": (None, 0, 0, True),
        "cutoff after one day": (None, 1, 1, False),
    }

    @pytest.mark.parametrize("case", cases)
    def test_validate_lightcurve(self, case):
        filters, min_obs, cutoff_time, valid = self.cases[case]
        result = lch.validate_lightcurve(self.data_file, filters, min_obs, cutoff_time)
        assert result is valid
