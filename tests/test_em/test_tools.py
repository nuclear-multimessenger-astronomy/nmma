import shutil
from argparse import Namespace

import h5py
import numpy as np
from helpers import DATA_DIR

from nmma.em.io import convert_skyportal_lcs
from nmma.em.lightcurve_handling import resample_lightcurve_grid

GRID_FILE = DATA_DIR / "lowmass_collapsar_updated.h5"
SKYPORTAL_FILE = DATA_DIR / "ZTF23aaxeacr_partial.csv"


def grid_keys(grid_file) -> list[str]:
    with h5py.File(grid_file, "r") as grid:
        return list(grid.keys())


class TestResampleLightcurveGrid:
    """resample-grid writes reduced copies of a light curve grid."""

    factor = 5
    base_filename = "lcs"
    seed = 21

    @classmethod
    def setup_class(cls):
        cls.keys = grid_keys(GRID_FILE)

    def grid_args(self, name: str, **settings) -> Namespace:
        args = dict(
            gridpath=GRID_FILE,
            random_seed=self.seed,
            base_dirname=self.outdir / name,
            base_filename=self.base_filename,
            downsample=False,
            fragment=False,
            factor=self.factor,
            shuffle=False,
            remove=False,
        )
        return Namespace(**(args | settings))

    def test_downsample_keeps_every_factor_th_light_curve(self):
        args = self.grid_args("downsampled", downsample=True)
        resample_lightcurve_grid(args)
        tag = f"downsampled_{self.factor}x"
        written = args.base_dirname / tag / f"{self.base_filename}_{tag}.h5"
        assert grid_keys(written) == self.keys[:: self.factor]

    def test_shuffled_fragments_keep_every_light_curve(self):
        args = self.grid_args("fragmented", fragment=True, shuffle=True)
        resample_lightcurve_grid(args)
        fragments = sorted(args.base_dirname.rglob("*.h5"))
        assert len(fragments) == self.factor
        kept = [key for fragment in fragments for key in grid_keys(fragment)]
        assert sorted(kept) == sorted(self.keys)

    def test_remove_deletes_the_reduced_copies(self):
        args = self.grid_args("removed", downsample=True, remove=True)
        resample_lightcurve_grid(args)
        assert not args.base_dirname.exists()


class TestConvertSkyportalLcs:
    """convert-skyportal-lcs writes the usable photometry next to the export."""

    def test_writes_the_usable_photometry(self):
        export = shutil.copy(SKYPORTAL_FILE, self.outdir / SKYPORTAL_FILE.name)
        (written,) = convert_skyportal_lcs(filepath=export)
        assert written == self.outdir / f"{SKYPORTAL_FILE.stem}.dat"
        rows = np.loadtxt(written, dtype=str, ndmin=2)
        assert 0 < len(rows) <= len(SKYPORTAL_FILE.read_text().splitlines()) - 1
