import pytest
import yaml

from nmma.joint.multi_parsing import (
    create_nmma_analysis_parser,
    parse_analysis_args,
    unknown_to_skwargs,
)


def write_config(path, settings: dict) -> None:
    "An ini config file at ``path`` with ``settings``"
    path.write_text("".join(f"{key} = {val}\n" for key, val in settings.items()))


class TestAnalysisParsing:
    """The changes that ``nmma-analysis`` parses from its arguments."""

    label = "from_config"
    config_sampler = "dynesty"
    cli_sampler = "pocomc"
    stored_sampler_kwargs = {"n_active": 32, "flow": "nsf6"}
    # settings of the generation that the analysis takes from the data dump:
    # injection, prior-file only known to nmma-generation, em-model a setting
    # of the likelihood; injection is also the prefix of no analysis option
    generation_settings = {
        "injection": True,
        "prior-file": "generation.prior",
        "em-model": "Bu2026_MLP",
    }
    # unknown options, and the sampler settings they give
    unknown_options = ["--n-active", "128", "--flow-passes=3", "--progress"]
    unknown_kwargs = {"n_active": 128, "flow_passes": 3, "progress": True}
    # a setting of both samplers, the prefix of --sampler and --sampler-kwargs
    abbreviation_option = ["--sample", "tpcn"]

    def setup_method(self) -> None:
        self.parser = create_nmma_analysis_parser()
        self.generation_config = self.outdir / "generation.ini"
        analysis_settings = {
            "outdir": self.outdir,
            "label": self.label,
            "sampler": self.config_sampler,
            "sampler-kwargs": self.stored_sampler_kwargs,
        }
        write_config(
            self.generation_config, analysis_settings | self.generation_settings
        )
        self.changes_config = self.outdir / "changes.yaml"
        self.config_changes = {"max-its": 3, "sampler-kwargs": {"n_active": 64}}
        self.changes_config.write_text(
            yaml.safe_dump({"outdir": str(self.outdir)} | self.config_changes)
        )
        self.data_dump = self.outdir / "data" / f"{self.label}_data_dump.pickle"

    def test_outdir_given_as_target(self) -> None:
        options = ["--sampler", self.cli_sampler]
        changes = parse_analysis_args([str(self.outdir), *options])
        assert changes == dict(outdir=str(self.outdir), sampler=self.cli_sampler)

    def test_data_dump_given_as_target(self) -> None:
        changes = parse_analysis_args([str(self.data_dump)])
        assert changes == dict(outdir=str(self.data_dump))

    def test_generation_config_gives_settings_of_the_run(self) -> None:
        changes = parse_analysis_args([str(self.generation_config)])
        assert changes == dict(
            outdir=str(self.outdir),
            label=self.label,
            sampler=self.config_sampler,
            sampler_kwargs=self.stored_sampler_kwargs,
        )

    def test_config_of_changes(self) -> None:
        changes = parse_analysis_args([str(self.changes_config)])
        assert changes == dict(
            outdir=str(self.outdir),
            max_its=self.config_changes["max-its"],
            sampler_kwargs=self.config_changes["sampler-kwargs"],
        )

    def test_options_override_config(self) -> None:
        options = ["--sampler", self.cli_sampler]
        target = str(self.generation_config)
        changes = parse_analysis_args([target, *options])
        assert changes["sampler"] == self.cli_sampler

    def test_unknown_options_update_sampler_kwargs(self) -> None:
        target = str(self.generation_config)
        changes = parse_analysis_args([target, *self.unknown_options])
        assert changes["sampler_kwargs"] == (
            self.stored_sampler_kwargs | self.unknown_kwargs
        )

    def test_unknown_options_are_no_abbreviations(self) -> None:
        target = str(self.outdir)
        changes = parse_analysis_args([target, *self.abbreviation_option])
        key, value = self.abbreviation_option
        assert changes["sampler_kwargs"] == {key[2:]: value}

    def test_without_outdir_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            parse_analysis_args(self.unknown_options)

    def test_unknown_to_skwargs(self) -> None:
        kwargs = unknown_to_skwargs(self.unknown_options)
        assert kwargs == self.unknown_kwargs

        with pytest.raises(ValueError):
            unknown_to_skwargs(["positional"])
