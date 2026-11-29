import pytest
import yaml

from nmma.em.systematics import ValidationError, get_prior_strings, main


def legacy_config(with_time: dict | None = None, without_time: dict | None = None):
    "A legacy systematics configuration with the given entries switched on"
    return {
        "config": {
            "withTime": with_time or {"value": False},
            "withoutTime": without_time or {"value": False},
        }
    }


class TestLegacySystematicsPriors:
    """The prior strings of a legacy systematics configuration, as
    FilterSystematicsHandler reads them, and their validation."""

    uniform = {"type": "Uniform", "minimum": 0.0, "maximum": 1.0}
    time_nodes = 2
    filter_groups = [["bessellb", "bessellv"], "ztfr"]

    def setup_method(self):
        with_time = dict(
            self.uniform,
            value=True,
            time_nodes=self.time_nodes,
            filters=self.filter_groups,
        )
        self.with_time = legacy_config(with_time=with_time)
        self.without_time = legacy_config(without_time=dict(self.uniform, value=True))
        # expected prior names: one per filter group and time node
        self.with_time_names = [
            f"em_syserr_{group}_{node}"
            for group in ("bessellb___bessellv", "ztfr")
            for node in range(self.time_nodes)
        ]
        # invalid configurations and the message they are rejected with
        self.invalid = {
            "both switched on": (
                legacy_config(
                    dict(with_time, value=True), dict(self.uniform, value=True)
                ),
                "Only one configuration key can be set to True",
            ),
            "none switched on": (
                legacy_config(),
                "At least one configuration key must be set to True",
            ),
            "missing switch": (
                {"config": {"withTime": {}, "withoutTime": {"value": False}}},
                "'value' key must be present and be a boolean",
            ),
            "unknown filter": (
                legacy_config(dict(with_time, filters=[["bessellb", "unknown"]])),
                "Invalid filter value 'unknown'",
            ),
            "filter twice in a group": (
                legacy_config(dict(with_time, filters=[["bessellb", "bessellb"]])),
                "Duplicate filter value 'bessellb' within the same group",
            ),
            "filter in two groups": (
                legacy_config(dict(with_time, filters=[["bessellb"], "bessellb"])),
                "A filter can only be used in one group",
            ),
        }

    def test_with_time_gives_a_prior_per_filter_group_and_node(self):
        prior_strings = get_prior_strings(self.with_time)
        assert len(prior_strings) == len(self.with_time_names)
        for name, prior_string in zip(self.with_time_names, prior_strings):
            assert prior_string.startswith(f"{name} = Uniform(")

    def test_with_time_for_all_filters(self):
        self.with_time["config"]["withTime"]["filters"] = [None]
        prior_strings = get_prior_strings(self.with_time)
        assert [s.split(" = ")[0] for s in prior_strings] == [
            f"em_syserr_all_{node}" for node in range(self.time_nodes)
        ]

    def test_without_time_gives_a_single_prior(self):
        (prior_string,) = get_prior_strings(self.without_time)
        assert prior_string.startswith("em_syserr = Uniform(minimum=0.0, maximum=1.0")

    def test_invalid_configurations_are_rejected(self):
        for name, (config, message) in self.invalid.items():
            with pytest.raises(ValidationError, match=message):
                get_prior_strings(config)

    def test_main_reads_the_configuration_file(self):
        config_file = self.outdir / "systematics.yaml"
        config_file.write_text(yaml.safe_dump(self.with_time))
        assert main(config_file) == get_prior_strings(self.with_time)

    def test_main_rejects_unreadable_files(self):
        invalid_yaml = self.outdir / "invalid.yaml"
        invalid_yaml.write_text("{ invalid: yaml: content")
        with pytest.raises(yaml.YAMLError):
            main(invalid_yaml)
        with pytest.raises(FileNotFoundError):
            main(self.outdir / "missing.yaml")
