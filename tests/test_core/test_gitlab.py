import pytest

from nmma.core.gitlab import get_model, refresh_models_list

# GitLab SVD-models fetch path is retired alongside the rest of the
# SVD-test suite; surrogate equivalents land via huggingface_hub now.
pytestmark = pytest.mark.skip(reason="GitLab SVD download retired")


class TestGitlabModels:
    """Model files and the model catalog fetched from GitLab, into the class
    output directory instead of the user's model cache."""

    model_name = "LANLTP1_tf"
    filters = ["ztfg"]
    n_model_files = 2  # the core model file and one per filter

    def test_get_model_downloads_the_requested_files(self):
        files, filters = get_model(
            models_home=self.outdir, model_name=self.model_name, filters=self.filters
        )
        assert len(files) == self.n_model_files
        assert filters == self.filters

    def test_refresh_models_list(self):
        assert len(refresh_models_list(models_home=self.outdir)) > 0
