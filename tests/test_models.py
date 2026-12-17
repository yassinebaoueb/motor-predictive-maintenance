import pytest

from pdm.models import MODELS, build_model


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_can_be_built(name):
    assert hasattr(build_model(name), "fit")


def test_unknown_model_gives_a_clear_error():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("xgboost_v99")
