import pytest

from src.app_mode import model_error_message, navigation_specs, resolve_application_mode


def titles(mode):
    return {title for entries in navigation_specs(mode).values() for _, title, _ in entries}


def test_mode_defaults_to_local_and_cloud_secret_selects_public_demo():
    assert resolve_application_mode({}) == "local"
    assert resolve_application_mode({}, {"AERIALVISION_MODE": "public_demo"}) == "public_demo"


def test_environment_mode_overrides_secret_and_is_case_insensitive():
    assert resolve_application_mode(
        {"AERIALVISION_MODE": "LOCAL"}, {"AERIALVISION_MODE": "public_demo"}
    ) == "local"


def test_invalid_mode_fails_closed():
    with pytest.raises(ValueError, match="AERIALVISION_MODE"):
        resolve_application_mode({"AERIALVISION_MODE": "publik"})


def test_local_navigation_preserves_review_and_demo_hides_it():
    local_titles = titles("local")
    demo_titles = titles("public_demo")
    assert "Annotation Review" in local_titles
    assert "Annotation Review" not in demo_titles
    assert local_titles - {"Annotation Review"} == demo_titles


def test_public_model_errors_do_not_expose_checkpoint_paths():
    error = FileNotFoundError("missing at /redacted/server/models/model.pth")
    message = model_error_message("YOLO26n", error, public_demo=True)
    assert "checkpoint is unavailable" in message
    assert "/redacted/" not in message
    assert model_error_message("YOLO26n", RuntimeError("bad runtime"), True).endswith("deployment logs for dependency or checkpoint details.")


def test_local_model_errors_keep_diagnostic_detail():
    message = model_error_message("MobileNetV2", RuntimeError("test detail"), public_demo=False)
    assert "test detail" in message
