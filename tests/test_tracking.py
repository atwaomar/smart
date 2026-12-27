import os
import socket

import mlflow
import pytest

from smart import tracking
from smart.config import Settings
from smart.tracking import check_tracking, configure_mlflow


@pytest.fixture(autouse=True)
def isolated_mlflow(monkeypatch):
    """Remet MLflow et l'environnement dans leur état initial après chaque test."""
    for name in (
        "DATABRICKS_HOST",
        "DATABRICKS_TOKEN",
        "MLFLOW_EXPERIMENT_NAME",
        "MLFLOW_USE_DATABRICKS_SDK_MODEL_ARTIFACTS_REPO_FOR_UC",
    ):
        monkeypatch.setenv(name, "")
    uris = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    yield
    mlflow.set_tracking_uri(uris[0])
    mlflow.set_registry_uri(uris[1])


def make_settings(tmp_path, host="https://dbc-1.cloud.databricks.com", token="secret"):
    return Settings(None, None, tmp_path, None, databricks_host=host, databricks_token=token)


@pytest.mark.parametrize("suffix", ["", "/", "/browse?o=123"])
def test_configures_databricks(tmp_path, suffix):
    configure_mlflow(make_settings(tmp_path, f"https://dbc-1.cloud.databricks.com{suffix}"))
    assert os.environ["DATABRICKS_HOST"] == "https://dbc-1.cloud.databricks.com"
    assert os.environ["MLFLOW_EXPERIMENT_NAME"] == "/Shared/smart"
    assert mlflow.get_tracking_uri() == "databricks"
    assert mlflow.get_registry_uri() == "databricks-uc"


@pytest.mark.parametrize(
    ("host", "token"),
    [(None, "secret"), ("https://dbc-1.test", None), ("dbc-1.test", "secret"), ("http://a", "s")],
)
def test_refuses_incomplete_settings(tmp_path, host, token):
    with pytest.raises(ValueError, match="DATABRICKS_HOST"):
        configure_mlflow(make_settings(tmp_path, host, token))


def test_token_is_hidden(tmp_path):
    assert "secret" not in repr(make_settings(tmp_path))


def test_check_writes_reads_and_deletes_a_run(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    check_tracking("smart")
    assert mlflow.search_runs(experiment_names=["smart"], output_format="list") == []


def test_main_reports_missing_settings(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(tracking, "load_settings", lambda: make_settings(tmp_path, None, None))
    assert tracking.main() == 1
    assert "DATABRICKS_TOKEN" in caplog.text


def test_main_reports_an_unknown_host(tmp_path, monkeypatch, caplog):
    def fail(*_):
        raise socket.gaierror

    monkeypatch.setattr(tracking, "load_settings", lambda: make_settings(tmp_path))
    monkeypatch.setattr(socket, "getaddrinfo", fail)
    assert tracking.main() == 1
    assert "vérifier DATABRICKS_HOST" in caplog.text
