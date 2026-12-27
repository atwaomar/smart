import pytest

from smart.cli import parse_args
from smart.config import Settings


def test_arguments_override_settings(tmp_path):
    settings = Settings("omar/mains", 1, tmp_path, None)
    assert parse_args(settings, "etape", "", []).dataset == "omar/mains"
    args = parse_args(settings, "etape", "", ["--dataset", "omar/autre", "--version", "2"])
    assert (args.dataset, args.version) == ("omar/autre", 2)


def test_dataset_is_required(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(Settings(None, None, tmp_path, None), "etape", "", [])
