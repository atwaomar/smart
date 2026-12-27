import json

import httpx
import httpx2
import pytest
from ultralytics_platform import Platform

from smart.config import Settings
from smart.extraction.__main__ import main, parse_args
from smart.extraction.datalake import DatasetId
from smart.extraction.download import extract_dataset
from smart.extraction.ndjson import image_path, parse_export

HEADER = {"type": "dataset", "task": "detect", "class_names": {"0": "0_doigt"}}


def make_image(file, split="train"):
    return {
        "type": "image",
        "file": file,
        "url": f"https://files.test/{split}/{file}?signature=secret",
        "split": split,
        "annotations": {"boxes": [[0, 0.5, 0.5, 0.2, 0.2]]},
    }


def make_platform(calls=None):
    """Vrai SDK, branché sur un faux serveur."""

    def handler(request):
        if calls is not None:
            calls.append(request)
        return httpx2.Response(200, json={"downloadUrl": "https://files.test/export"})

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    return Platform(api_key="cle-de-test", http_client=client)


def make_http(images, broken=(), calls=None):
    def handler(request):
        if request.url.path == "/export":
            return httpx.Response(200, text="\n".join(map(json.dumps, [HEADER, *images])))
        name = request.url.path.rsplit("/", 1)[-1]
        if calls is not None:
            calls.append(name)
        return httpx.Response(500) if name in broken else httpx.Response(200, content=b"image")

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("text", ["omar/mains", "ul://omar/datasets/mains", " omar/mains "])
def test_parse_dataset_id(text):
    assert DatasetId.parse(text) == DatasetId("omar", "mains")


@pytest.mark.parametrize("text", ["", "mains", "a/b/c", "../mains", "omar/.."])
def test_parse_invalid_dataset_id(text):
    with pytest.raises(ValueError, match="Dataset invalide"):
        DatasetId.parse(text)


def test_parse_invalid_version():
    with pytest.raises(ValueError, match="Version invalide"):
        DatasetId.parse("omar/mains", 0)


def test_extracts_images_and_annotations(tmp_path):
    images = [make_image("a.jpg"), make_image("a.jpg", "val")]
    target = extract_dataset(
        make_platform(), make_http(images), DatasetId("omar", "mains"), tmp_path
    )

    assert target == tmp_path / "omar" / "mains" / "latest"
    assert (target / "images/train/a.jpg").read_bytes() == b"image"
    assert (target / "images/val/a.jpg").exists()
    saved = (target / "annotations.ndjson").read_text(encoding="utf-8")
    assert parse_export(saved).images[0]["annotations"] == images[0]["annotations"]
    assert "signature" not in saved


def test_requests_the_chosen_version(tmp_path):
    calls = []
    dataset = DatasetId("omar", "mains", 3)
    target = extract_dataset(make_platform(calls), make_http([]), dataset, tmp_path)

    assert calls[0].url.path == "/v1/datasets/omar/mains/export"
    assert calls[0].url.params["v"] == "3"
    assert calls[0].headers["Authorization"] == "Bearer cle-de-test"
    assert target.name == "v3"


def test_resumes_after_a_failure(tmp_path):
    images = [make_image("a.jpg"), make_image("b.jpg")]
    dataset = DatasetId("omar", "mains")
    with pytest.raises(RuntimeError, match="1 images"):
        extract_dataset(make_platform(), make_http(images, broken={"b.jpg"}), dataset, tmp_path)
    assert not (tmp_path / dataset.folder / "annotations.ndjson").exists()

    calls = []
    extract_dataset(make_platform(), make_http(images, calls=calls), dataset, tmp_path)
    assert calls == ["b.jpg"]


def test_refuses_duplicate_images(tmp_path):
    http = make_http([make_image("a.jpg"), make_image("A.jpg")])
    with pytest.raises(ValueError, match="même nom"):
        extract_dataset(make_platform(), http, DatasetId("omar", "mains"), tmp_path)


@pytest.mark.parametrize("file", ["", "..", "../a.jpg", "C:\\a.jpg", "x\\a.jpg"])
def test_refuses_unsafe_file_names(file):
    with pytest.raises(ValueError, match="Nom de fichier invalide"):
        image_path({"file": file, "split": "train"})


def test_split_is_optional_but_checked():
    assert image_path({"file": "a.jpg"}).parts == ("images", "unsplit", "a.jpg")
    with pytest.raises(ValueError, match="Split inconnu"):
        image_path({"file": "a.jpg", "split": "../autre"})


@pytest.mark.parametrize("text", ["", '{"type": "image"}'])
def test_refuses_export_without_header(text):
    with pytest.raises(ValueError, match="Export invalide"):
        parse_export(text)


def test_arguments_override_settings(tmp_path):
    settings = Settings("omar/mains", 1, tmp_path, None)
    assert parse_args(settings, []).dataset == "omar/mains"
    args = parse_args(settings, ["--dataset", "omar/autre", "--version", "2"])
    assert (args.dataset, args.version) == ("omar/autre", 2)


def test_dataset_is_required(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(Settings(None, None, tmp_path, None), [])


def test_api_key_is_hidden(tmp_path):
    assert "secret" not in repr(Settings(None, None, tmp_path, "secret"))


def test_main_reads_settings_and_reports_errors(monkeypatch, caplog):
    monkeypatch.setenv("SMART_DATASET", "identifiant-invalide")
    assert main([]) == 1
    assert "Dataset invalide" in caplog.text
