import json

import pytest
from PIL import Image

from smart.classes import CLASS_NAMES
from smart.extraction.ndjson import DatasetExport, image_path, write_annotations
from smart.validation.__main__ import main
from smart.validation.images import source_name
from smart.validation.validate import validate_dataset

ALL_CLASSES = [[class_id, 0.5, 0.5, 0.2, 0.2] for class_id in range(6)]


def make_image(file, split="train", boxes=ALL_CLASSES):
    return {
        "type": "image",
        "file": file,
        "width": 32,
        "height": 32,
        "split": split,
        "annotations": {"boxes": boxes},
    }


@pytest.fixture
def make_dataset(tmp_path):
    """Crée un dataset sur le disque, avec une couleur différente par image."""

    def make(images, names=CLASS_NAMES, folder="raw"):
        root = tmp_path / folder
        for index, image in enumerate(images):
            path = root / image_path(image)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (index * 40, 0, 0)).save(path)
        root.mkdir(parents=True, exist_ok=True)
        header = {"type": "dataset", "class_names": {str(i): n for i, n in enumerate(names)}}
        write_annotations(DatasetExport(header, images), root / "annotations.ndjson")
        return root

    return make


def test_accepts_a_clean_dataset(make_dataset):
    images = [make_image("a.jpg"), make_image("b.jpg", "val"), make_image("c.jpg", "test")]
    report = validate_dataset(make_dataset(images))
    assert report.is_valid
    assert not report.warnings
    assert report.images == {"train": 1, "val": 1, "test": 1}
    assert report.boxes["train"]["3_doigts"] == 1


@pytest.mark.parametrize(
    ("box", "problem"),
    [
        ([6, 0.5, 0.5, 0.2, 0.2], "classes inconnues"),
        ([-1, 0.5, 0.5, 0.2, 0.2], "classes inconnues"),
        ([0, 0.5, 0.5, 0, 0.2], "boxes sans surface"),
        ([0, 0.95, 0.5, 0.2, 0.2], "boxes hors de l'image"),
        ([0, 0.5, 0.05, 0.2, 0.2], "boxes hors de l'image"),
        ([0, 0.5, 0.5], "boxes mal formées"),
    ],
)
def test_refuses_invalid_boxes(make_dataset, box, problem):
    report = validate_dataset(make_dataset([make_image("a.jpg", boxes=[*ALL_CLASSES, box])]))
    assert report.errors == {problem: ["a.jpg"]}


def test_accepts_a_box_on_the_edge(make_dataset):
    boxes = [*ALL_CLASSES, [0, 0.1, 0.9, 0.2, 0.2]]
    assert validate_dataset(make_dataset([make_image("a.jpg", boxes=boxes)])).is_valid


def test_warns_without_refusing(make_dataset):
    images = [
        make_image("a.jpg"),
        make_image("vide.jpg", boxes=[]),
        make_image("double.jpg", boxes=[ALL_CLASSES[0]] * 2),
        make_image("minuscule.jpg", boxes=[[1, 0.5, 0.5, 0.01, 0.01]]),
    ]
    report = validate_dataset(make_dataset(images))
    assert report.is_valid
    assert report.warnings == {
        "images sans box": ["vide.jpg"],
        "boxes en double": ["double.jpg"],
        "boxes minuscules": ["minuscule.jpg"],
    }


def test_reports_rare_and_missing_classes(make_dataset):
    boxes = [*ALL_CLASSES[:5], *([0, 0.5, 0.5, 0.2, 0.1 + i / 100] for i in range(4))]
    report = validate_dataset(make_dataset([make_image("a.jpg", boxes=boxes)]))
    assert report.errors == {"classes absentes d'un split": ["train : 5_doigts"]}
    assert len(report.warnings["classes rares"]) == 4


def test_checks_class_names(make_dataset):
    images = [make_image("a.jpg")]
    renamed = validate_dataset(make_dataset(images, ["fist", *CLASS_NAMES[1:]]))
    assert renamed.is_valid
    assert renamed.warnings == {"noms de classes à remplacer": ["fist -> 0_doigt"]}
    missing = validate_dataset(make_dataset(images, CLASS_NAMES[:5], "autre"))
    assert "classes différentes de 0 à 5" in missing.errors


def test_reports_broken_images(make_dataset):
    names = ("a.jpg", "absente.jpg", "cassee.jpg", "taille.jpg")
    root = make_dataset([make_image(name) for name in names])
    folder = root / "images" / "train"
    (folder / "absente.jpg").unlink()
    (folder / "cassee.jpg").write_bytes((folder / "cassee.jpg").read_bytes()[:200])
    Image.new("RGB", (16, 16), "blue").save(folder / "taille.jpg")
    report = validate_dataset(root)
    assert report.errors == {
        "images manquantes": ["absente.jpg"],
        "images illisibles": ["cassee.jpg"],
    }
    assert report.warnings == {"tailles d'image inattendues": ["taille.jpg"]}


def test_detects_variants_of_a_photo_across_splits(make_dataset):
    images = [make_image("main_jpg.rf.aa1.jpg"), make_image("main_jpg.rf.bb2.jpg")]
    report = validate_dataset(make_dataset(images))
    assert report.is_valid
    assert (report.images["train"], report.sources["train"]) == (2, 1)

    images[1]["split"] = "test"
    report = validate_dataset(make_dataset(images, folder="fuite"))
    assert list(report.errors) == ["photos présentes dans plusieurs splits"]


def test_detects_identical_images_across_splits(make_dataset):
    root = make_dataset([make_image("a.jpg"), make_image("b.jpg", "test")])
    (root / "images/test/b.jpg").write_bytes((root / "images/train/a.jpg").read_bytes())
    assert list(validate_dataset(root).errors) == ["images identiques dans plusieurs splits"]


def test_source_name_keeps_ordinary_names():
    assert source_name("photo.jpg") == "photo.jpg"


def test_refuses_an_empty_dataset(make_dataset):
    assert "dataset vide" in validate_dataset(make_dataset([])).errors


@pytest.mark.parametrize(("boxes", "code"), [(ALL_CLASSES, 0), ([[9, 0.5, 0.5, 0.1, 0.1]], 1)])
def test_main_saves_the_report(make_dataset, tmp_path, boxes, code):
    make_dataset([make_image("a.jpg", boxes=boxes)], folder="raw/omar/mains/v1")
    argv = ["--dataset", "omar/mains", "--version", "1", "--data-dir", str(tmp_path)]
    assert main(argv) == code
    report = tmp_path / "reports/omar/mains/v1/validation.json"
    assert json.loads(report.read_text(encoding="utf-8"))["valid"] is (code == 0)


def test_main_requires_the_extraction(tmp_path, caplog):
    argv = ["--dataset", "omar/mains", "--data-dir", str(tmp_path)]
    assert main(argv) == 1
    assert "lancer d'abord l'extraction" in caplog.text
