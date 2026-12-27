import json
import os
from collections import Counter

import pytest
import yaml

from smart.classes import CLASS_NAMES
from smart.extraction.ndjson import DatasetExport, image_path, write_annotations
from smart.preparation import yolo
from smart.preparation.__main__ import main
from smart.preparation.prepare import prepare_dataset
from smart.preparation.splits import generate_splits, has_splits

BOX = [2, 0.5, 0.25, 0.2, 0.1]


def make_image(file, split=None, boxes=(BOX,)):
    image = {"type": "image", "file": file, "annotations": {"boxes": list(boxes)}}
    return image | ({"split": split} if split else {})


THREE_SPLITS = [
    make_image("a.jpg", "train"),
    make_image("b.jpg", "val"),
    make_image("c.jpg", "test"),
]


def make_raw(root, images):
    for image in images:
        path = root / image_path(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(image["file"].encode())
    header = {"type": "dataset", "class_names": {"0": "fist"}}
    write_annotations(DatasetExport(header, images), root / "annotations.ndjson")
    return root


def test_writes_the_yolo_format(tmp_path):
    images = [
        *THREE_SPLITS,
        make_image("vide.jpg", "train", []),
        make_image("d.x.jpg", "val", [BOX] * 2),
    ]
    config = prepare_dataset(make_raw(tmp_path / "raw", images), tmp_path / "out", 42)

    root = config.parent
    assert (root / "images/train/a.jpg").read_bytes() == b"a.jpg"
    assert (root / "labels/train/a.txt").read_text() == "2 0.5 0.25 0.2 0.1\n"
    assert (root / "labels/train/vide.txt").read_text() == ""
    assert (root / "labels/val/d.x.txt").read_text().count("\n") == 1
    assert yaml.safe_load(config.read_text(encoding="utf-8")) == {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    assert json.loads((root / "preparation.json").read_text()) == {
        "splits": "datalake",
        "seed": None,
        "images": {"train": 2, "val": 2, "test": 1},
    }


def test_generates_missing_splits(tmp_path):
    raw = make_raw(tmp_path / "raw", [make_image(f"{i}.jpg") for i in range(10)])
    root = prepare_dataset(raw, tmp_path / "out", 7).parent
    metadata = json.loads((root / "preparation.json").read_text())
    assert metadata == {
        "splits": "generated",
        "seed": 7,
        "images": {"train": 6, "val": 2, "test": 2},
    }
    assert len(list((root / "images/train").iterdir())) == 6


def test_recreates_the_folder(tmp_path):
    raw = make_raw(tmp_path / "raw", THREE_SPLITS)
    root = prepare_dataset(raw, tmp_path / "out", 42).parent
    (root / "images/train/ancienne.jpg").write_bytes(b"")
    prepare_dataset(raw, tmp_path / "out", 42)
    assert [path.name for path in (root / "images/train").iterdir()] == ["a.jpg"]
    assert (raw / "images/train/a.jpg").read_bytes() == b"a.jpg"


def test_copies_when_links_are_impossible(tmp_path, monkeypatch):
    def refuse(*_):
        raise OSError

    monkeypatch.setattr(os, "link", refuse)
    (tmp_path / "a").write_bytes(b"image")
    yolo.link_image(tmp_path / "a", tmp_path / "b")
    assert (tmp_path / "b").read_bytes() == b"image"


@pytest.mark.parametrize(
    ("images", "problem"),
    [
        (THREE_SPLITS[:2], "splits sans image : test"),
        ([*THREE_SPLITS, make_image("a.png", "train")], "même nom"),
        ([*THREE_SPLITS, make_image("d.jpg")], "pas de split"),
    ],
)
def test_refuses_unusable_splits(tmp_path, images, problem):
    with pytest.raises(ValueError, match=problem):
        prepare_dataset(make_raw(tmp_path / "raw", images), tmp_path / "out", 42)
    assert not (tmp_path / "out").exists()


def test_generated_splits_are_reproducible():
    files = [f"{i}.jpg" for i in range(100)]
    splits = generate_splits(files, 1)
    assert Counter(splits) == {"train": 60, "val": 20, "test": 20}
    assert generate_splits(files[::-1], 1) == splits[::-1]
    assert generate_splits(files, 2) != splits


def test_generated_splits_keep_variants_together():
    files = [f"{i}_jpg.rf.{variant}.jpg" for i in range(20) for variant in "abc"]
    splits = generate_splits(files, 1)
    assert all(len(set(splits[i : i + 3])) == 1 for i in range(0, 60, 3))


def test_has_splits():
    assert has_splits(THREE_SPLITS)
    assert not has_splits([make_image("a.jpg")])


def run_main(tmp_path):
    return main(["--dataset", "omar/mains", "--version", "1", "--data-dir", str(tmp_path)])


def test_main_requires_an_up_to_date_validation(tmp_path, caplog):
    assert run_main(tmp_path) == 1
    assert "lancer d'abord l'extraction" in caplog.text

    raw = make_raw(tmp_path / "raw/omar/mains/v1", THREE_SPLITS)
    assert run_main(tmp_path) == 1
    assert "lancer d'abord la validation" in caplog.text

    report = tmp_path / "reports/omar/mains/v1/validation.json"
    report.parent.mkdir(parents=True)
    report.write_text('{"valid": false}')
    assert run_main(tmp_path) == 1
    assert "dataset refusé" in caplog.text

    report.write_text('{"valid": true}')
    assert run_main(tmp_path) == 0
    assert (tmp_path / "processed/omar/mains/v1/config.yaml").exists()

    os.utime(raw / "annotations.ndjson", (2**32, 2**32))
    assert run_main(tmp_path) == 1
    assert "la relancer" in caplog.text
