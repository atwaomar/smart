import pytest

from smart.classes import CLASS_NAMES, fingers_for_class


def test_six_classes_in_order():
    assert CLASS_NAMES == (
        "0_doigt",
        "1_doigt",
        "2_doigts",
        "3_doigts",
        "4_doigts",
        "5_doigts",
    )


@pytest.mark.parametrize("class_id", range(6))
def test_fingers_for_class(class_id):
    assert fingers_for_class(class_id) == class_id


@pytest.mark.parametrize("class_id", [-1, 6])
def test_fingers_for_unknown_class(class_id):
    with pytest.raises(ValueError):
        fingers_for_class(class_id)
