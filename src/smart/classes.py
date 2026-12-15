"""Classes du modèle, fixées par le sujet du projet."""

CLASS_NAMES: tuple[str, ...] = (
    "0_doigt",
    "1_doigt",
    "2_doigts",
    "3_doigts",
    "4_doigts",
    "5_doigts",
)
"""Noms des classes, dans l'ordre de leur identifiant YOLO."""


def fingers_for_class(class_id: int) -> int:
    """Donne le nombre de doigts levés correspondant à une classe.

    Args:
        class_id: Identifiant YOLO de la classe, entre 0 et 5.

    Returns:
        Le nombre de doigts levés.

    Raises:
        ValueError: Si l'identifiant ne correspond à aucune classe.
    """
    if not 0 <= class_id < len(CLASS_NAMES):
        raise ValueError(f"Classe inconnue : {class_id}")
    return class_id
