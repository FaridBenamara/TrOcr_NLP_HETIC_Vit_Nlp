"""Évaluation relative : CER entre versions successives (sans vérité terrain).

Les manuscrits BnF (Gallica) n'ont pas de vérité terrain alignée : impossible de
calculer un CER absolu. On mesure donc l'**apport de chaque étape** en comparant
les versions d'une même transcription entre elles (brut HTR → +normalisation →
+correction lexique…), à la manière de l'outil *Evaluation-HTR*. On obtient une
courbe d'évolution qui objective chaque brique du pipeline.
"""

from __future__ import annotations

from typing import Sequence

from ..htr.metrics import cer


def cer_entre_versions(version_a: Sequence[str], version_b: Sequence[str]) -> float:
    """CER global (micro-moyenne) entre deux versions alignées ligne à ligne.

    Args:
        version_a: Lignes de la version A (référence de comparaison).
        version_b: Lignes de la version B.

    Returns:
        CER de B par rapport à A (distance de caractères moyenne).
    """
    return cer(list(version_a), list(version_b))


def courbe_evolution(versions: list[tuple[str, Sequence[str]]]) -> list[dict[str, float | str]]:
    """Trace l'évolution du CER étape par étape à partir d'une liste de versions.

    Args:
        versions: Liste ordonnée ``[(nom, lignes), ...]`` : la 1re est le point de
            départ (« brut »), les suivantes les étapes cumulées du pipeline.

    Returns:
        Liste de dicts ``{"version", "cer_vs_brut", "cer_vs_precedent"}`` — le
        « delta » vs l'étape précédente mesure l'apport propre de chaque étape.

    Example:
        >>> v = [("brut", ["abc"]), ("norm", ["abd"]), ("corr", ["abd"])]
        >>> courbe_evolution(v)[2]["cer_vs_precedent"]
        0.0
    """
    if not versions:
        return []
    _, brut = versions[0]
    sortie: list[dict[str, float | str]] = []
    precedent = brut
    for i, (nom, lignes) in enumerate(versions):
        sortie.append({
            "version": nom,
            "cer_vs_brut": 0.0 if i == 0 else cer_entre_versions(brut, lignes),
            "cer_vs_precedent": 0.0 if i == 0 else cer_entre_versions(precedent, lignes),
        })
        precedent = lignes
    return sortie
