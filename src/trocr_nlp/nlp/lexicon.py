"""Lexique du corpus et génération de candidats par distance d'édition.

Le lexique est un dictionnaire ``forme -> fréquence`` construit sur les
transcriptions (après normalisation NFC). Il sert :
    - à repérer les mots **non attestés** (suspects) ;
    - à proposer des **candidats** proches pour la correction.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable

import editdistance

_PONCT = re.compile(r"^\W+|\W+$", re.UNICODE)


def forme_canonique(mot: str) -> str:
    """Forme de comparaison d'un mot : NFC, minuscules, ponctuation de bord ôtée.

    Args:
        mot: Token brut.

    Returns:
        Cœur du mot en minuscules (chaîne vide si le token est purement ponctuation).
    """
    mot = unicodedata.normalize("NFC", mot).lower()
    return _PONCT.sub("", mot)


def construire_lexique(textes: Iterable[str], freq_min: int = 1) -> Counter:
    """Construit un lexique ``forme -> fréquence`` à partir de transcriptions.

    Args:
        textes: Itérable de lignes de texte.
        freq_min: Fréquence minimale pour conserver une forme.

    Returns:
        ``Counter`` des formes canoniques (>= freq_min).

    Example:
        >>> lex = construire_lexique(["li rois", "li rois est"])
        >>> lex["rois"]
        2
    """
    compte: Counter = Counter()
    for ligne in textes:
        for token in ligne.split():
            forme = forme_canonique(token)
            if forme:
                compte[forme] += 1
    if freq_min > 1:
        compte = Counter({f: c for f, c in compte.items() if c >= freq_min})
    return compte


def est_connu(mot: str, lexique: Counter | set[str]) -> bool:
    """Indique si un mot (sous sa forme canonique) est attesté dans le lexique."""
    return forme_canonique(mot) in lexique


def candidats(
    mot: str,
    lexique: Counter | set[str],
    distance_max: int = 2,
    k: int = 5,
) -> list[str]:
    """Retourne les meilleurs candidats du lexique proches du mot.

    Classement : distance d'édition croissante, puis fréquence décroissante.
    Un filtre sur la longueur (|Δlongueur| <= distance_max) évite de scanner
    tout le lexique pour rien.

    Args:
        mot: Mot suspect (non attesté).
        lexique: Lexique (Counter avec fréquences, ou set).
        distance_max: Distance de Levenshtein maximale acceptée.
        k: Nombre maximal de candidats renvoyés.

    Returns:
        Liste d'au plus ``k`` formes candidates, triées de la meilleure à la moins bonne.
    """
    cible = forme_canonique(mot)
    if not cible:
        return []
    freqs = lexique if isinstance(lexique, Counter) else Counter(dict.fromkeys(lexique, 1))
    trouves: list[tuple[int, int, str]] = []
    for forme, freq in freqs.items():
        if abs(len(forme) - len(cible)) > distance_max:
            continue
        d = editdistance.eval(cible, forme)
        if d <= distance_max and d > 0:
            trouves.append((d, -freq, forme))
    trouves.sort()
    return [forme for _, _, forme in trouves[:k]]


def sauver_lexique(lexique: Counter, chemin: str | Path) -> Path:
    """Sérialise le lexique en JSON (``forme -> fréquence``)."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(dict(lexique), ensure_ascii=False, indent=2), encoding="utf-8")
    return chemin


def charger_lexique(chemin: str | Path) -> Counter:
    """Recharge un lexique JSON en ``Counter``."""
    return Counter(json.loads(Path(chemin).read_text(encoding="utf-8")))
