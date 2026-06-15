"""Normalisation déterministe des transcriptions (règles d'abord, IA ensuite).

Deux familles **distinctes** de règles, à ne pas confondre :

1. Normalisation « pour le CER » (:func:`normaliser_cer`) — fusionne des
   distinctions graphiques non significatives (Unicode NFC, u/v, i/j, s long,
   espaces). À appliquer des DEUX côtés (hypothèse et référence) : fait baisser
   le CER de façon légitime sans tricher.

2. Développement des abréviations (:func:`developper_abreviations`) — résout les
   signes médiévaux (⁊ → et, tilde nasal, table q̃ → que…) pour la lisibilité.
   Produit un texte qui s'écarte d'une transcription diplomatique : à NE PAS
   utiliser pour le CER contre une référence diplomatique.

Chaque règle est documentée dans ``CONVENTIONS_NLP.md`` avec son impact chiffré.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

_ESPACES = re.compile(r"\s+")


# ── Briques élémentaires (normalisation CER) ────────────────────────────────

def en_nfc(texte: str) -> str:
    """Normalisation Unicode NFC (composition canonique)."""
    return unicodedata.normalize("NFC", texte)


def fusion_uv(texte: str) -> str:
    """Fusionne u/v (interchangeables en graphie médiévale) vers ``u``."""
    return texte.replace("v", "u").replace("V", "U")


def fusion_ij(texte: str) -> str:
    """Fusionne i/j vers ``i``."""
    return texte.replace("j", "i").replace("J", "I")


def fusion_s_long(texte: str) -> str:
    """s long ``ſ`` (U+017F) vers ``s``."""
    return texte.replace("ſ", "s")


def reduire_espaces(texte: str) -> str:
    """Réduit les espaces multiples à un seul et retire les espaces de bord."""
    return _ESPACES.sub(" ", texte).strip()


# Ordre canonique des étapes CER (pour tracer la courbe du CER étape par étape).
ETAPES_CER: list[tuple[str, Callable[[str], str]]] = [
    ("NFC", en_nfc),
    ("u/v", fusion_uv),
    ("i/j", fusion_ij),
    ("s_long", fusion_s_long),
    ("espaces", reduire_espaces),
]


def normaliser_cer(texte: str) -> str:
    """Applique toutes les règles de normalisation CER, dans l'ordre canonique.

    Args:
        texte: Texte brut d'une ligne.

    Returns:
        Texte normalisé (à appliquer symétriquement hypothèse/référence).

    Example:
        >>> normaliser_cer("Vie  iuſtice")
        'Uie iustice'
    """
    for _, regle in ETAPES_CER:
        texte = regle(texte)
    return texte


def normaliser_cumulatif(texte: str) -> list[tuple[str, str]]:
    """Retourne le texte après chaque étape cumulée (pour la courbe CER).

    Args:
        texte: Texte brut.

    Returns:
        Liste ``[("brut", txt), ("+NFC", txt), ("+u/v", txt), ...]``.
    """
    sortie = [("brut", texte)]
    courant = texte
    for nom, regle in ETAPES_CER:
        courant = regle(courant)
        sortie.append((f"+{nom}", courant))
    return sortie


# ── Développement des abréviations (lisibilité, PAS pour le CER) ─────────────

# Table adaptée au moyen/vieux français (à enrichir selon le corpus, cf. EDA).
TABLE_ABREVIATIONS: dict[str, str] = {
    "⁊": "et",       # et tironien (U+204A)
    "ꝓ": "pro",      # p avec crochet
    "ꝑ": "per",      # p barré
    "ꝗ": "qui",      # q barré
    "ꝙ": "qui",
    "ẜ": "ser",      # s long barré
    "&": "et",
}

# Abréviations « lettre + tilde » fréquentes (résolution contextuelle simple).
_ABREV_TILDE: list[tuple[re.Pattern, str]] = [
    (re.compile(r"q̃"), "que"),     # q + tilde -> que
    (re.compile(r"ꝑ̃"), "per"),
]


def developper_abreviations(
    texte: str,
    table: dict[str, str] | None = None,
) -> str:
    """Développe les abréviations médiévales (lisibilité — pas pour le CER).

    Étapes : signes de la table, abréviations « lettre + tilde » fréquentes,
    puis tilde nasal vocalique combinant (``ã`` -> ``an``, etc.).

    Args:
        texte: Texte source.
        table: Table de substitution (défaut :data:`TABLE_ABREVIATIONS`).

    Returns:
        Texte avec abréviations développées.

    Example:
        >>> developper_abreviations("il ⁊ ela")
        'il et ela'
    """
    table = table or TABLE_ABREVIATIONS
    texte = unicodedata.normalize("NFC", texte)
    for motif, plein in _ABREV_TILDE:
        texte = motif.sub(plein, texte)
    for abbr, plein in table.items():
        texte = texte.replace(abbr, plein)
    # Tilde nasal combinant (U+0303) : voyelle + ̃ -> voyelle + n
    texte = unicodedata.normalize("NFD", texte)
    texte = re.sub(r"([aeiouAEIOU])̃", r"\1n", texte)
    return unicodedata.normalize("NFC", texte)


def compter_abreviations_residuelles(texte: str) -> int:
    """Compte les marques d'abréviation résiduelles (diagnostic EDA).

    Args:
        texte: Texte à analyser.

    Returns:
        Nombre de signes d'abréviation de la table + marques combinantes
        (tilde nasal, lettres en exposant) encore présents.
    """
    n = sum(texte.count(a) for a in TABLE_ABREVIATIONS)
    nfd = unicodedata.normalize("NFD", texte)
    n += len(re.findall(r"[̃ͣ-ͯ]", nfd))  # tilde + abrév. en exposant
    return n
