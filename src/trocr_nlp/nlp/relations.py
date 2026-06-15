"""Extraction de relations par règles lexico-syntaxiques.

Plutôt que du prompting LLM coûteux, on applique des règles simples sur les
séquences d'entités NER (brief NLP §4) : un **verbe déclencheur** entre deux
entités produit un triplet ``(sujet, relation, objet)``. Suffit à prouver le
concept et reste entièrement défendable.
"""

from __future__ import annotations

from typing import Any, Sequence

# Verbes déclencheurs (formes médiévales) -> relation normalisée.
VERBES_RELATIONS: dict[str, str] = {
    "prist": "PREND", "prent": "PREND", "prendre": "PREND",
    "dist": "DIT", "dit": "DIT", "distrent": "DIT",
    "ala": "VA_A", "vint": "VIENT_DE", "ala": "VA_A", "vindrent": "VIENT_DE",
    "tint": "TIENT", "tenoit": "TIENT",
    "espousa": "EPOUSE", "engendra": "ENGENDRE", "occist": "TUE",
    "regna": "REGNE_SUR", "conquist": "CONQUIERT", "assist": "ASSIEGE",
    "fu": "EST", "estoit": "EST", "fils": "FILS_DE", "filz": "FILS_DE",
}


def extraire_relations(
    tokens: Sequence[str],
    entites: Sequence[dict[str, Any]],
    verbes: dict[str, str] | None = None,
    fenetre: int = 6,
) -> list[dict[str, Any]]:
    """Extrait des triplets (sujet, relation, objet) entre entités proches.

    Pour chaque paire d'entités (e1 avant e2) séparées d'au plus ``fenetre``
    tokens, si un **verbe déclencheur** apparaît entre les deux, on émet un
    triplet. Le type de relation vient de la table ``verbes``.

    Args:
        tokens: Tokens de la ligne/segment (mêmes indices que ``entites``).
        entites: Entités ``{"texte","type","debut","fin"}`` (issues de la NER).
        verbes: Table verbe -> relation (défaut :data:`VERBES_RELATIONS`).
        fenetre: Distance maximale (en tokens) entre la fin de e1 et le début de e2.

    Returns:
        Liste de dicts ``{"sujet","sujet_type","relation","objet","objet_type","verbe"}``.

    Example:
        >>> toks = "Artus prist Logres".split()
        >>> ents = [{"texte":"Artus","type":"PER","debut":0,"fin":1},
        ...         {"texte":"Logres","type":"LOC","debut":2,"fin":3}]
        >>> extraire_relations(toks, ents)[0]["relation"]
        'PREND'
    """
    verbes = verbes or VERBES_RELATIONS
    # Tolérance à la normalisation CER (u/v, i/j) : on compare des formes repliées
    # des deux côtés, pour que « uint » (vint normalisé) matche encore.
    def _replier(mot: str) -> str:
        return mot.replace("v", "u").replace("j", "i").lower()

    verbes_replies = {_replier(k): v for k, v in verbes.items()}
    tokens_bas = [_replier(t.strip(".,;:!?()")) for t in tokens]
    relations: list[dict[str, Any]] = []

    for a in range(len(entites)):
        for b in range(len(entites)):
            e1, e2 = entites[a], entites[b]
            if e1["fin"] > e2["debut"]:
                continue
            if e2["debut"] - e1["fin"] > fenetre:
                continue
            for k in range(e1["fin"], e2["debut"]):
                if tokens_bas[k] in verbes_replies:
                    relations.append({
                        "sujet": e1["texte"], "sujet_type": e1["type"],
                        "relation": verbes_replies[tokens_bas[k]],
                        "objet": e2["texte"], "objet_type": e2["type"],
                        "verbe": tokens_bas[k],
                    })
                    break
    return relations
