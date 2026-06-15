"""Annotation morpho-syntaxique (POS) et lemmatisation avec stanza.

On utilise stanza avec le modèle **``frm``** (moyen français) ; alternative :
``pie-extended`` (medieval-fr). L'exécution est rapide (quelques secondes/page),
donc réalisable sur un sous-ensemble du corpus.
"""

from __future__ import annotations

from typing import Any


def charger_pipeline(langue: str = "frm", processors: str = "tokenize,pos,lemma"):
    """Charge un pipeline stanza (télécharge le modèle au 1er appel).

    Args:
        langue: Code langue stanza (``frm`` = moyen français).
        processors: Chaîne des processeurs stanza.

    Returns:
        Un ``stanza.Pipeline`` prêt à l'emploi.

    Raises:
        ImportError: Si ``stanza`` n'est pas installé.
    """
    try:
        import stanza
    except ImportError as exc:  # pragma: no cover
        raise ImportError("charger_pipeline nécessite 'stanza' (pip install stanza).") from exc
    try:
        return stanza.Pipeline(lang=langue, processors=processors, verbose=False)
    except Exception:  # modèle non téléchargé
        stanza.download(langue, processors=processors, verbose=False)
        return stanza.Pipeline(lang=langue, processors=processors, verbose=False)


def analyser(texte: str, pipeline) -> list[dict[str, Any]]:
    """Analyse un texte : renvoie tokens avec POS (upos) et lemme.

    Args:
        texte: Texte à analyser.
        pipeline: Pipeline stanza (cf. :func:`charger_pipeline`).

    Returns:
        Liste de dicts ``{"texte", "upos", "lemme"}`` dans l'ordre du texte.

    Example:
        >>> pipe = charger_pipeline("frm")            # doctest: +SKIP
        >>> analyser("li rois est mort", pipe)        # doctest: +SKIP
        [{'texte': 'li', 'upos': 'DET', 'lemme': 'le'}, ...]
    """
    doc = pipeline(texte)
    sortie: list[dict[str, Any]] = []
    for phrase in doc.sentences:
        for mot in phrase.words:
            sortie.append({
                "texte": mot.text,
                "upos": mot.upos,
                "lemme": mot.lemma,
            })
    return sortie
