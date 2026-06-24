"""Annotation morpho-syntaxique (POS) et lemmatisation avec stanza.

On utilise stanza avec le modèle **``frm``** (moyen français) ; alternative :
``pie-extended`` (medieval-fr). L'exécution est rapide (quelques secondes/page),
donc réalisable sur un sous-ensemble du corpus.
"""

from __future__ import annotations

from typing import Any


def charger_pipeline(langue: str = "fro", processors: str = "tokenize,pos,lemma"):
    """Charge un pipeline stanza (télécharge le modèle au 1er appel).

    Args:
        langue: Code langue stanza. Défaut ``fro`` (ancien français, treebank SRCMF —
            testé et adapté au corpus) ; alternatives ``frm`` (moyen français) ou ``fr``.
        processors: Processeurs souhaités. Si la lemmatisation n'est pas disponible pour
            la langue, on retombe automatiquement sur ``tokenize,pos``.

    Returns:
        Un ``stanza.Pipeline`` prêt à l'emploi (POS + lemmes quand disponibles).

    Raises:
        ImportError: Si ``stanza`` n'est pas installé.
        RuntimeError: Si aucun pipeline POS n'a pu être construit pour la langue.
    """
    try:
        import stanza
    except ImportError as exc:  # pragma: no cover
        raise ImportError("charger_pipeline nécessite 'stanza' (pip install stanza).") from exc

    for procs in (processors, "tokenize,pos"):
        try:
            stanza.download(langue, processors=procs, verbose=False)
            return stanza.Pipeline(lang=langue, processors=procs, verbose=False, download_method=None)
        except Exception:
            continue
    raise RuntimeError(f"stanza : impossible de charger un pipeline POS pour la langue '{langue}'.")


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
