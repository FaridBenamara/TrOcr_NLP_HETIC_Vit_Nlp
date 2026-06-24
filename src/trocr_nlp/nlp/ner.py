"""Reconnaissance d'entités nommées — schéma BIO, alignement -100, repli gazetteer.

Schéma : PER, LOC, DATE, ORG, TITLE (titres de dignité fréquents dans les textes
médiévaux : roi, conte, evesque…). Deux modes :

- **Gazetteer + règles** (:func:`annoter_bio`) — sans modèle entraîné, tourne
  partout : valide l'intégralité du pipeline (le F1 sera modeste, c'est attendu
  et documenté).
- **CamemBERT médiéval** (:func:`predire_transformers`) — modèle fine-tuné,
  optionnel. L'alignement des labels sur les sous-tokens (``-100`` pour les
  word-pieces de continuation) est le point critique montré par
  :func:`aligner_labels_sous_tokens`.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

TYPES = ["PER", "LOC", "DATE", "ORG", "TITLE"]
SCHEMA_BIO = ["O"] + [f"{p}-{t}" for t in TYPES for p in ("B", "I")]

# Titres de dignité (déclencheurs TITLE), formes médiévales incluses.
TITRES = {
    "roi", "roy", "rois", "roys", "royne", "reine", "conte", "comte", "duc", "dux",
    "duchesse", "sire", "dame", "empereur", "emperiere", "evesque", "eveque",
    "abbe", "abbesse", "pape", "chevalier", "seigneur", "baron", "prince", "princesse",
}

# Déclencheurs de dates : années, chiffres romains, mois.
_ROMAIN = r"\b[ivxlcdmIVXLCDM]{1,7}\b"
_ANNEE = r"\b1[0-5]\d{2}\b"
_MOIS = (r"\b(?:ianvier|feurier|mars|auril|mai|juing|juignet|aoust|septembre|"
         r"octobre|nouembre|decembre|janvier|février|avril|juin|juillet)\b")
_DATE = re.compile(f"(?:{_ANNEE}|{_MOIS})", re.IGNORECASE)


def annoter_bio(
    texte: str,
    gazetteer: dict[str, set[str]] | None = None,
) -> list[tuple[str, str]]:
    """Annote un texte en BIO par gazetteer + règles (sans modèle entraîné).

    Args:
        texte: Texte de la ligne (idéalement déjà normalisé).
        gazetteer: Dict ``type -> ensemble de formes`` (PER, LOC, ORG…). Optionnel.

    Returns:
        Liste ``[(token, étiquette_BIO), ...]``.

    Example:
        >>> annoter_bio("li roi Artus", {"PER": {"artus"}})
        [('li', 'O'), ('roi', 'B-TITLE'), ('Artus', 'B-PER')]
    """
    gazetteer = gazetteer or {}
    tokens = texte.split()
    tags = ["O"] * len(tokens)
    index = {t: {f.lower() for f in formes} for t, formes in gazetteer.items()}

    for i, tok in enumerate(tokens):
        coeur = re.sub(r"^\W+|\W+$", "", tok).lower()
        if not coeur:
            continue
        if coeur in TITRES:
            tags[i] = "B-TITLE"
            continue
        if _DATE.fullmatch(coeur) or re.fullmatch(_ANNEE, coeur):
            tags[i] = "B-DATE"
            continue
        for typ in TYPES:
            if coeur in index.get(typ, set()):
                tags[i] = f"B-{typ}"
                break
        else:
            # Majuscule interne (hors début) -> nom propre probable (PER par défaut).
            if i > 0 and tok[:1].isupper():
                tags[i] = "B-PER"
    return list(zip(tokens, tags))


def entites_depuis_bio(annotations: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    """Regroupe des annotations BIO en entités (spans).

    Args:
        annotations: Liste ``[(token, étiquette_BIO)]``.

    Returns:
        Liste de dicts ``{"texte", "type", "debut", "fin"}`` (indices de tokens).
    """
    entites: list[dict[str, Any]] = []
    courant: dict[str, Any] | None = None
    for i, (tok, tag) in enumerate(annotations):
        if tag.startswith("B-"):
            if courant:
                entites.append(courant)
            courant = {"texte": tok, "type": tag[2:], "debut": i, "fin": i + 1}
        elif tag.startswith("I-") and courant and courant["type"] == tag[2:]:
            courant["texte"] += " " + tok
            courant["fin"] = i + 1
        else:
            if courant:
                entites.append(courant)
                courant = None
    if courant:
        entites.append(courant)
    return entites


def aligner_labels_sous_tokens(
    labels_mots: Sequence[str],
    word_ids: Sequence[int | None],
    etiquette2id: dict[str, int] | None = None,
    ignore: int = -100,
) -> list[int | str]:
    """Aligne des labels au niveau mot sur les sous-tokens (word-pieces).

    Convention (brief NLP §5, « point critique ») : le premier sous-token d'un mot
    reçoit le label du mot ; les sous-tokens de **continuation** reçoivent
    ``-100`` (ignorés par la perte) ; les tokens spéciaux (``word_id`` None) aussi.

    Args:
        labels_mots: Labels BIO au niveau mot.
        word_ids: Sortie ``BatchEncoding.word_ids()`` du tokenizer rapide.
        etiquette2id: Table label -> entier (si None, on renvoie les labels bruts).
        ignore: Valeur d'ignorance (défaut -100).

    Returns:
        Liste alignée sur les sous-tokens (entiers si ``etiquette2id`` fourni).
    """
    aligne: list[int | str] = []
    precedent = None
    for wid in word_ids:
        if wid is None:
            aligne.append(ignore)
        elif wid != precedent:
            lab = labels_mots[wid]
            aligne.append(etiquette2id[lab] if etiquette2id else lab)
        else:
            aligne.append(ignore)
        precedent = wid
    return aligne


def evaluer(y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]]) -> dict[str, Any]:
    """Évalue des prédictions BIO avec seqeval (F1 micro + rapport par type).

    Args:
        y_true: Séquences de labels de référence (une par phrase).
        y_pred: Séquences de labels prédits (alignées).

    Returns:
        Dict ``{"f1", "rapport"}``.

    Raises:
        ImportError: Si ``seqeval`` n'est pas installé.
    """
    try:
        from seqeval.metrics import classification_report, f1_score
    except ImportError as exc:  # pragma: no cover
        raise ImportError("evaluer nécessite 'seqeval'.") from exc
    return {
        "f1": float(f1_score(y_true, y_pred)),
        "rapport": classification_report(y_true, y_pred, digits=3),
    }


def predire_transformers(texte: str, model, tokenizer) -> list[dict[str, Any]]:
    """Prédit les entités avec un modèle token-classification HuggingFace.

    Args:
        texte: Texte à annoter.
        model: Modèle ``AutoModelForTokenClassification`` chargé.
        tokenizer: Tokenizer rapide correspondant.

    Returns:
        Liste d'entités ``{"texte","type","debut","fin"}``.

    Raises:
        ImportError: Si torch n'est pas installé.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("predire_transformers nécessite torch.") from exc

    enc = tokenizer(texte.split(), is_split_into_words=True,
                    return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**{k: v for k, v in enc.items()}).logits
    preds = logits.argmax(-1)[0].tolist()
    id2label = model.config.id2label
    mots = texte.split()
    labels_mots = ["O"] * len(mots)
    precedent = None
    for pos, wid in enumerate(enc.word_ids()):
        if wid is not None and wid != precedent:
            labels_mots[wid] = id2label[preds[pos]]
        precedent = wid
    return entites_depuis_bio(list(zip(mots, labels_mots)))


# Correspondance des types d'un modèle médiéval (PERS…) vers notre schéma.
_CARTE_TYPES = {"PERS": "PER", "PER": "PER", "LOC": "LOC", "ORG": "ORG", "DATE": "DATE", "MISC": "MISC"}


def charger_ner_medieval(model_id: str = "magistermilitum/roberta-multilingual-medieval-ner"):
    """Charge un pipeline NER **médiéval pré-entraîné** (au-delà du gazetteer).

    Args:
        model_id: Modèle token-classification HuggingFace (défaut : NER médiéval
            multilingue de Magister Militum).

    Returns:
        Un pipeline ``transformers`` de token-classification (agrégation ``simple``).

    Raises:
        ImportError: Si transformers/torch/sentencepiece ne sont pas installés.
    """
    try:
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
    except ImportError as exc:  # pragma: no cover
        raise ImportError("charger_ner_medieval nécessite transformers, torch et sentencepiece.") from exc
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForTokenClassification.from_pretrained(model_id)
    return pipeline("token-classification", model=mdl, tokenizer=tok, aggregation_strategy="simple")


def predire_ner_hf(texte: str, ner_pipeline, seuil: float = 0.5) -> list[dict[str, Any]]:
    """Entités via un pipeline HF pré-entraîné, mappées vers notre schéma (PERS -> PER).

    Args:
        texte: Texte à annoter.
        ner_pipeline: Pipeline issu de :func:`charger_ner_medieval`.
        seuil: Score minimal pour conserver une entité.

    Returns:
        Liste d'entités ``{"texte", "type", "score"}``.
    """
    entites = []
    for e in ner_pipeline(texte):
        if float(e["score"]) >= seuil:
            entites.append({
                "texte": e["word"],
                "type": _CARTE_TYPES.get(e["entity_group"], e["entity_group"]),
                "score": round(float(e["score"]), 3),
            })
    return entites
