"""Correction guidée par la confiance (candidats TrOCR) et par le lexique.

Deux niveaux, dans l'ordre :

1. **Caractère** (:func:`corriger_par_candidats_char`) — spécifique à notre data
   contract TrOCR : aux positions de **faible confiance** (``confiance_char`` <
   seuil) où le HTR propose des **candidats** (``candidats_char``, ex. ["c","e"]),
   on tente chaque candidat et on retient celui qui rend le mot **attesté** dans
   le lexique. C'est la « correction guidée par la confiance » du brief NLP §2.

2. **Mot** (:func:`corriger_par_lexique`) — un mot non attesté est remplacé par le
   meilleur candidat du lexique, éventuellement re-scoré dans le contexte par un
   modèle de langue masqué CamemBERT (:func:`construire_scorer_mlm`).

Aucun entraînement : le MLM, s'il est utilisé, est figé. ``transformers`` est une
dépendance **optionnelle** (uniquement pour la sélection contextuelle).
"""

from __future__ import annotations

import re
from typing import Any, Callable

from .lexicon import candidats as lexique_candidats
from .lexicon import est_connu

# scorer(mots, i, candidats) -> meilleur candidat (ou None)
Scorer = Callable[[list[str], int, list[str]], "str | None"]

_AFFIXES = re.compile(r"^(\W*)(.*?)(\W*)$", re.UNICODE)


def _decouper_affixes(token: str) -> tuple[str, str, str]:
    """Sépare la ponctuation de début/fin du cœur du mot."""
    m = _AFFIXES.match(token)
    return m.group(1), m.group(2), m.group(3)


def corriger_par_candidats_char(
    texte: str,
    confiance_char: list[float],
    candidats_char: list[list[str]],
    lexique,
    seuil: float = 0.70,
) -> tuple[str, list[dict[str, Any]]]:
    """Corrige au niveau caractère via les candidats TrOCR aux points de doute.

    Pour chaque position de faible confiance disposant de candidats, on teste la
    substitution du caractère : si elle transforme un mot **non attesté** en mot
    **attesté**, on l'applique. On ne touche jamais aux positions sûres.

    Args:
        texte: Texte de la ligne (aligné caractère par caractère sur les listes).
        confiance_char: Confiance par caractère (même longueur que ``texte``).
        candidats_char: Candidats alternatifs par caractère (top-k du HTR).
        lexique: Lexique du corpus (Counter ou set).
        seuil: En dessous de cette confiance, la position est candidate à correction.

    Returns:
        ``(texte_corrigé, corrections)`` ; chaque correction est un dict
        ``{"position", "avant", "apres", "mot_avant", "mot_apres"}``.
    """
    chars = list(texte)
    corrections: list[dict[str, Any]] = []
    n = min(len(chars), len(confiance_char), len(candidats_char))

    for i in range(n):
        if confiance_char[i] >= seuil or not candidats_char[i]:
            continue
        deb, fin = _bornes_mot(chars, i)
        mot_avant = "".join(chars[deb:fin])
        if est_connu(mot_avant, lexique):
            continue
        for cand in candidats_char[i]:
            if not cand or cand == chars[i]:
                continue
            essai = chars[:]
            essai[i] = cand
            mot_apres = "".join(essai[deb:fin])
            if est_connu(mot_apres, lexique):
                corrections.append({
                    "position": i, "avant": chars[i], "apres": cand,
                    "mot_avant": mot_avant, "mot_apres": mot_apres,
                })
                chars[i] = cand
                break

    return "".join(chars), corrections


def _bornes_mot(chars: list[str], i: int) -> tuple[int, int]:
    """Bornes [début, fin) du mot (séquence non-espace) contenant l'indice i."""
    deb = i
    while deb > 0 and not chars[deb - 1].isspace():
        deb -= 1
    fin = i
    while fin < len(chars) and not chars[fin].isspace():
        fin += 1
    return deb, fin


def corriger_par_lexique(
    texte: str,
    lexique,
    scorer: Scorer | None = None,
    distance_max: int = 2,
) -> tuple[str, list[dict[str, Any]]]:
    """Corrige au niveau mot : tout mot non attesté -> meilleur candidat du lexique.

    Args:
        texte: Texte de la ligne.
        lexique: Lexique du corpus.
        scorer: Sélecteur contextuel optionnel (MLM) ; sinon candidat le plus proche.
        distance_max: Distance d'édition maximale des candidats.

    Returns:
        ``(texte_corrigé, corrections)`` avec ``{"index","avant","apres","candidats"}``.
    """
    tokens = texte.split()
    sortie = list(tokens)
    corrections: list[dict[str, Any]] = []

    for i, token in enumerate(tokens):
        prefixe, coeur, suffixe = _decouper_affixes(token)
        if not coeur or est_connu(coeur, lexique):
            continue
        cands = lexique_candidats(coeur, lexique, distance_max=distance_max)
        if not cands:
            continue
        meilleur = (scorer(tokens, i, cands) if scorer else None) or cands[0]
        if meilleur.lower() != coeur.lower():
            sortie[i] = f"{prefixe}{meilleur}{suffixe}"
            corrections.append({
                "index": i, "avant": coeur, "apres": meilleur, "candidats": cands,
            })

    return " ".join(sortie), corrections


def corriger_ligne(
    ligne: dict[str, Any],
    lexique,
    scorer: Scorer | None = None,
    seuil_confiance: float = 0.70,
    distance_max: int = 2,
) -> dict[str, Any]:
    """Corrige une ligne du data contract (caractère guidé confiance, puis lexique).

    Args:
        ligne: Entrée du data contract (clés ``texte``, ``confiance_char``,
            ``candidats_char``).
        lexique: Lexique du corpus.
        scorer: Sélecteur MLM optionnel pour le niveau mot.
        seuil_confiance: Seuil de faible confiance (niveau caractère).
        distance_max: Distance d'édition maximale (niveau mot).

    Returns:
        Dict ``{"texte", "corrections_char", "corrections_mot"}``.
    """
    texte = ligne["texte"]
    conf = ligne.get("confiance_char") or []
    cands = ligne.get("candidats_char") or []

    texte, corr_char = corriger_par_candidats_char(texte, conf, cands, lexique, seuil_confiance)
    texte, corr_mot = corriger_par_lexique(texte, lexique, scorer, distance_max)
    return {"texte": texte, "corrections_char": corr_char, "corrections_mot": corr_mot}


def construire_scorer_mlm(model_id: str = "almanach/camembert-base") -> Scorer:
    """Construit un sélecteur contextuel via un modèle de langue masqué CamemBERT.

    On masque la position du mot suspect, on évalue la probabilité de chaque
    candidat (tokenisé en un seul sous-mot) et on retient le plus probable.

    Args:
        model_id: MLM HuggingFace (défaut ``almanach/camembert-base`` ; pour du
            médiéval : ``pjox/dalembert`` ou un CamemBERT médiéval).

    Returns:
        Fonction ``scorer(mots, i, candidats) -> str | None``.

    Raises:
        ImportError: Si transformers/torch ne sont pas installés.
    """
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError("construire_scorer_mlm nécessite transformers et torch.") from exc

    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForMaskedLM.from_pretrained(model_id).eval()

    def scorer(mots: list[str], i: int, cands: list[str]) -> "str | None":
        masque = [tok.mask_token if j == i else w for j, w in enumerate(mots)]
        enc = tok(" ".join(masque), return_tensors="pt")
        pos = (enc.input_ids[0] == tok.mask_token_id).nonzero()[0, 0]
        with torch.no_grad():
            probs = mdl(**enc).logits[0, pos].softmax(-1)
        meilleur, meilleure_p = None, -1.0
        for c in cands:
            ids = tok.encode(" " + c, add_special_tokens=False)
            if len(ids) == 1 and probs[ids[0]].item() > meilleure_p:
                meilleur, meilleure_p = c, probs[ids[0]].item()
        return meilleur

    return scorer
