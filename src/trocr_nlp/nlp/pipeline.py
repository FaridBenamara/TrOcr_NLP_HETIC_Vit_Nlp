"""Orchestration du Volet 2 : data contract -> texte propre -> analyse -> exports.

Étapes :
    1. Charger + valider le data contract (jsonschema).
    2. Normalisation CER (règles) et développement des abréviations (lisibilité).
    3. Correction guidée par la confiance (candidats TrOCR) + lexique.
    4. Évaluation relative (CER brut -> normalisé -> corrigé), sans vérité terrain.
    5. NER (BIO, gazetteer par défaut), relations par règles.
    6. Graphe NetworkX + export TEI-XML.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..htr import data_contract as dc
from . import correction, evaluate_relative, graph, lexicon, ner, normalize, relations


def executer(
    doc: dict[str, Any],
    gazetteer: dict[str, set[str]] | None = None,
    seuil_confiance: float = 0.70,
    valider_schema: bool = True,
    sortie_dir: str | Path | None = None,
    scorer=None,
) -> dict[str, Any]:
    """Exécute le pipeline NLP complet sur un document du data contract.

    Args:
        doc: Document du data contract (``{"metadata":..., "lignes":[...]}``).
        gazetteer: Dictionnaire d'entités connues ``type -> formes`` (optionnel).
        seuil_confiance: Seuil de faible confiance pour la correction caractère.
        valider_schema: Valide le document via jsonschema avant traitement.
        sortie_dir: Dossier d'écriture des artefacts (JSON, TEI, graphe). Optionnel.

    Returns:
        Dict de synthèse ``{"n_lignes", "courbe_cer", "n_entites", "n_relations",
        "stats_graphe", "corrections"}`` et, si ``sortie_dir`` fourni, les chemins écrits.
    """
    if valider_schema:
        dc.valider(doc)

    lignes = doc["lignes"]

    # 1) Normalisation (CER) + version développée pour la lisibilité.
    brut = [l["texte"] for l in lignes]
    normalise = [normalize.normaliser_cer(t) for t in brut]

    # 2) Lexique auto-construit sur les formes fréquentes (approche non supervisée).
    lex = lexicon.construire_lexique(normalise, freq_min=2)

    # 3) Correction guidée par confiance (candidats caractère) + lexique.
    corrige: list[str] = []
    corrections: list[dict[str, Any]] = []
    for ligne, txt_norm in zip(lignes, normalise):
        res = correction.corriger_ligne(
            {**ligne, "texte": txt_norm}, lex, scorer=scorer, seuil_confiance=seuil_confiance,
        )
        corrige.append(res["texte"])
        if res["corrections_char"] or res["corrections_mot"]:
            corrections.append({"id": ligne.get("id"), **res})

    # 4) Évaluation relative (sans vérité terrain).
    courbe = evaluate_relative.courbe_evolution(
        [("brut", brut), ("normalise", normalise), ("corrige", corrige)]
    )

    # 5) NER + relations sur le texte corrigé.
    lignes_annotees: list[dict[str, Any]] = []
    toutes_entites: list[dict[str, Any]] = []
    toutes_relations: list[dict[str, Any]] = []
    for txt in corrige:
        annot = ner.annoter_bio(txt, gazetteer)
        ents = ner.entites_depuis_bio(annot)
        rels = relations.extraire_relations(txt.split(), ents)
        lignes_annotees.append({"texte": txt, "entites": ents})
        toutes_entites.extend(ents)
        toutes_relations.extend(rels)

    # 6) Graphe + TEI.
    stats: dict[str, Any] = {}
    try:
        g = graph.construire_graphe(toutes_entites, toutes_relations)
        stats = graph.stats_graphe(g)
    except ImportError:
        stats = {"networkx": "absent"}

    synthese: dict[str, Any] = {
        "n_lignes": len(lignes),
        "courbe_cer": courbe,
        "n_entites": len(toutes_entites),
        "n_relations": len(toutes_relations),
        "n_lignes_corrigees": len(corrections),
        "stats_graphe": stats,
    }

    if sortie_dir is not None:
        synthese["fichiers"] = _ecrire_sorties(
            Path(sortie_dir), doc, corrige, lignes_annotees,
            toutes_entites, toutes_relations, corrections, synthese,
        )
    return synthese


def _ecrire_sorties(
    dossier: Path, doc, corrige, lignes_annotees, entites, relations_, corrections, synthese,
) -> dict[str, str]:
    """Écrit les artefacts du pipeline (texte corrigé, entités, TEI, graphe, synthèse)."""
    from . import tei
    dossier.mkdir(parents=True, exist_ok=True)
    fichiers: dict[str, str] = {}

    # Data contract enrichi (texte corrigé par ligne)
    enrichi = {**doc, "lignes": [
        {**l, "texte_corrige": c} for l, c in zip(doc["lignes"], corrige)
    ]}
    p = dossier / "transcriptions_corrigees.json"
    p.write_text(json.dumps(enrichi, ensure_ascii=False, indent=2), encoding="utf-8")
    fichiers["corrige"] = str(p)

    # Entités + relations
    p = dossier / "entites_relations.json"
    p.write_text(json.dumps({"entites": entites, "relations": relations_},
                            ensure_ascii=False, indent=2), encoding="utf-8")
    fichiers["entites"] = str(p)

    # TEI
    try:
        p = dossier / "corpus.tei.xml"
        p.write_bytes(tei.exporter_tei(lignes_annotees))
        fichiers["tei"] = str(p)
    except ImportError:
        pass

    # Graphe
    try:
        g = graph.construire_graphe(entites, relations_)
        fichiers["graphe"] = str(graph.exporter(g, dossier / "graphe.graphml"))
    except ImportError:
        pass

    # Synthèse
    p = dossier / "synthese_nlp.json"
    p.write_text(json.dumps(synthese, ensure_ascii=False, indent=2), encoding="utf-8")
    fichiers["synthese"] = str(p)
    return fichiers
