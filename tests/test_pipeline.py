"""Test d'intégration bout-en-bout du Volet 2 sur le data contract d'exemple."""

import json
from pathlib import Path

from trocr_nlp.nlp import pipeline

RACINE = Path(__file__).resolve().parents[1]


def _charger():
    doc = json.loads((RACINE / "dataset_nlp" / "dataset_exemple.json").read_text(encoding="utf-8"))
    gaz_brut = json.loads((RACINE / "dataset_nlp" / "gazetteer.json").read_text(encoding="utf-8"))
    return doc, {t: set(v) for t, v in gaz_brut.items()}


def test_pipeline_bout_en_bout(tmp_path):
    doc, gaz = _charger()
    synth = pipeline.executer(doc, gazetteer=gaz, sortie_dir=tmp_path)

    assert synth["n_lignes"] == 6
    assert len(synth["courbe_cer"]) == 3
    assert synth["n_entites"] > 0
    assert synth["n_relations"] >= 1

    # La correction guidée par confiance transforme 'cyte' -> 'cite' (ligne 3).
    corrige = json.loads((tmp_path / "transcriptions_corrigees.json").read_text(encoding="utf-8"))
    assert "cite" in corrige["lignes"][3]["texte_corrige"]

    # Artefacts produits.
    assert (tmp_path / "corpus.tei.xml").exists()
    assert (tmp_path / "entites_relations.json").exists()


def test_courbe_cer_monotone_versions():
    doc, gaz = _charger()
    synth = pipeline.executer(doc, gazetteer=gaz)
    noms = [e["version"] for e in synth["courbe_cer"]]
    assert noms == ["brut", "normalise", "corrige"]
