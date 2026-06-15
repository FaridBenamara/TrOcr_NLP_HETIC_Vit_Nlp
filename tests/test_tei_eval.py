"""Tests de l'export TEI et de l'évaluation relative."""

from trocr_nlp.nlp import evaluate_relative as ER
from trocr_nlp.nlp import tei


def test_export_tei_balise_entites():
    lignes = [{
        "texte": "li rois Artus tint Logres",
        "entites": [
            {"texte": "Artus", "type": "PER", "debut": 2, "fin": 3},
            {"texte": "Logres", "type": "LOC", "debut": 4, "fin": 5},
        ],
    }]
    xml = tei.exporter_tei(lignes).decode("utf-8")
    assert xml.startswith("<?xml")
    assert "<persName>Artus</persName>" in xml
    assert "<placeName>Logres</placeName>" in xml
    assert "teiHeader" in xml


def test_courbe_evolution_relative():
    versions = [("brut", ["abc"]), ("norm", ["abd"]), ("corr", ["abd"])]
    courbe = ER.courbe_evolution(versions)
    assert courbe[0]["cer_vs_brut"] == 0.0
    assert abs(courbe[1]["cer_vs_brut"] - 1 / 3) < 1e-9
    assert courbe[2]["cer_vs_precedent"] == 0.0
