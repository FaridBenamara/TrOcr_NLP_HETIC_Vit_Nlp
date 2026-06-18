"""Tests de la logique (pure) du dashboard, sans dépendance Streamlit."""

import json
from pathlib import Path

from trocr_nlp.viz import dashboard as D

RACINE = Path(__file__).resolve().parents[1]


def _doc():
    return json.loads((RACINE / "dataset_nlp" / "dataset_exemple.json").read_text(encoding="utf-8"))


def test_stats_confiance():
    stats = D.stats_confiance(_doc())
    assert stats["n"] == 6
    assert 0.0 <= stats["confiance_moyenne"] <= 1.0
    assert sum(stats["histogramme"].values()) == 6


def test_lignes_a_relire_seuil():
    doc = _doc()
    assert D.lignes_a_relire(doc, 0.0) == []          # rien sous 0.0
    assert len(D.lignes_a_relire(doc, 1.0)) == 6      # toutes sous 1.0
    # monotone : un seuil plus haut signale au moins autant de lignes
    assert len(D.lignes_a_relire(doc, 0.7)) <= len(D.lignes_a_relire(doc, 0.95))


def test_traiter_renvoie_tout():
    res = D.traiter(_doc(), seuil=0.70)
    for cle in ("brut", "normalise", "corrige", "corrections", "entites",
                "relations", "courbe_cer"):
        assert cle in res
    assert len(res["brut"]) == len(res["corrige"]) == 6
    assert len(res["courbe_cer"]) == 3
    # 'cyte' -> 'cite' visible dans la version corrigée de la ligne 3
    assert "cite" in res["corrige"][3]
