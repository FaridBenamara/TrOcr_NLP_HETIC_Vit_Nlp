"""Tests de la correction générative — cœur découplé du fournisseur (faux LLM)."""

import pytest

from trocr_nlp.nlp import llm_correction as L


def test_corriger_llm_applique_sortie():
    # Faux LLM déterministe : renvoie toujours la version corrigée attendue.
    faux = lambda prompt: "creature qui croira"  # noqa: E731
    res = L.corriger_llm(["cieatur qui croira"], faux)
    assert res[0]["apres"] == "creature qui croira"
    assert res[0]["modifie"] is True


def test_corriger_llm_ligne_inchangee():
    faux = lambda prompt: "li rois Artus"  # noqa: E731
    res = L.corriger_llm(["li rois Artus"], faux)
    assert res[0]["modifie"] is False


def test_nettoyer_reponse_defensif():
    # Réponse vide -> on garde le repli (le texte original).
    assert L._nettoyer_reponse("", "original") == "original"
    # Guillemets et préfixe multi-lignes -> on prend la 1re ligne nettoyée.
    assert L._nettoyer_reponse('"corrigé"\nblabla', "x") == "corrigé"


def test_fournisseur_inconnu():
    with pytest.raises(ValueError):
        L.construire_appel("mistral")


def test_fournisseurs_disponibles():
    assert set(L.FOURNISSEURS) == {"anthropic", "gemini", "openai"}
