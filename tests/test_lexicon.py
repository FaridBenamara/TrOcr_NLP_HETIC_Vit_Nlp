"""Tests du lexique et de la génération de candidats."""

from trocr_nlp.nlp import lexicon as L


def test_construire_lexique_frequences():
    lex = L.construire_lexique(["li rois", "li rois est"])
    assert lex["li"] == 2
    assert lex["rois"] == 2
    assert lex["est"] == 1


def test_forme_canonique_ponctuation_et_casse():
    assert L.forme_canonique("Rois,") == "rois"
    assert L.forme_canonique("...") == ""


def test_est_connu_insensible_casse():
    lex = L.construire_lexique(["li rois Artus"])
    assert L.est_connu("ARTUS", lex)
    assert not L.est_connu("Lancelot", lex)


def test_candidats_distance_edition():
    lex = L.construire_lexique(["rois", "rois", "cort", "cort"])
    cands = L.candidats("rais", lex, distance_max=2)
    assert "rois" in cands
