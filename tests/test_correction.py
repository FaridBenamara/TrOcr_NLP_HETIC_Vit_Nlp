"""Tests de la correction guidée par confiance (caractère) et par lexique."""

from collections import Counter

from trocr_nlp.nlp import correction as C


def _conf_cand(texte, low):
    """Fabrique confiance_char/candidats_char alignés (low = {index: [candidats]})."""
    conf, cand = [], []
    for i, c in enumerate(texte):
        if i in low:
            conf.append(0.4)
            cand.append(low[i])
        else:
            conf.append(0.95)
            cand.append([c, c])
    return conf, cand


def test_correction_caractere_guidee_confiance():
    lex = Counter({"cite": 3, "la": 5})
    texte = "la cyte"          # 'y' en position 4
    conf, cand = _conf_cand(texte, {4: ["i", "e"]})
    corrige, corrections = C.corriger_par_candidats_char(texte, conf, cand, lex)
    assert corrige == "la cite"
    assert len(corrections) == 1
    assert corrections[0]["mot_apres"] == "cite"


def test_correction_ne_touche_pas_positions_sures():
    lex = Counter({"cite": 3})
    texte = "la cyte"
    conf, cand = _conf_cand(texte, {})   # tout en haute confiance
    corrige, corrections = C.corriger_par_candidats_char(texte, conf, cand, lex)
    assert corrige == texte
    assert corrections == []


def test_correction_par_lexique():
    lex = Counter({"cite": 4, "gaunes": 2, "la": 5})
    corrige, corrections = C.corriger_par_lexique("la cyte", lex, distance_max=2)
    assert corrige == "la cite"
    assert corrections[0]["avant"] == "cyte"


def test_corriger_ligne_combine():
    lex = Counter({"cite": 3, "de": 3, "gaunes": 2, "la": 5})
    ligne = {
        "texte": "la cyte",
        "confiance_char": _conf_cand("la cyte", {4: ["i", "e"]})[0],
        "candidats_char": _conf_cand("la cyte", {4: ["i", "e"]})[1],
    }
    res = C.corriger_ligne(ligne, lex)
    assert res["texte"] == "la cite"
