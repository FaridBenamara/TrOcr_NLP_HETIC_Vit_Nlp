"""Tests de l'extraction de relations par règles."""

from trocr_nlp.nlp import relations


def _ents():
    return [
        {"texte": "Artus", "type": "PER", "debut": 0, "fin": 1},
        {"texte": "Logres", "type": "LOC", "debut": 2, "fin": 3},
    ]


def test_relation_verbe_declencheur():
    rels = relations.extraire_relations("Artus prist Logres".split(), _ents())
    assert rels and rels[0]["relation"] == "PREND"
    assert rels[0]["sujet"] == "Artus" and rels[0]["objet"] == "Logres"


def test_relation_tolerante_normalisation_uv():
    # 'vint' normalisé en 'uint' doit tout de même matcher (VIENT_DE).
    rels = relations.extraire_relations("Artus uint Logres".split(), _ents())
    assert rels and rels[0]["relation"] == "VIENT_DE"


def test_pas_de_relation_hors_fenetre():
    ents = [
        {"texte": "Artus", "type": "PER", "debut": 0, "fin": 1},
        {"texte": "Logres", "type": "LOC", "debut": 20, "fin": 21},
    ]
    toks = ["Artus", "prist"] + ["x"] * 18 + ["Logres"]
    assert relations.extraire_relations(toks, ents, fenetre=6) == []
