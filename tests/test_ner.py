"""Tests de la NER (BIO, gazetteer, alignement -100)."""

from trocr_nlp.nlp import ner


def test_annoter_bio_titre_et_gazetteer():
    annot = ner.annoter_bio("li rois Artus", {"PER": {"artus"}})
    tags = dict(annot)
    assert tags["rois"] == "B-TITLE"
    assert tags["Artus"] == "B-PER"


def test_entites_depuis_bio():
    annot = [("li", "O"), ("roi", "B-TITLE"), ("Artus", "B-PER")]
    ents = ner.entites_depuis_bio(annot)
    types = {e["type"] for e in ents}
    assert types == {"TITLE", "PER"}
    per = next(e for e in ents if e["type"] == "PER")
    assert per["texte"] == "Artus" and per["debut"] == 2


def test_alignement_sous_tokens_moins_100():
    # mot 0 = "Artus" (B-PER, 2 word-pieces), mot 1 = "vint" (O)
    labels = ["B-PER", "O"]
    word_ids = [None, 0, 0, 1, None]
    aligne = ner.aligner_labels_sous_tokens(labels, word_ids)
    assert aligne == [-100, "B-PER", -100, "O", -100]


def test_alignement_avec_table_ids():
    labels = ["B-PER", "O"]
    word_ids = [None, 0, 0, 1]
    table = {"B-PER": 1, "O": 0}
    assert ner.aligner_labels_sous_tokens(labels, word_ids, table) == [-100, 1, -100, 0]
