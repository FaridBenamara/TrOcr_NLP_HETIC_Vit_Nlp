"""Tests du data contract HTR : construction + validation jsonschema + PAGE XML."""

import jsonschema
import pytest

from trocr_nlp.htr import data_contract as DC
from trocr_nlp.htr import page_xml as PX


def _doc(conf=0.91):
    ligne = DC.construire_ligne(
        idx=42, texte="creature qui croira",
        polygone=[[0, 0], [100, 0], [100, 30], [0, 30]],
        confiance=conf, confiance_char=[0.99, 0.62], candidats_char=[["c", "e"], ["r", "n"]],
        image_source="Paris, BnF, fr. 413", metadonnees={"siecle": 13},
    )
    return ligne, DC.construire_document(
        [ligne], corpus="CATMuS", modele="trocr-fr-lora (r=16)",
        train_sha256="11a7b277d73e53c540aba23fdd2f7533ea7068f790e16e4699a5d69fcc87c26c",
    )


def test_ligne_id_et_needs_review():
    ligne, _ = _doc(conf=0.91)
    assert ligne["id"] == "line_00042" and ligne["needs_review"] is False
    ligne_basse, _ = _doc(conf=0.5)
    assert _doc(conf=0.5)[0]["needs_review"] is True


def test_document_valide():
    _, doc = _doc()
    DC.valider(doc)  # ne lève pas


def test_document_invalide_rejete():
    _, doc = _doc()
    del doc["metadata"]["train_sha256"]
    with pytest.raises(jsonschema.ValidationError):
        DC.valider(doc)


def test_page_xml_export():
    lignes = [{"id": "line_0000", "poly": [(0, 0), (100, 0), (100, 30), (0, 30)],
               "baseline": [(0, 30), (100, 30)], "texte": "creature ⁊ sera", "conf": 0.84}]
    xml = PX.exporter_page_xml(lignes, "p.jpg", 1396, 2512).decode("utf-8")
    assert xml.startswith("<?xml") and "line_0000" in xml and "TextLine" in xml
