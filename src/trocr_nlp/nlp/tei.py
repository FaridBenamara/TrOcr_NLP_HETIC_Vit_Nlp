"""Export TEI-XML : balisage des entités (<persName>, <placeName>, <date>…).

Cible un petit échantillon (5–10 pages) pour un extrait TEI valide et bien
présenté (brief NLP §4).
"""

from __future__ import annotations

from typing import Any, Sequence

TEI_NS = "http://www.tei-c.org/ns/1.0"

# Correspondance type d'entité NER -> balise TEI.
BALISE_TEI = {
    "PER": "persName",
    "LOC": "placeName",
    "ORG": "orgName",
    "DATE": "date",
    "TITLE": "roleName",
}


def exporter_tei(
    lignes: Sequence[dict[str, Any]],
    titre: str = "Transcription HTR — corpus médiéval français",
) -> bytes:
    """Construit un document TEI valide balisant les entités de chaque ligne.

    Args:
        lignes: Liste de dicts ``{"texte": str, "entites": [{texte,type,debut,fin}]}``
            où ``debut``/``fin`` sont des indices de tokens (``texte.split()``).
        titre: Titre inséré dans le ``teiHeader``.

    Returns:
        Le document TEI sérialisé en ``bytes`` (UTF-8, avec déclaration).

    Raises:
        ImportError: Si ``lxml`` n'est pas installé.
    """
    try:
        from lxml import etree
    except ImportError as exc:  # pragma: no cover
        raise ImportError("exporter_tei nécessite 'lxml'.") from exc

    nsmap = {None: TEI_NS}
    tei = etree.Element("TEI", nsmap=nsmap)
    # En-tête minimal valide
    header = etree.SubElement(tei, "teiHeader")
    fileDesc = etree.SubElement(header, "fileDesc")
    titleStmt = etree.SubElement(fileDesc, "titleStmt")
    etree.SubElement(titleStmt, "title").text = titre
    pubStmt = etree.SubElement(fileDesc, "publicationStmt")
    etree.SubElement(pubStmt, "p").text = "TrOcr_NLP_HETIC — projet MD5"
    srcDesc = etree.SubElement(fileDesc, "sourceDesc")
    etree.SubElement(srcDesc, "p").text = "CATMuS Medieval (français), transcription automatique TrOCR."

    text = etree.SubElement(tei, "text")
    body = etree.SubElement(text, "body")
    for ligne in lignes:
        p = etree.SubElement(body, "p")
        _baliser_ligne(etree, p, ligne["texte"], ligne.get("entites", []))

    return etree.tostring(tei, pretty_print=True, xml_declaration=True, encoding="UTF-8")


def _baliser_ligne(etree, parent, texte: str, entites: Sequence[dict[str, Any]]) -> None:
    """Insère le texte d'une ligne en enveloppant les spans d'entités."""
    tokens = texte.split()
    spans = sorted(entites, key=lambda e: e["debut"])
    dernier = None  # dernier élément créé (le tail s'y accroche)
    pos = 0

    def ecrire(txt: str) -> None:
        if not txt:
            return
        if dernier is None:
            parent.text = (parent.text or "") + txt
        else:
            dernier.tail = (dernier.tail or "") + txt

    for span in spans:
        if span["debut"] < pos:
            continue  # chevauchement : on ignore
        avant = tokens[pos:span["debut"]]
        if avant:
            ecrire(" ".join(avant) + " ")
        el = etree.SubElement(parent, BALISE_TEI.get(span["type"], "name"))
        el.text = " ".join(tokens[span["debut"]:span["fin"]])
        dernier = el
        pos = span["fin"]
        if pos < len(tokens):
            el.tail = " "
    if pos < len(tokens):
        ecrire(" ".join(tokens[pos:]))
