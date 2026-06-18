"""Volet 2 — NLP.

Prend en entrée le data contract JSON du Volet 1 (sortie TrOCR : texte +
confiance globale et par caractère + candidats par caractère + needs_review)
et enchaîne :

    normalize          : règles déterministes (NFC, u/v, i/j, s long, tilde, abréviations).
    lexicon            : lexique du corpus + génération de candidats (distance d'édition).
    correction         : correction guidée par la confiance (candidats caractère TrOCR)
                         et par le lexique, avec re-scoring MLM CamemBERT optionnel.
    llm_correction     : correction générative optionnelle (Claude recommandé / Gemini / OpenAI).
    ner                : reconnaissance d'entités (schéma BIO PER/LOC/DATE/ORG/TITLE),
                         alignement -100, CamemBERT médiéval ou repli par gazetteer.
    pos                : POS + lemmes (stanza modèle `frm`).
    relations          : extraction de relations par règles lexico-syntaxiques.
    graph              : graphe de connaissances (NetworkX) entités + relations.
    tei                : export TEI-XML (<persName>, <placeName>, <date>).
    evaluate_relative  : CER relatif entre versions successives (sans vérité terrain).
    pipeline           : orchestration de bout en bout.
"""

__all__ = [
    "normalize",
    "lexicon",
    "correction",
    "llm_correction",
    "ner",
    "pos",
    "relations",
    "graph",
    "tei",
    "evaluate_relative",
    "pipeline",
]
