"""Tests du câblage du scorer contextuel (MLM) — avec un faux scorer, sans torch.

Vérifie que ``corriger_par_lexique`` délègue bien le choix du candidat au scorer
(le rôle du MLM CamemBERT), et retombe sur le candidat le plus proche sans scorer.
"""

from collections import Counter

from trocr_nlp.nlp import correction as C


def test_scorer_impose_le_candidat():
    lex = Counter({"pere": 3, "mere": 3, "li": 5})
    # Faux « MLM » : privilégie 'mere' au contexte (à la place du plus proche 'pere').
    scorer = lambda mots, i, cands: "mere" if "mere" in cands else None  # noqa: E731
    corrige, corrections = C.corriger_par_lexique("li peres", lex, scorer=scorer)
    assert corrige == "li mere"
    assert corrections[0]["apres"] == "mere"


def test_sans_scorer_prend_le_plus_proche():
    lex = Counter({"pere": 5, "mere": 1})
    corrige, _ = C.corriger_par_lexique("li peres", lex)  # pas de scorer -> 'pere' (dist 1)
    assert corrige == "li pere"


def test_scorer_none_retombe_sur_le_plus_proche():
    lex = Counter({"pere": 5, "mere": 3})
    scorer = lambda mots, i, cands: None  # le MLM n'a pas tranché  # noqa: E731
    corrige, _ = C.corriger_par_lexique("li peres", lex, scorer=scorer)
    assert corrige == "li pere"
