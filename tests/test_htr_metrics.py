"""Tests des métriques HTR (Volet 1) : CER, WER, bootstrap, McNemar, IoU."""

import numpy as np

from trocr_nlp.htr import metrics as M


def test_cer_identique_zero():
    assert M.cer("creature qui croira", "creature qui croira") == 0.0


def test_cer_une_substitution():
    assert M.cer("abc", "abd") == 1 / 3


def test_wer_un_mot_faux():
    assert M.wer("a b c", "a x c") == 1 / 3


def test_bootstrap_reproductible_et_encadre():
    refs = [f"ligne {i}" for i in range(30)]
    hyps = [r if i % 2 else r + "x" for i, r in enumerate(refs)]
    a = M.bootstrap_ic_cer(refs, hyps, n_resamples=300, seed=42)
    b = M.bootstrap_ic_cer(refs, hyps, n_resamples=300, seed=42)
    assert a == b
    assert a["ic_bas"] <= a["cer"] <= a["ic_haut"]


def test_mcnemar_a_parfait_b_nul():
    refs = [str(i) for i in range(10)]
    res = M.mcnemar(refs, list(refs), ["?"] * 10)
    assert res["n10"] == 10 and res["n01"] == 0 and res["p_value"] < 0.05


def test_iou_identique_disjoint():
    carre = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert M.iou_polygones(carre, carre) == 1.0
    assert M.iou_polygones(carre, [(50, 50), (60, 50), (60, 60), (50, 60)]) == 0.0
