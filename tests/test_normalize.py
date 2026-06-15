"""Tests de la normalisation (règles CER + développement des abréviations)."""

from trocr_nlp.nlp import normalize as N


def test_normaliser_cer_uv_ij_slong_espaces():
    assert N.normaliser_cer("Vin  iuſt") == "Uin iust"


def test_normaliser_cer_idempotent():
    once = N.normaliser_cer("la Vie iteratiue")
    assert N.normaliser_cer(once) == once


def test_normaliser_cumulatif_trace():
    trace = N.normaliser_cumulatif("Vie")
    assert trace[0] == ("brut", "Vie")
    assert trace[-1][1] == "Uie"
    assert [nom for nom, _ in trace[1:]] == ["+NFC", "+u/v", "+i/j", "+s_long", "+espaces"]


def test_developper_abreviations_tironien():
    assert N.developper_abreviations("il ⁊ ta") == "il et ta"


def test_developper_abreviations_tilde_nasal():
    assert N.developper_abreviations("grãt") == "grant"


def test_compter_abreviations_residuelles():
    assert N.compter_abreviations_residuelles("⁊ grãt ⁊") == 3
