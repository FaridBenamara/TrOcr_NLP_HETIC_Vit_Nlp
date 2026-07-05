"""Test de non-régression exigé par le brief NLP §5 :

« un test pour vérifier que la normalisation par règles ne dégrade pas le CER
sur un petit échantillon de référence ».

Principe : la normalisation CER s'applique symétriquement (référence ET hypothèse) ;
en fusionnant des distinctions non significatives (u/v, i/j, s long, espaces), elle
ne peut que réduire — jamais augmenter — la distance entre les deux.
"""

from trocr_nlp.htr import metrics as M
from trocr_nlp.nlp import normalize as N

# Petit échantillon de référence : paires (référence, hypothèse HTR) réalistes.
ECHANTILLON = [
    ("creature qui croira et sera baptiziez", "cieratur qui ciouca et sera baptiziez"),
    ("Demande a ceulz a qui Ie ay parle",     "Denande a ceulz a que ie ay parle"),
    ("Monseigneur sauuez uostre uie",          "Monseigneur sauvez vostre vie"),   # u/v
    ("il ot Ioie de sa venue",                 "il ot joie de sa uenue"),           # i/j + u/v
    ("la  pucele  atendi",                     "la pucele atendi"),                 # espaces
    ("li rois tint sa cort",                   "li rois tint sa cort"),             # identique
]


def _cer_global(paires):
    refs = [r for r, _ in paires]
    hyps = [h for _, h in paires]
    return M.cer(refs, hyps)


def test_normalisation_ne_degrade_pas_le_cer_globalement():
    avant = _cer_global(ECHANTILLON)
    apres = _cer_global([(N.normaliser_cer(r), N.normaliser_cer(h)) for r, h in ECHANTILLON])
    assert apres <= avant, f"la normalisation a dégradé le CER : {avant:.4f} -> {apres:.4f}"


def test_normalisation_ne_degrade_aucune_paire():
    for ref, hyp in ECHANTILLON:
        avant = M.cer(ref, hyp)
        apres = M.cer(N.normaliser_cer(ref), N.normaliser_cer(hyp))
        assert apres <= avant + 1e-9, f"dégradé sur {ref!r} : {avant:.4f} -> {apres:.4f}"


def test_normalisation_reduit_les_ecarts_graphiques():
    # Les variantes purement graphiques (u/v, i/j) doivent devenir gratuites.
    assert M.cer(N.normaliser_cer("sauuez uostre uie"), N.normaliser_cer("sauvez vostre vie")) == 0.0
    assert M.cer(N.normaliser_cer("ioie"), N.normaliser_cer("joie")) == 0.0
