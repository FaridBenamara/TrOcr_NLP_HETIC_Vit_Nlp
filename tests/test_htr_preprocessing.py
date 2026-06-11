"""Tests du prétraitement HTR : deskew, CLAHE, Sauvola, chaîne complète."""

import cv2
import numpy as np
import pytest

from trocr_nlp.htr import preprocessing as P


def _rayures(taille=200, periode=20, epaisseur=6):
    img = np.full((taille, taille), 255, dtype=np.uint8)
    for y in range(0, taille, periode):
        img[y:y + epaisseur, :] = 0
    return img


def test_deskew_image_alignee_proche_zero():
    _, angle = P.corriger_inclinaison(_rayures(), angle_max=10, pas=0.5)
    assert abs(angle) <= 1.0


def test_deskew_recupere_inclinaison():
    img = _rayures()
    h, w = img.shape
    incline = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 5.0, 1.0),
                             (w, h), borderValue=255)
    _, angle = P.corriger_inclinaison(incline, angle_max=12, pas=0.5)
    assert -8.5 <= angle <= -1.5


def test_sauvola_binaire():
    b = P.binariser_sauvola(_rayures(), taille_fenetre=25, k=0.2)
    assert b.dtype == np.uint8 and set(np.unique(b)).issubset({0, 255})


def test_sauvola_fenetre_invalide():
    with pytest.raises(ValueError):
        P.binariser_sauvola(_rayures(), taille_fenetre=2)


def test_pretraiter_chaine_complete():
    res = P.pretraiter(cv2.cvtColor(_rayures(), cv2.COLOR_GRAY2RGB))
    assert set(res) == {"image", "angle", "etapes"}
    assert set(res["etapes"]) == {"gris", "deskew", "clahe", "sauvola"}
    assert set(np.unique(res["image"])).issubset({0, 255})
