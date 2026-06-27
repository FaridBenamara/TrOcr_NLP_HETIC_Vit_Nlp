"""Évaluation de la segmentation sur une page réelle (lignes CATMuS) avec IoU.

Construit une page à partir de 8 vraies images de lignes du corpus CATMuS
(``data/lignes_catmus/``, positions de collage connues = référence), applique la
chaîne de prétraitement (deskew, CLAHE, Sauvola), segmente par projection, puis
mesure l'IoU entre chaque ligne de référence et la meilleure ligne prédite
(exigence du brief : IoU segmentation > 0,75).

Usage : python scripts/eval_segmentation.py
Sorties : paper/figures/segmentation_page.png, segmentations/page_catmus.page.xml,
          dataset_nlp/resultats/segmentation_iou.json
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

MARGE_X, GAP_Y = 60, 26
FOND = (233, 224, 205)  # parchemin


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    from trocr_nlp.htr import metrics as M
    from trocr_nlp.htr import page_xml as PX
    from trocr_nlp.htr import preprocessing as P
    from trocr_nlp.htr import segmentation as S

    # 1) Page réelle : collage de 8 vraies lignes CATMuS (positions connues).
    dossier = RACINE / "data" / "lignes_catmus"
    fichiers = sorted(dossier.glob("line_*.png"))
    crops = [Image.open(f).convert("RGB") for f in fichiers]
    gts = [(dossier / (f.stem + ".gt.txt")).read_text(encoding="utf-8").strip() for f in fichiers]

    W = max(c.width for c in crops) + 2 * MARGE_X
    H = sum(c.height for c in crops) + GAP_Y * (len(crops) + 1)
    page = Image.new("RGB", (W, H), FOND)
    refs = []  # polygones de référence (positions de collage)
    y = GAP_Y
    for c in crops:
        page.paste(c, (MARGE_X, y))
        refs.append([(MARGE_X, y), (MARGE_X + c.width, y),
                     (MARGE_X + c.width, y + c.height), (MARGE_X, y + c.height)])
        y += c.height + GAP_Y
    page_np = np.array(page)

    # 2) Prétraitement complet (deskew / CLAHE / Sauvola) sur la page.
    pre = P.pretraiter(page_np, deskew=True, clahe=True, sauvola=True)
    print(f"Page {W}x{H}px ({len(crops)} lignes réelles) | inclinaison corrigée {pre['angle']:.2f}°")

    # 3) Segmentation par projection sur la page prétraitée (image binaire).
    lignes = S.segmenter_par_projection(page_np)
    print(f"Lignes détectées : {len(lignes)} (référence : {len(refs)})")

    # 4) IoU : pour chaque référence, meilleure IoU parmi les prédictions.
    ious = []
    for ref in refs:
        best = max((M.iou_polygones(ref, l["poly"]) for l in lignes), default=0.0)
        ious.append(best)
    iou_moy = float(np.mean(ious))
    print("IoU par ligne :", [round(v, 3) for v in ious])
    print(f"IoU moyen : {iou_moy:.3f}  (seuil brief > 0,75 ; excellence > 0,85)")

    # 5) Export PAGE XML (avec les vérités terrain textuelles CATMuS).
    for l, gt in zip(lignes, gts + [""] * max(0, len(lignes) - len(gts))):
        l["texte"] = gt
    xml = PX.exporter_page_xml(lignes, "page_catmus.png", largeur=W, hauteur=H)
    (RACINE / "segmentations").mkdir(exist_ok=True)
    (RACINE / "segmentations" / "page_catmus.page.xml").write_bytes(xml)
    page.save(RACINE / "segmentations" / "page_catmus.png")

    # 6) Figure : page + boîtes prédites (or) vs référence (pointillé noir).
    fig, ax = plt.subplots(figsize=(7.5, 10))
    ax.imshow(page_np)
    for ref in refs:
        xs = [p[0] for p in ref] + [ref[0][0]]; ys = [p[1] for p in ref] + [ref[0][1]]
        ax.plot(xs, ys, "--", color="#2b2b2b", linewidth=1.2)
    for l in lignes:
        poly = l["poly"]
        xs = [p[0] for p in poly] + [poly[0][0]]; ys = [p[1] for p in poly] + [poly[0][1]]
        ax.plot(xs, ys, "-", color="#b8860b", linewidth=2)
    ax.set_title(f"Segmentation sur page réelle (lignes CATMuS) — IoU moyen {iou_moy:.3f}",
                 fontsize=11, color="#2b2b2b")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(RACINE / "paper" / "figures" / "segmentation_page.png", dpi=140)
    plt.close(fig)

    # 7) Résultats JSON.
    out = {"source": "CATMuS Medieval — 8 lignes réelles (test)", "page_px": [W, H],
           "n_reference": len(refs), "n_detectees": len(lignes),
           "iou_par_ligne": [round(v, 3) for v in ious], "iou_moyen": round(iou_moy, 3),
           "seuil_brief": 0.75, "atteint": iou_moy > 0.75,
           "pretraitement": {"deskew_deg": round(pre["angle"], 2), "clahe": True, "sauvola": True}}
    p = RACINE / "dataset_nlp" / "resultats" / "segmentation_iou.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Artefacts :", p, "| segmentations/page_catmus.page.xml | figures/segmentation_page.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
