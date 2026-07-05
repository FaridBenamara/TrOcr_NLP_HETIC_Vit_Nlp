"""Micro-test de généralisation : manuscrit Gallica NON VU, SANS vérité terrain.

Chaîne complète sur une page brute téléchargée depuis Gallica (BnF) :
prétraitement → segmentation (projection) → transcription TrOCR+LoRA (CPU) →
data contract → Volet 2 (normalisation + correction, évaluation *relative* —
aucune vérité terrain n'existe pour cette page, c'est précisément le cas d'usage).

Prérequis : une image de page dans data/gallica_page.jpg (téléchargée manuellement
depuis gallica.bnf.fr — l'accès programmatique est bloqué par Cloudflare) et
l'adaptateur LoRA local.

Usage : python scripts/demo_gallica.py [--image chemin.jpg] [--max-lignes 12]
Sorties : dataset_nlp/resultats_gallica/ (JSON, PAGE XML), paper/figures/gallica_page.png
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

ADAPTER_DEFAUT = Path(r"C:/Users/sarah/Downloads/htr-catmus-french-2026/trocr-fr-lora-final")
CANDIDATS_IMAGE = [
    RACINE / "data" / "gallica_page.jpg",
    Path(r"C:/Users/sarah/Downloads/gallica_page.jpg"),
]


def charger_modele(adapter: Path, device: str):
    from peft import PeftModel
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(adapter)
    base = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
    tok = processor.tokenizer
    for cfg in (base.config, base.generation_config):
        cfg.decoder_start_token_id = tok.cls_token_id
        cfg.pad_token_id = tok.pad_token_id
        cfg.eos_token_id = tok.sep_token_id
    base.config.vocab_size = base.config.decoder.vocab_size
    model = PeftModel.from_pretrained(base, str(adapter)).to(device).eval()
    return model, processor


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image

    from trocr_nlp.htr import data_contract as DC
    from trocr_nlp.htr import model as Mh
    from trocr_nlp.htr import page_xml as PX
    from trocr_nlp.htr import segmentation as S
    from trocr_nlp.nlp import correction, evaluate_relative, lexicon, normalize

    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--adapter", default=str(ADAPTER_DEFAUT))
    ap.add_argument("--max-lignes", type=int, default=12)
    args = ap.parse_args()

    chemin = Path(args.image) if args.image else next((p for p in CANDIDATS_IMAGE if p.exists()), None)
    if not chemin or not chemin.exists():
        raise SystemExit("Image introuvable — télécharge une page Gallica dans data/gallica_page.jpg")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    page = Image.open(chemin).convert("RGB")
    page_np = np.array(page)
    print(f"Page Gallica : {chemin.name} {page.size} | device {device}")
    if page.width < 900:
        print("⚠ Image basse résolution — télécharger la version .highres de Gallica pour un vrai test.")

    # 1) Détection de colonnes (projection verticale : on coupe aux grandes gouttières).
    import cv2
    gris = cv2.cvtColor(page_np, cv2.COLOR_RGB2GRAY)
    binv = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    prof_v = binv.sum(axis=0).astype(float)
    seuil_v = 0.05 * prof_v.max()
    encre = prof_v > seuil_v
    colonnes, debut = [], None
    for x in range(len(encre) + 1):
        actif = encre[x] if x < len(encre) else False
        if actif and debut is None:
            debut = x
        elif not actif and debut is not None:
            if x - debut > page.width * 0.15:      # bande assez large = colonne de texte
                colonnes.append((debut, x))
            debut = None
    if not colonnes:
        colonnes = [(0, page.width - 1)]
    print(f"Colonnes détectées : {len(colonnes)}")

    # 2) Segmentation en lignes, colonne par colonne (polygones remis dans le repère page).
    lignes = []
    for (cx0, cx1) in colonnes:
        for l in S.segmenter_par_projection(page_np[:, cx0:cx1]):
            l["poly"] = [(x + cx0, y) for (x, y) in l["poly"]]
            l["baseline"] = [(x + cx0, y) for (x, y) in l["baseline"]]
            lignes.append(l)
    for i, l in enumerate(sorted(lignes, key=lambda l: (l["poly"][0][0], l["poly"][0][1]))):
        l["id"] = f"line_{i:04d}"
    # On garde les lignes les plus hautes (vraies lignes de texte) jusqu'à max-lignes.
    lignes = sorted(lignes, key=lambda l: l["poly"][2][1] - l["poly"][0][1], reverse=True)[: args.max_lignes]
    lignes = sorted(lignes, key=lambda l: (l["poly"][0][0], l["poly"][0][1]))
    print(f"Lignes segmentées retenues : {len(lignes)}")

    # 2) Transcription TrOCR+LoRA avec confiances/candidats (CPU ok sur ~12 lignes).
    print("Chargement du modèle (base + adaptateur LoRA)…")
    model, processor = charger_modele(Path(args.adapter), device)
    crops = []
    for l in lignes:
        (x0, y0), (x1, y1) = l["poly"][0], l["poly"][2]
        crops.append(Image.fromarray(page_np[y0:y1, x0:x1]))
    print("Transcription…")
    rich = Mh.transcrire_riche(model, processor, crops, device=device, batch_size=2)

    # 3) Mini data contract (validé jsonschema) — SANS vérité terrain.
    entrees = []
    for i, (l, r) in enumerate(zip(lignes, rich)):
        entrees.append(DC.construire_ligne(
            idx=i, texte=r["texte"], polygone=[list(p) for p in l["poly"]],
            confiance=r["conf"], confiance_char=r["conf_char"], candidats_char=r["cand_char"],
            image_source=f"Gallica (BnF) — {chemin.name}",
            metadonnees={"source": "gallica", "non_vu": True, "verite_terrain": False}))
        l["texte"], l["conf"] = r["texte"], r["conf"]
    doc = DC.construire_document(entrees, corpus="Gallica (BnF) — manuscrit non vu",
                                 modele="trocr-fr-lora (r=16)",
                                 train_sha256="11a7b277d73e53c540aba23fdd2f7533ea7068f790e16e4699a5d69fcc87c26c")
    DC.valider(doc)

    # 4) Volet 2 sans vérité terrain : normalisation + correction, CER RELATIF.
    brut = [e["texte"] for e in entrees]
    norm = [normalize.normaliser_cer(t) for t in brut]
    lex = lexicon.construire_lexique(norm, freq_min=2)
    corrige = [correction.corriger_ligne({**e, "texte": n}, lex)["texte"]
               for e, n in zip(entrees, norm)]
    courbe = evaluate_relative.courbe_evolution([("brut", brut), ("normalise", norm), ("corrige", corrige)])

    # 5) Artefacts.
    OUT = RACINE / "dataset_nlp" / "resultats_gallica"
    OUT.mkdir(parents=True, exist_ok=True)
    doc["volet2"] = {"corrige": corrige, "courbe_cer_relative": courbe}
    (OUT / "gallica_demo.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (RACINE / "segmentations" / "gallica_page.page.xml").write_bytes(
        PX.exporter_page_xml(lignes, chemin.name, largeur=page.width, hauteur=page.height))

    fig, ax = plt.subplots(figsize=(7.5, 10))
    ax.imshow(page_np)
    for l in lignes:
        poly = l["poly"]
        xs = [p[0] for p in poly] + [poly[0][0]]; ys = [p[1] for p in poly] + [poly[0][1]]
        ax.plot(xs, ys, "-", color="#b8860b", linewidth=1.8)
    ax.set_title(f"Gallica (non vu, sans vérité terrain) — {len(lignes)} lignes transcrites",
                 fontsize=11, color="#2b2b2b")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(RACINE / "paper" / "figures" / "gallica_page.png", dpi=140)
    plt.close(fig)

    print("\n=== Transcriptions (extraits, aucune vérité terrain) ===")
    for e, c in list(zip(entrees, corrige))[:8]:
        marque = "RELIRE" if e["needs_review"] else "ok"
        print(f"  [{e['confiance']:.2f} {marque}] {e['texte'][:64]}")
        if c != e["texte"]:
            print(f"        corrige -> {c[:64]}")
    print("\nCourbe CER relative :", [(x["version"], round(x["cer_vs_brut"] * 100, 2)) for x in courbe])
    tx = sum(e["needs_review"] for e in entrees) / len(entrees)
    print(f"needs_review : {tx*100:.0f}% | artefacts -> {OUT} | figures/gallica_page.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
