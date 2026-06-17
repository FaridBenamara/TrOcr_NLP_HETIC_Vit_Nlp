"""Génère les figures de l'article depuis les vraies données (data contract + Volet 2).

Usage : python paper/make_figures.py
Sorties : paper/figures/*.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
FIG = RACINE / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ACCENT = "#b8860b"   # or médiéval
ENCRE = "#2b2b2b"
GRILLE = "#d9d9d9"


def _style(ax):
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.spines["left"].set_color(GRILLE)
    ax.spines["bottom"].set_color(GRILLE)
    ax.tick_params(colors=ENCRE, labelsize=9)
    ax.yaxis.grid(True, color=GRILLE, linewidth=0.7)
    ax.set_axisbelow(True)


def main() -> int:
    from trocr_nlp.viz import dashboard as D

    doc = json.loads((RACINE / "dataset_nlp" / "dataset_nlp.json").read_text(encoding="utf-8"))
    stats = D.stats_confiance(doc)
    res = D.traiter(doc, seuil=0.70)

    # 1) Histogramme de confiance
    fig, ax = plt.subplots(figsize=(6, 3.6))
    cles = list(stats["histogramme"].keys())
    vals = list(stats["histogramme"].values())
    ax.bar(cles, vals, color=ACCENT, width=0.62)
    for x, v in zip(cles, vals):
        ax.text(x, v + max(vals) * 0.01, str(v), ha="center", va="bottom", fontsize=9, color=ENCRE)
    ax.set_title("Distribution de la confiance par ligne", color=ENCRE, fontsize=11)
    ax.set_ylabel("Nombre de lignes")
    _style(ax)
    fig.tight_layout(); fig.savefig(FIG / "confiance_hist.png", dpi=150); plt.close(fig)

    # 2) Courbe CER relative (apport de chaque étape)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    noms = [e["version"] for e in res["courbe_cer"]]
    ycer = [e["cer_vs_brut"] * 100 for e in res["courbe_cer"]]
    ax.plot(noms, ycer, marker="o", color=ACCENT, linewidth=2)
    for x, y in zip(noms, ycer):
        ax.text(x, y + 0.15, f"{y:.2f}%", ha="center", fontsize=9, color=ENCRE)
    ax.set_title("CER relatif au texte brut (sans vérité terrain)", color=ENCRE, fontsize=11)
    ax.set_ylabel("CER vs brut (%)")
    _style(ax)
    fig.tight_layout(); fig.savefig(FIG / "cer_relatif.png", dpi=150); plt.close(fig)

    # 3) Types d'entités
    import collections
    comptes = collections.Counter(e["type"] for e in res["entites"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    types = list(comptes.keys()); n = list(comptes.values())
    ax.bar(types, n, color=ENCRE, width=0.6)
    for x, v in zip(types, n):
        ax.text(x, v + max(n) * 0.01, str(v), ha="center", va="bottom", fontsize=9, color=ENCRE)
    ax.set_title("Entités reconnues par type (NER par règles)", color=ENCRE, fontsize=11)
    ax.set_ylabel("Occurrences")
    _style(ax)
    fig.tight_layout(); fig.savefig(FIG / "entites_types.png", dpi=150); plt.close(fig)

    print("Figures écrites dans", FIG)
    print("  confiance moyenne :", round(stats["confiance_moyenne"], 3),
          "| needs_review :", f"{stats['taux_review']*100:.1f}%")
    print("  courbe CER :", [(e["version"], round(e["cer_vs_brut"] * 100, 2)) for e in res["courbe_cer"]])
    print("  entités :", dict(comptes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
