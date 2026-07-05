"""EDA du data contract (brief NLP §1) + courbe CER par règle de normalisation (§2).

Produit les chiffres exigés par le brief :
- distribution des confiances, taux ``needs_review`` ;
- longueur moyenne/médiane des lignes ;
- nombre d'abréviations résiduelles (⁊, ꝑ, tilde nasal…) ;
- **CER relatif après CHAQUE règle de normalisation** (NFC, u/v, i/j, s long,
  espaces), puis après correction — la « courbe d'évolution » sans vérité terrain.

Usage : python scripts/eda_contract.py [--input dataset_nlp/dataset_nlp.json]
Sortie : dataset_nlp/resultats/eda.json (+ affichage console)
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))


def main() -> int:
    from trocr_nlp.nlp import correction, evaluate_relative, lexicon, normalize

    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(RACINE / "dataset_nlp" / "dataset_nlp.json"))
    args = ap.parse_args()

    doc = json.loads(Path(args.input).read_text(encoding="utf-8"))
    lignes = doc["lignes"]
    textes = [l["texte"] for l in lignes]
    confs = [l["confiance"] for l in lignes]

    # --- EDA de base (brief §1) --------------------------------------------------
    longueurs = [len(t) for t in textes]
    abrev = [normalize.compter_abreviations_residuelles(t) for t in textes]
    eda = {
        "n_lignes": len(lignes),
        "longueur_moyenne": round(st.mean(longueurs), 1),
        "longueur_mediane": st.median(longueurs),
        "longueur_min_max": [min(longueurs), max(longueurs)],
        "confiance_moyenne": round(st.mean(confs), 3),
        "confiance_mediane": round(st.median(confs), 3),
        "taux_needs_review": round(sum(l["needs_review"] for l in lignes) / len(lignes), 3),
        "abreviations_residuelles_total": sum(abrev),
        "abreviations_par_ligne_moyenne": round(st.mean(abrev), 2),
        "lignes_avec_abreviations": sum(1 for a in abrev if a > 0),
    }

    # --- Courbe CER par règle (brief §2 : « avant/après chaque étape ») -----------
    noms = ["brut"] + [f"+{nom}" for nom, _ in normalize.ETAPES_CER] + ["+correction"]
    versions_par_regle = [normalize.normaliser_cumulatif(t) for t in textes]
    versions = []
    for i, nom in enumerate(noms[:-1]):                       # brut + chaque règle cumulée
        versions.append((nom, [v[i][1] for v in versions_par_regle]))
    norm = versions[-1][1]
    lex = lexicon.construire_lexique(norm, freq_min=2)
    corrige = [correction.corriger_ligne({**l, "texte": n}, lex)["texte"]
               for l, n in zip(lignes, norm)]
    versions.append(("+correction", corrige))
    courbe = evaluate_relative.courbe_evolution(versions)
    eda["courbe_cer_par_regle"] = [
        {"etape": c["version"], "cer_vs_brut_pct": round(c["cer_vs_brut"] * 100, 3),
         "apport_propre_pct": round(c["cer_vs_precedent"] * 100, 3)} for c in courbe
    ]

    out = RACINE / "dataset_nlp" / "resultats" / "eda.json"
    out.write_text(json.dumps(eda, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"EDA ({len(lignes)} lignes) -> {out}")
    print(f"  longueur moyenne {eda['longueur_moyenne']} car. (méd. {eda['longueur_mediane']}) | "
          f"confiance moy. {eda['confiance_moyenne']} | review {eda['taux_needs_review']*100:.1f}%")
    print(f"  abréviations résiduelles : {eda['abreviations_residuelles_total']} "
          f"({eda['lignes_avec_abreviations']} lignes concernées)")
    print("  CER relatif par règle (vs brut | apport propre) :")
    for c in eda["courbe_cer_par_regle"]:
        print(f"    {c['etape']:<12} {c['cer_vs_brut_pct']:6.3f}% | {c['apport_propre_pct']:6.3f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
