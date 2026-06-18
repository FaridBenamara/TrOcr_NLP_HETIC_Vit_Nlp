"""CLI Volet 2 — applique le pipeline NLP sur un data contract JSON.

Exemples :
    trocr-nlp --input dataset_nlp/dataset_nlp.json --output outputs/nlp
    trocr-nlp --input dataset_nlp/dataset_nlp.json --gazetteer dataset_nlp/gazetteer.json
    trocr-nlp --input dataset_nlp/dataset_nlp.json --mlm            # re-scoring CamemBERT
    trocr-nlp --input dataset_nlp/dataset_nlp.json --llm anthropic  # correction Claude (clé requise)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..nlp import pipeline


def _correction_llm(args: argparse.Namespace, synth: dict) -> None:
    """Passe finale de correction générative par LLM sur le texte déjà corrigé.

    Lit ``transcriptions_corrigees.json`` produit par le pipeline, envoie au plus
    ``--llm-max`` lignes au fournisseur (Claude par défaut) et écrit
    ``transcriptions_llm.json``. Opt-in : données envoyées à un service externe.
    """
    from ..nlp import llm_correction

    corrige = json.loads((Path(args.output) / "transcriptions_corrigees.json").read_text(encoding="utf-8"))
    textes = [l.get("texte_corrige", l["texte"]) for l in corrige["lignes"]][: args.llm_max]
    kwargs = {"model": args.llm_model} if args.llm_model else {}
    print(f"Correction générative via '{args.llm}' — {len(textes)} lignes envoyées à l'API…")
    appeler = llm_correction.construire_appel(args.llm, **kwargs)
    resultats = llm_correction.corriger_llm(textes, appeler)
    n_mod = sum(1 for r in resultats if r["modifie"])
    sortie = Path(args.output) / "transcriptions_llm.json"
    sortie.write_text(
        json.dumps({"fournisseur": args.llm, "n_modifiees": n_mod, "corrections": resultats},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  LLM : {n_mod}/{len(resultats)} lignes modifiées -> {sortie}")


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée ``trocr-nlp``."""
    ap = argparse.ArgumentParser(description="Pipeline NLP (Volet 2) sur le data contract HTR.")
    ap.add_argument("--input", required=True, help="Chemin du dataset_nlp.json (data contract).")
    ap.add_argument("--output", default="outputs/nlp", help="Dossier de sortie des artefacts.")
    ap.add_argument("--gazetteer", default=None, help="JSON {type: [formes]} d'entités connues (optionnel).")
    ap.add_argument("--seuil", type=float, default=0.70, help="Seuil de confiance pour la correction caractère.")
    ap.add_argument("--no-validate", action="store_true", help="Ne pas valider le schéma jsonschema.")
    ap.add_argument("--mlm", action="store_true",
                    help="Re-scoring contextuel des candidats par un MLM CamemBERT (torch requis).")
    ap.add_argument("--mlm-model", default="almanach/camembert-base", help="Modèle MLM HuggingFace.")
    ap.add_argument("--llm", choices=["anthropic", "gemini", "openai"], default=None,
                    help="Correction générative finale par LLM (anthropic=Claude recommandé ; "
                         "clé API requise, données envoyées à un service externe).")
    ap.add_argument("--llm-model", default=None, help="Nom du modèle LLM (défaut selon fournisseur).")
    ap.add_argument("--llm-max", type=int, default=30,
                    help="Nb max de lignes envoyées au LLM (limites de débit du free tier).")
    args = ap.parse_args(argv)

    doc = json.loads(Path(args.input).read_text(encoding="utf-8"))
    gazetteer = None
    if args.gazetteer:
        brut = json.loads(Path(args.gazetteer).read_text(encoding="utf-8"))
        gazetteer = {t: set(formes) for t, formes in brut.items()}

    scorer = None
    if args.mlm:
        from ..nlp import correction
        print(f"Chargement du MLM {args.mlm_model} (peut être lent sur CPU)…")
        scorer = correction.construire_scorer_mlm(args.mlm_model)

    synth = pipeline.executer(
        doc, gazetteer=gazetteer, seuil_confiance=args.seuil,
        valider_schema=not args.no_validate, sortie_dir=args.output, scorer=scorer,
    )

    if args.llm:
        _correction_llm(args, synth)

    print("=== Volet 2 — synthèse NLP ===")
    print(f"  lignes traitées      : {synth['n_lignes']}")
    print(f"  lignes corrigées     : {synth['n_lignes_corrigees']}")
    print(f"  entités / relations  : {synth['n_entites']} / {synth['n_relations']}")
    print("  courbe CER relative  :")
    for etape in synth["courbe_cer"]:
        print(f"    {etape['version']:<10} vs brut {etape['cer_vs_brut']*100:5.2f}%"
              f"  vs préc. {etape['cer_vs_precedent']*100:5.2f}%")
    print(f"  graphe               : {synth['stats_graphe']}")
    if "fichiers" in synth:
        print("  artefacts écrits     :")
        for k, v in synth["fichiers"].items():
            print(f"    {k:<10}: {v}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
