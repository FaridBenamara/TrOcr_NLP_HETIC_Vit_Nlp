"""CLI Volet 2 — applique le pipeline NLP sur un data contract JSON.

Exemple :
    trocr-nlp --input dataset_nlp/dataset_nlp.json --output outputs/nlp
    trocr-nlp --input dataset_nlp/dataset_nlp.json --gazetteer gazetteer.json --seuil 0.75
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..nlp import pipeline


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée ``trocr-nlp``."""
    ap = argparse.ArgumentParser(description="Pipeline NLP (Volet 2) sur le data contract HTR.")
    ap.add_argument("--input", required=True, help="Chemin du dataset_nlp.json (data contract).")
    ap.add_argument("--output", default="outputs/nlp", help="Dossier de sortie des artefacts.")
    ap.add_argument("--gazetteer", default=None, help="JSON {type: [formes]} d'entités connues (optionnel).")
    ap.add_argument("--seuil", type=float, default=0.70, help="Seuil de confiance pour la correction caractère.")
    ap.add_argument("--no-validate", action="store_true", help="Ne pas valider le schéma jsonschema.")
    args = ap.parse_args(argv)

    doc = json.loads(Path(args.input).read_text(encoding="utf-8"))
    gazetteer = None
    if args.gazetteer:
        brut = json.loads(Path(args.gazetteer).read_text(encoding="utf-8"))
        gazetteer = {t: set(formes) for t, formes in brut.items()}

    synth = pipeline.executer(
        doc, gazetteer=gazetteer, seuil_confiance=args.seuil,
        valider_schema=not args.no_validate, sortie_dir=args.output,
    )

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
