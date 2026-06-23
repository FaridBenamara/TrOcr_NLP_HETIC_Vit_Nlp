"""Publie l'adaptateur TrOCR+LoRA sur le Hugging Face Hub.

Prérequis :
    pip install huggingface_hub
    - un compte Hugging Face + un token WRITE (https://huggingface.co/settings/tokens)
    - renseigner HF_TOKEN dans .env (ou variable d'environnement)

Exemple :
    python scripts/publish_hf.py \
        --adapter "C:/Users/sarah/Downloads/htr-catmus-french-2026/trocr-fr-lora-final" \
        --repo-id VOTRE_USER/trocr-catmus-french-2026

Le script crée le dépôt (s'il n'existe pas), y copie la model card
(huggingface/README.md) et téléverse l'adaptateur (adapter_model.safetensors,
adapter_config.json, tokenizer/processor).
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
CARTE_DEFAUT = RACINE / "huggingface" / "README.md"


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(RACINE / ".env")
    except ImportError:
        pass
    try:
        from huggingface_hub import create_repo, upload_folder
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("pip install huggingface_hub") from exc

    ap = argparse.ArgumentParser(description="Publie l'adaptateur TrOCR+LoRA sur HuggingFace.")
    ap.add_argument("--adapter", required=True, help="Dossier de l'adaptateur LoRA (+ processor).")
    ap.add_argument("--repo-id", default=os.environ.get("HF_MODEL_ID"),
                    help="Identifiant du dépôt HF (ex. user/trocr-catmus-french-2026). "
                         "Défaut : variable d'env HF_MODEL_ID.")
    ap.add_argument("--card", default=str(CARTE_DEFAUT), help="Model card à publier (README).")
    ap.add_argument("--private", action="store_true", help="Créer le dépôt en privé.")
    args = ap.parse_args(argv)

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN manquant (mets-le dans .env ou en variable d'environnement).")
    if not args.repo_id:
        raise SystemExit("--repo-id manquant (ou HF_MODEL_ID dans .env).")

    adapter = Path(args.adapter)
    if not (adapter / "adapter_model.safetensors").exists():
        raise SystemExit(f"adapter_model.safetensors introuvable dans {adapter}")

    print(f"Création/accès du dépôt : {args.repo_id}")
    create_repo(args.repo_id, token=token, repo_type="model",
                private=args.private, exist_ok=True)

    # Copie la model card dans le dossier de l'adaptateur, puis téléverse tout le dossier.
    shutil.copy(args.card, adapter / "README.md")
    print(f"Téléversement de {adapter} …")
    upload_folder(folder_path=str(adapter), repo_id=args.repo_id, repo_type="model", token=token)

    url = f"https://huggingface.co/{args.repo_id}"
    print(f"✅ Publié : {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
