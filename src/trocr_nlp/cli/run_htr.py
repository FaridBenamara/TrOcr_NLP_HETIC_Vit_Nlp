"""CLI Volet 1 — pipeline HTR TrOCR+LoRA piloté par configs/config.yaml.

Sous-commandes :
    trocr prepare   --config configs/config.yaml     # charge CATMuS FR, EDA, SHA-256
    trocr train     --config configs/config.yaml     # fine-tuning TrOCR + LoRA
    trocr evaluate  --config configs/config.yaml --adapter <dir>   # CER/WER + IC bootstrap
    trocr contract  --config configs/config.yaml --adapter <dir>   # génère dataset_nlp.json

Les dépendances lourdes (torch/transformers/datasets) sont importées à l'appel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..htr import data as htr_data
from ..htr import data_contract as dc
from ..htr import metrics as M
from ..htr.seeds import fixer_seeds


def charger_config(chemin: str) -> dict[str, Any]:
    """Charge la configuration YAML (dataset, modèle, entraînement, éval)."""
    import yaml
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


# ── prepare ──────────────────────────────────────────────────────────────────

def cmd_prepare(cfg: dict[str, Any]) -> int:
    """Charge CATMuS français, affiche l'EDA et scelle le train (SHA-256)."""
    import collections
    fixer_seeds(cfg.get("seed", 42))
    ds = htr_data.charger_catmus_francais(cfg["data"]["repo"])
    print("Tailles :", {sp: len(ds[sp]) for sp in ds})
    print("Siècles :", dict(sorted(collections.Counter(ds["train"]["century"]).items())))
    sha = htr_data.sha256_split(ds["train"]["text"], ds["train"]["shelfmark"])
    print("train SHA-256 :", sha)
    Path(cfg["data"].get("manifest", "data/manifest.json")).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["data"].get("manifest", "data/manifest.json")).write_text(
        json.dumps({"tailles": {sp: len(ds[sp]) for sp in ds}, "train_sha256": sha},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


# ── train ────────────────────────────────────────────────────────────────────

def cmd_train(cfg: dict[str, Any]) -> int:
    """Fine-tune TrOCR + LoRA sur CATMuS français et sauve l'adaptateur."""
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    from ..htr import model as Mh

    fixer_seeds(cfg.get("seed", 42))
    ds = htr_data.charger_catmus_francais(cfg["data"]["repo"])
    m = cfg["model"]
    model, processor = Mh.construire_trocr_lora(
        model_id=m.get("base", "microsoft/trocr-base-handwritten"),
        r=m.get("lora_r", 16), lora_alpha=m.get("lora_alpha", 32),
    )
    t = cfg["train"]
    val = ds["validation"].shuffle(seed=cfg.get("seed", 42)).select(range(t.get("n_val", 300)))
    args = Seq2SeqTrainingArguments(
        output_dir=t.get("output_dir", "ckpts"), num_train_epochs=t.get("epochs", 3),
        per_device_train_batch_size=t.get("batch", 16), per_device_eval_batch_size=t.get("batch", 16),
        learning_rate=float(t.get("lr", 1e-4)), warmup_ratio=t.get("warmup", 0.05),
        eval_strategy="steps", eval_steps=t.get("eval_steps", 1500), save_strategy="no",
        logging_steps=100, predict_with_generate=True, generation_max_length=128,
        bf16=t.get("bf16", True), report_to="none", remove_unused_columns=False,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=ds["train"], eval_dataset=val,
        data_collator=Mh.collate_factory(processor),
        compute_metrics=Mh.metrics_factory(processor.tokenizer),
    )
    trainer.train()
    Mh.sauver_adaptateurs(model, processor, t.get("save_dir", "trocr-fr-lora"))
    print("Adaptateur sauvegardé ->", t.get("save_dir", "trocr-fr-lora"))
    return 0


# ── evaluate ─────────────────────────────────────────────────────────────────

def _charger_lora(adapter_dir: str, base_id: str, device: str):
    from peft import PeftModel
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    processor = TrOCRProcessor.from_pretrained(adapter_dir)
    base = VisionEncoderDecoderModel.from_pretrained(base_id)
    tok = processor.tokenizer
    for c in (base.config, base.generation_config):
        c.decoder_start_token_id = tok.cls_token_id
        c.pad_token_id = tok.pad_token_id
        c.eos_token_id = tok.sep_token_id
    base.config.vocab_size = base.config.decoder.vocab_size
    return PeftModel.from_pretrained(base, adapter_dir).to(device).eval(), processor


def cmd_evaluate(cfg: dict[str, Any], adapter: str) -> int:
    """Évalue l'adaptateur sur le test scellé : CER/WER + IC bootstrap + journal."""
    import torch

    from ..htr import model as Mh
    fixer_seeds(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = htr_data.charger_catmus_francais(cfg["data"]["repo"])
    e = cfg.get("eval", {})
    n = e.get("n_test", 500)
    test = ds["test"].shuffle(seed=cfg.get("seed", 42)).select(range(n))
    model, processor = _charger_lora(adapter, cfg["model"].get("base", "microsoft/trocr-base-handwritten"), device)
    refs = [htr_data.nettoyer_texte(t) for t in test["text"]]
    preds = Mh.transcrire(model, processor, test["im"], device=device, batch_size=e.get("batch", 16))
    ic = M.bootstrap_ic_cer(refs, preds, n_resamples=e.get("bootstrap", 1000), seed=cfg.get("seed", 42))
    wer = M.wer(refs, preds)
    print(f"CER {ic['cer']*100:.2f}%  IC95%[{ic['ic_bas']*100:.2f},{ic['ic_haut']*100:.2f}]  WER {wer*100:.2f}%")
    Path("experiments").mkdir(exist_ok=True)
    with open("experiments/journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"run": "evaluate", "n": n, "cer": round(ic["cer"], 4),
                            "ic95": [round(ic["ic_bas"], 4), round(ic["ic_haut"], 4)],
                            "wer": round(wer, 4)}, ensure_ascii=False) + "\n")
    return 0


# ── contract ─────────────────────────────────────────────────────────────────

def cmd_contract(cfg: dict[str, Any], adapter: str) -> int:
    """Génère le data contract dataset_nlp.json (texte + confiances + candidats)."""
    import torch

    from ..htr import model as Mh
    fixer_seeds(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = htr_data.charger_catmus_francais(cfg["data"]["repo"])
    subset = ds["test"].select(range(cfg.get("contract", {}).get("n", 300)))
    model, processor = _charger_lora(adapter, cfg["model"].get("base", "microsoft/trocr-base-handwritten"), device)
    rich = Mh.transcrire_riche(model, processor, subset["im"], device=device)
    sha = htr_data.sha256_split(ds["train"]["text"], ds["train"]["shelfmark"])

    lignes = []
    for idx, (ex, r) in enumerate(zip(subset, rich)):
        w, h = ex["im"].size
        lignes.append(dc.construire_ligne(
            idx=idx, texte=r["texte"], polygone=[[0, 0], [w, 0], [w, h], [0, h]],
            confiance=r["conf"], confiance_char=r["conf_char"], candidats_char=r["cand_char"],
            image_source=ex["shelfmark"], metadonnees={"siecle": ex["century"], "script_type": ex["script_type"]}))
    doc = dc.construire_document(lignes, corpus="CATMuS Medieval (français)",
                                 modele=f"trocr-fr-lora (r={cfg['model'].get('lora_r', 16)})", train_sha256=sha)
    dc.valider(doc)
    p = dc.ecrire(doc, cfg.get("contract", {}).get("out", "dataset_nlp/dataset_nlp.json"))
    print(f"data contract validé -> {p} ({len(lignes)} lignes)")
    return 0


# ── dispatcher ───────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    """Point d'entrée ``trocr`` (Volet 1)."""
    ap = argparse.ArgumentParser(prog="trocr", description="Pipeline HTR TrOCR+LoRA (Volet 1).")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--adapter", default=None, help="Dossier de l'adaptateur LoRA (evaluate/contract).")
    ap.add_argument("commande", choices=["prepare", "train", "evaluate", "contract"])
    args = ap.parse_args(argv)
    cfg = charger_config(args.config)

    if args.commande == "prepare":
        return cmd_prepare(cfg)
    if args.commande == "train":
        return cmd_train(cfg)
    adapter = args.adapter or cfg["train"].get("save_dir", "trocr-fr-lora")
    if args.commande == "evaluate":
        return cmd_evaluate(cfg, adapter)
    return cmd_contract(cfg, adapter)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
