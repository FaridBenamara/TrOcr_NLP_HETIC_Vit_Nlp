"""Fine-tuning NER : CamemBERT (token-classification) sur un échantillon annoté BIO.

Illustre le point critique du brief : l'alignement des labels sur les sous-tokens
(word-pieces) avec ``-100`` pour les continuations. Produit une courbe de loss et
un F1 seqeval (attendu modeste vu la taille de l'échantillon — cela valide le
pipeline, pas un modèle de production).

Usage : python scripts/finetune_ner.py
Sorties : paper/figures/ner_loss.png, dataset_nlp/resultats/ner_finetune.json
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

RACINE = Path(__file__).resolve().parents[1]
MODELE = "almanach/camembert-base"
EPOCHS = 20
LR = 5e-5
SEED = 42


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from seqeval.metrics import classification_report, f1_score
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.manual_seed(SEED)

    ann = json.loads((RACINE / "dataset_nlp" / "ner_annotations.json").read_text(encoding="utf-8"))
    labels = ann["schema"]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    data = ann["data"]
    coupe = int(len(data) * 0.8)
    train, val = data[:coupe], data[coupe:]

    tok = AutoTokenizer.from_pretrained(MODELE)
    model = AutoModelForTokenClassification.from_pretrained(
        MODELE, num_labels=len(labels), id2label=id2label, label2id=label2id)

    def encoder(ex):
        enc = tok(ex["tokens"], is_split_into_words=True, truncation=True, return_tensors="pt")
        # Alignement -100 : 1er sous-token = label du mot, continuations = -100 (ignorées).
        aligne, precedent = [], None
        for wid in enc.word_ids():
            if wid is None:
                aligne.append(-100)
            elif wid != precedent:
                aligne.append(label2id[ex["labels"][wid]])
            else:
                aligne.append(-100)
            precedent = wid
        enc["labels"] = torch.tensor([aligne])
        return enc

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    pertes = []
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for ex in train:
            enc = encoder(ex)
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                        labels=enc["labels"])
            out.loss.backward()
            opt.step(); opt.zero_grad()
            total += float(out.loss)
        pertes.append(total / len(train))
        print(f"  epoch {epoch+1:02d}/{EPOCHS}  loss {pertes[-1]:.4f}", end="\r")

    # Évaluation seqeval sur le val
    model.eval()
    y_true, y_pred = [], []
    for ex in val:
        enc = encoder(ex)
        with torch.no_grad():
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        preds = logits.argmax(-1)[0].tolist()
        labs = enc["labels"][0].tolist()
        vt, vp = [], []
        for p, l in zip(preds, labs):
            if l != -100:
                vt.append(id2label[l]); vp.append(id2label[p])
        y_true.append(vt); y_pred.append(vp)
    f1 = float(f1_score(y_true, y_pred))
    rapport = classification_report(y_true, y_pred, digits=3, zero_division=0)

    # Courbe de loss
    FIG = RACINE / "paper" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(range(1, EPOCHS + 1), pertes, marker="o", color="#b8860b", linewidth=2)
    ax.set_title("Fine-tuning NER CamemBERT — courbe de loss", color="#2b2b2b", fontsize=11)
    ax.set_xlabel("Époque"); ax.set_ylabel("Loss (train)")
    for c in ("top", "right"):
        ax.spines[c].set_visible(False)
    ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG / "ner_loss.png", dpi=150); plt.close(fig)

    out = {"modele": MODELE, "epochs": EPOCHS, "lr": LR, "seed": SEED,
           "n_train": len(train), "n_val": len(val),
           "loss_finale": round(pertes[-1], 4), "f1_seqeval_val": round(f1, 3),
           "courbe_loss": [round(p, 4) for p in pertes]}
    p = RACINE / "dataset_nlp" / "resultats" / "ner_finetune.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sauvegarde du modèle fine-tuné (publiable sur le Hub Hugging Face).
    dossier_modele = RACINE / "models" / "camembert-ner-medieval"
    dossier_modele.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dossier_modele)
    tok.save_pretrained(dossier_modele)

    print(f"\n\nFine-tuning terminé. loss {pertes[0]:.3f} -> {pertes[-1]:.3f} | F1 seqeval (val) = {f1:.3f}")
    print(rapport)
    print("Figures/artefacts :", FIG / "ner_loss.png", "|", p)
    print("Modèle sauvegardé :", dossier_modele)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
