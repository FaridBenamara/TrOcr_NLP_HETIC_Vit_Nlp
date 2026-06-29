---
license: mit
language:
- fr
library_name: transformers
base_model: almanach/camembert-base
pipeline_tag: token-classification
tags:
- ner
- token-classification
- camembert
- medieval
- old-french
- digital-humanities
metrics:
- f1
model-index:
- name: camembert-ner-medieval-2026
  results:
  - task:
      type: token-classification
      name: Named Entity Recognition (BIO)
    dataset:
      name: Annotations manuelles vieux/moyen français (~200 tokens)
      type: custom
    metrics:
    - type: f1
      value: 0.741
      name: F1 seqeval (validation)
---

# CamemBERT NER — vieux/moyen français (PER · LOC · TITLE)

Fine-tuning de [`almanach/camembert-base`](https://huggingface.co/almanach/camembert-base)
en **token-classification** (schéma **BIO** : `O`, `B/I-PER`, `B/I-LOC`, `B/I-TITLE`)
pour la reconnaissance d'entités dans des transcriptions de manuscrits médiévaux français.

Projet **MD5** — Master Data/IA, HETIC (Vision par ordinateur & NLP). Compagnon du
modèle HTR [`FaridBenamara/trocr-catmus-french-2026`](https://huggingface.co/FaridBenamara/trocr-catmus-french-2026).

## ⚠️ Portée (à lire avant usage)

Ce modèle est entraîné sur un **petit échantillon annoté manuellement (22 phrases,
~200 tokens)** de vieux/moyen français. Il **valide le pipeline complet de
fine-tuning** (alignement des labels sur les sous-tokens avec `-100`, évaluation
seqeval) mais n'est **pas un modèle de production** : pour un usage réel, ré-entraîner
sur un jeu annoté plus large (et idéalement sur des transcriptions OCR bruitées).

## Résultats (validation, seqeval)

| Type | F1 |
|---|---|
| **micro** | **0,741** |
| LOC | 0,857 |
| PER | 0,714 |
| TITLE | 0,667 |

Convergence : loss 1,71 → 0,19 en 20 époques (lr 5e-5, seed 42).

## Utilisation

```python
from transformers import pipeline

ner = pipeline("token-classification",
               model="FaridBenamara/camembert-ner-medieval-2026",
               aggregation_strategy="simple")
print(ner("li rois Artus tint sa cort a Logres"))
# → Artus (PER), rois (TITLE), Logres (LOC)
```

## Schéma d'annotation

`TITLE` capture les titres de dignité fréquents dans les textes médiévaux
(roi, conte, dux, evesque, dame…), en plus des classiques `PER` / `LOC`.

## Citation

```bibtex
@misc{camembert_ner_medieval_2026,
  title  = {CamemBERT NER pour transcriptions de manuscrits médiévaux français},
  author = {Benamara, Farid and Megrad, Ouassim and Touat, Abdennour and Sellani, Khaled},
  year   = {2026},
  note   = {Master Data/IA, HETIC — Projet MD5},
  howpublished = {Hugging Face Hub}
}
```
