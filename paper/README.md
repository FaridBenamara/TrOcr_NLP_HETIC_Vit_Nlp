# Article scientifique

`article.tex` — article reproductible (structure : résumé, introduction, état de l'art,
données, méthodes, résultats, discussion, conclusion, bibliographie).

## Compilation
```bash
pdflatex article.tex && pdflatex article.tex   # 2 passes (références)
```
Ou coller le source dans Overleaf. Aucune classe externe requise (article standard).

**Statut : complet** — résultats sur le test scellé complet (CER 14,51 %), segmentation
IoU 0,792, fine-tuning NER (F1 0,741), 5 figures générées depuis les vraies données
(`make_figures.py`, `finetune_ner.py`, `eval_segmentation.py`), annexes incluses.
