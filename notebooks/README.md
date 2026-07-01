# notebooks/ — exécutions Colab (A100), sorties incluses

Ces notebooks ont été **exécutés sur Google Colab (A100)** et sont versionnés **avec leurs
sorties** : ils servent de preuve d'exécution des runs GPU du Volet 1.

## `volet1_entrainement_colab.ipynb`
Le run d'entraînement complet :
- chargement de **CATMuS Medieval** filtré français (`L-Fre*`) — 49 201 / 2 712 / 4 135 lignes ;
- **baseline TrOCR sans fine-tuning** : CER 76,7 % (hallucine de l'anglais moderne) ;
- **fine-tuning TrOCR + LoRA** (r=16, α=32, 0,63 % des paramètres, ~50 min A100, seed 42),
  sauvegarde de l'adaptateur sur Drive (`save_embedding_layers=False`) ;
- première évaluation (échantillon n=500) : CER 13,46 % ;
- génération du **data contract** (300 lignes, confiance + candidats par caractère) ;
- **calibration du seuil `needs_review`** (corrélation conf/CER = −0,775 → seuil 0,70) ;
- démo page entière + test de généralisation (Codex Manesse, gothique allemande non vue).

## `volet1_eval_test_complet_colab.ipynb`
L'évaluation finale sur le **test scellé complet** :
- rechargement du modèle depuis Drive (base publique + adaptateur LoRA) ;
- **CER 14,51 % · IC95 % bootstrap [14,19 ; 14,85] · WER 44,28 %** sur les **4 135 lignes** —
  les chiffres officiels du projet (visibles dans les sorties de la cellule 3) ;
- génération du **data contract élargi** `dataset_nlp_full.json` (1 500 lignes,
  `needs_review` 8,9 %).

> Le pipeline pérenne vit dans `src/trocr_nlp/` (modules testés) et la CLI `trocr` ;
> ces notebooks documentent les exécutions GPU historiques qui ont produit le modèle
> publié et les métriques rapportées dans l'article.
