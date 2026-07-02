# TrOcr_NLP_HETIC — Transcription & analyse de manuscrits médiévaux français

Pipeline **de bout en bout** pour le français médiéval (XIIIᵉ s., gothique *textualis*),
du **pixel au sens** : image de manuscrit → transcription localisée et calibrée (HTR)
→ analyse linguistique (normalisation, entités, relations, graphe, TEI).

Projet **MD5** — Master Data/IA, HETIC — Modules *Vision par ordinateur* + *NLP*.
Corpus : **CATMuS Medieval** (sous-ensemble français).

📄 **Article : [`Rapport_Scientifique.pdf`](Rapport_Scientifique.pdf)** (source LaTeX dans [`paper/`](paper/)) ·
🤗 Modèles : [HTR](https://huggingface.co/FaridBenamara/trocr-catmus-french-2026) · [NER](https://huggingface.co/FaridBenamara/camembert-ner-medieval-2026) ·
📦 Data contracts : [`dataset_nlp.json`](dataset_nlp/dataset_nlp.json) (300 l.) & [`dataset_nlp_full.json`](dataset_nlp/dataset_nlp_full.json) (1 500 l., validés jsonschema)

```
 Volet 1 — CV / HTR                                Volet 2 — NLP
 ┌───────────┐  ┌──────────────┐  ┌──────────┐     ┌───────────────┐  ┌──────────────┐
 │ page      │→ │ prétraitement│→ │ TrOCR+   │  →  │ normalisation │→ │ NER / POS    │
 │ (TIFF/JPG)│  │ deskew·CLAHE·│  │ LoRA     │  ┌─▶│ + correction  │  │ relations    │
 │           │  │ Sauvola      │  │ (ViT+dec)│  │  │ guidée conf.  │  │ graphe · TEI │
 └───────────┘  └──────────────┘  └────┬─────┘  │  └───────────────┘  └──────────────┘
                                  data contract JSON (texte + confiance/candidats par caractère)
```

## Résultats

**Volet 1 (HTR)** — test scellé CATMuS FR **complet, n=4135** :

| Indicateur | Valeur | Seuil brief | Statut |
|---|---|---|---|
| CER | **14,51 %** · IC95 % [14,19 ; 14,85] | < 15 % | ✅ |
| WER | 44,28 % | < 25 % | ⚠️ axe d'amélioration |
| Lignes `needs_review` (seuil 0,70) | 8,9–18,7 % | < 20 % | ✅ |
| **IoU segmentation** (page réelle, 8 lignes CATMuS) | **0,792** | > 0,75 | ✅ |
| Baseline sans fine-tuning | 76,7 % | — | ÷5,3 |

**Volet 2 (NLP)** — exécuté sur les **300 lignes réelles** du data contract :

| Étape | Chiffre réel |
|---|---|
| Lignes corrigées (normalisation + correction guidée par confiance) | 244 / 300 |
| CER relatif au brut (apport cumulé) | +NFC/règles 0,02 % → +correction **6,80 %** (7,95 % avec MLM) |
| Entités (NER règles / modèle médiéval pré-entraîné) | 139 (PER 127, TITLE 12) / 10 (9 PER, 1 LOC) |
| **Fine-tuning NER CamemBERT** (BIO, alignement −100) | loss 1,71→0,19 · **F1 seqeval 0,741** (LOC 0,857 · PER 0,714 · TITLE 0,667) |
| POS + lemmes (stanza `fro`, ancien français) | 30 lignes annotées (VERB 56, NOUN 47, ADV 37…) |
| Artefacts | `corpus.tei.xml`, `graphe.graphml`, transcriptions corrigées, POS, NER, synthèse |

![CER relatif](paper/figures/cer_relatif.png)

Chaîne : normalisation par règles (NFC, u/v, i/j, s long, abréviations), **correction guidée
par la confiance** exploitant les `candidats_char` du HTR, NER BIO (PER/LOC/DATE/ORG/TITLE),
relations par règles, graphe NetworkX, export **TEI-XML**, évaluation **relative** (sans vérité terrain).

Deux passes de correction avancée sont opérationnelles (« règles d'abord, IA ensuite ») :
**CamemBERT MLM** (`trocr-nlp --mlm`, re-scoring contextuel des candidats) et **LLM génératif**
(`trocr-nlp --llm gemini` / `anthropic`) pour les erreurs résiduelles.

> Limite assumée : la correction est **agressive** (244/300) car le lexique est auto-construit
> sur la sortie HTR bruitée ; un lexique curé ou un re-scoring MLM améliorerait la précision.
> La NER par règles est bruitée (F1 modeste attendu) — le fine-tuning CamemBERT médiéval est la suite.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # (Windows : .venv\Scripts\activate)
pip install -e ".[dev,nlp]"     # cœur CPU + tests + NLP (POS, seqeval)
pip install -e ".[train]"       # + TrOCR/LoRA (transformers 4.46.3, datasets 3.1.0, peft…)
pip install -e ".[viz]"         # + dashboard Streamlit
pip install -e ".[llm]"         # + correction générative (Claude/Gemini/OpenAI, clé via .env)
pip install -e ".[kraken]"      # + segmentation Kraken BLLA (optionnel)
```

## Utilisation

### Volet 2 — NLP (tourne sans GPU, dès l'installation)

```bash
trocr-nlp --input dataset_nlp/dataset_nlp.json \
          --gazetteer dataset_nlp/gazetteer.json \
          --output outputs/nlp --seuil 0.70
```
Produit : transcriptions corrigées, entités/relations, `corpus.tei.xml`, `graphe.graphml`,
et la **courbe CER relative** (brut → normalisé → corrigé).

### Volet 1 — HTR (GPU : Colab A100 ou local)

```bash
trocr prepare  --config configs/config.yaml                 # CATMuS FR, EDA, SHA-256
trocr train    --config configs/config.yaml                 # fine-tuning TrOCR + LoRA
trocr evaluate --config configs/config.yaml --adapter trocr-fr-lora   # CER/WER + IC bootstrap
trocr contract --config configs/config.yaml --adapter trocr-fr-lora   # génère dataset_nlp.json
```

### Dashboard interactif (démonstration)

```bash
pip install -e ".[viz]"
streamlit run src/trocr_nlp/viz/dashboard.py
```
Charge le data contract, montre la distribution de confiance, les transcriptions
surlignées, la normalisation → correction, les entités/relations, le graphe et un
extrait TEI — en direct sur les vraies données.

### Publier le modèle sur Hugging Face

```bash
pip install huggingface_hub
# renseigner HF_TOKEN (token WRITE) et HF_MODEL_ID dans .env, puis :
python scripts/publish_hf.py \
    --adapter chemin/vers/trocr-fr-lora-final \
    --repo-id VOTRE_USER/trocr-catmus-french-2026
```
La model card publiée est `huggingface/README.md` (métadonnées + usage + résultats).

**🤗 Modèles publiés :**
- HTR : https://huggingface.co/FaridBenamara/trocr-catmus-french-2026
- NER : https://huggingface.co/FaridBenamara/camembert-ner-medieval-2026
  (fine-tuning : `python scripts/finetune_ner.py` → sauvegarde dans `models/`, card `huggingface/README_ner.md`)

### Tests

```bash
pytest -q
```

## Structure

```
src/trocr_nlp/
  htr/     preprocessing · segmentation · metrics · data · data_contract · model · page_xml
  nlp/     normalize · lexicon · correction · llm_correction · ner · pos · relations · graph · tei · evaluate_relative · pipeline
  cli/     run_htr (trocr) · run_nlp (trocr-nlp)
  viz/     dashboard Streamlit (5 onglets, dont Évaluations)
scripts/                publish_hf.py · finetune_ner.py · eval_segmentation.py
configs/config.yaml     configuration unique (repro)
schemas/                data_contract.schema.json (jsonschema)
tests/                  suite pytest (HTR + NLP + dashboard + intégration)
data/lignes_catmus/     8 lignes réelles CATMuS (éval segmentation)
dataset_nlp/            data contract réel (300 lignes) + annotations NER + resultats/ (corrections, POS, NER, TEI, graphe, IoU)
segmentations/          PAGE XML (pages segmentées)
huggingface/            model cards publiées (HTR + NER)
notebooks/              exécutions Colab A100 versionnées AVEC leurs sorties (entraînement + test complet)
paper/                  article scientifique (LaTeX + figures générées)
experiments/journal.jsonl
```
> Les poids des modèles ne sont pas dans git : ils sont publiés sur Hugging Face (liens ci-dessus).

## Reproductibilité

`seed = 42` partout (`trocr_nlp.htr.seeds.fixer_seeds`), dépendances figées
(`pyproject.toml` / `requirements.txt`), **SHA-256 du train** scellé :
`11a7b277d73e53c540aba23fdd2f7533ea7068f790e16e4699a5d69fcc87c26c`.

**Preuves d'exécution GPU** : les notebooks Colab (A100) sont versionnés **avec leurs
sorties** dans [`notebooks/`](notebooks/) — entraînement LoRA (~50 min) et évaluation
sur le test scellé complet (CER 14,51 % visible dans les cellules). Voir
`notebooks/README.md` pour le détail de chaque run.

## Organisation de l'équipe

| Rôle | Membre |
|---|---|
| Responsable technique | Farid Benamara |
| Responsable CV (prétraitement, segmentation) | Ouassim Megrad |
| Responsable expérimentation (modèle, métriques) | Abdennour Touat |
| Responsable données / documentation | Khaled Sellani |

## Honnêteté scientifique (limites)

- Éval HTR sur le **test scellé complet (4 135 lignes)** — CER 14,51 %, IC95 % serré.
- **WER élevé** (43,8 %), cohérent avec le médiéval (une lettre fausse invalide le mot).
- **Segmentation** : IoU **0,792** mesuré sur page réelle (> 0,75 ✔), mais la projection
  sur-segmente les pages denses (1 ligne sur 8 à IoU 0,41) → Kraken BLLA pour les cas difficiles.
- NER : trois approches livrées (gazetteer/règles, modèle médiéval pré-entraîné, **CamemBERT
  fine-tuné** F1 0,741) — le modèle pré-entraîné produit des faux positifs sur texte OCR bruité
  (propagation d'erreurs HTR → NLP, analysée dans l'article) ; le jeu d'annotations reste petit (~200 tokens).

Voir `MODEL_CARD.md`, `CONVENTIONS_TRANSCRIPTION.md`, `CONVENTIONS_NLP.md`, `DATA_SOURCES.md`.
