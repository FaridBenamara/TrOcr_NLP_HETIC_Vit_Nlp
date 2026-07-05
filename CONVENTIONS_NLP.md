# Conventions NLP (Volet 2)

Point de départ obligatoire : le **data contract** JSON du Volet 1
(`dataset_nlp/dataset_nlp.json`), **validé par jsonschema** avant toute manipulation
(`schemas/data_contract.schema.json`).

## 1. Deux familles de règles de normalisation (à ne pas confondre)

`trocr_nlp.nlp.normalize` distingue :

### a) Normalisation « pour le CER » — appliquée des DEUX côtés
Fusionne des distinctions graphiques non significatives. Ordre canonique
(pour tracer la courbe du CER étape par étape) :

| Étape | Règle | Justification |
|---|---|---|
| NFC | composition Unicode canonique | encodage cohérent, métriques fiables |
| u/v | `v → u`, `V → U` | u et v = variantes graphiques d'une même lettre |
| i/j | `j → i`, `J → I` | idem i/j |
| s long | `ſ → s` | glyphe positionnel du s |
| espaces | espaces multiples → un seul, trim | bruit de segmentation |

> Impact chiffré : mesuré par `evaluate_relative.courbe_evolution` (CER relatif
> brut → +NFC → +u/v → … ). À reporter dans l'article et le README.

### b) Développement des abréviations — pour la LISIBILITÉ (pas le CER)
`developper_abreviations` : table (`⁊ → et`, `ꝑ → per`, `ꝓ → pro`, `ꝗ/ꝙ → qui`,
`ẜ → ser`), abréviations « lettre + tilde » (`q̃ → que`), puis tilde nasal vocalique
(`ã → an`…). **Ne pas** l'utiliser pour comparer à une transcription diplomatique.

## 2. Correction guidée par la confiance (spécifique à notre HTR TrOCR)

`trocr_nlp.nlp.correction` — deux niveaux :

1. **Caractère** : aux positions où `confiance_char < 0,70` **et** où le HTR fournit des
   `candidats_char`, on teste chaque candidat et on retient celui qui rend le mot
   **attesté** dans le lexique. C'est exactement la correction guidée par la confiance
   du brief NLP §2, rendue possible par notre data contract (le pote basé Kraken ne
   disposait pas de ce signal).
2. **Mot** : tout mot non attesté → meilleur candidat du lexique (distance d'édition),
   avec re-scoring contextuel **CamemBERT MLM optionnel** (`almanach/camembert-base`
   ou un modèle médiéval).

Lexique auto-construit sur les formes fréquentes du corpus (`freq_min ≥ 2`), approche
non supervisée adaptée à l'absence de vérité terrain.

**État** : les deux niveaux tournent sur le corpus. La correction contextuelle
**CamemBERT** (`almanach/camembert-base`, `trocr-nlp --mlm`) charge en ~50 s sur CPU
puis re-score les candidats (ex. `cunant → quant`, `neent → neient`). Une passe
générative **LLM** (`--llm gemini` / `anthropic`) est disponible pour les cas résiduels
(ex. `mere de sui → mere de sun seigneur`).

> Limite assumée : CamemBERT est entraîné sur du français **moderne** ; sur le médiéval
> certains choix restent imparfaits. Un CamemBERT médiéval (ex. `magistermilitum/…`) ou
> un lexique curé améliorerait la précision.

## 3. Schéma d'annotation NER : BIO

Classes : **PER, LOC, DATE, ORG, TITLE**. `TITLE` capture les titres de dignité
(roi, conte, dux, evesque…) fréquents dans les textes médiévaux.

Trois modes, tous **exécutés** sur le corpus :
- **Gazetteer + règles** (`annoter_bio`) — sans modèle, précis mais rappel limité.
- **Modèle médiéval pré-entraîné** (`charger_ner_medieval`, magistermilitum) — rappel plus
  large mais faux positifs sur texte OCR bruité (analyse d'erreurs dans l'article).
- **Fine-tuning CamemBERT** (`scripts/finetune_ner.py`) — BIO PER/LOC/TITLE sur ~200 tokens
  annotés (`dataset_nlp/ner_annotations.json`), **alignement `-100`** des word-pieces de
  continuation (le point critique), évaluation **seqeval** : **F1 0,741** (LOC 0,857,
  PER 0,714, TITLE 0,667), courbe de loss dans `paper/figures/ner_loss.png`.
  Modèle publié : <https://huggingface.co/FaridBenamara/camembert-ner-medieval-2026>.

## 3 bis. POS : pourquoi `fro` et pas `frm` ?
Le brief suggère stanza `frm` (moyen français) ; notre corpus (pic XIIIᵉ s.) relève de
l'**ancien français**, pour lequel stanza fournit le modèle **`fro`** (treebank SRCMF),
plus adapté et testé avec succès (`charger_pipeline` retombe sur `tokenize,pos` si la
lemmatisation manque pour une langue).

## 3 ter. EDA et courbe CER par règle (brief §1–2)
`scripts/eda_contract.py` produit `dataset_nlp/resultats/eda.json` : longueur
moyenne/médiane des lignes, distribution des confiances, taux `needs_review`,
**abréviations résiduelles** (0 sur les 300 lignes — la sortie TrOCR est déjà largement
développée), et le **CER relatif après chaque règle** (NFC 0 % → u/v 0,009 % → i/j
0,017 % → correction 6,80 %) : les règles sont quasi neutres sur la sortie du modèle,
l'essentiel de l'apport vient de la correction guidée — constat documenté.

## 4. Relations, graphe, TEI

- **Relations** : règles lexico-syntaxiques (verbe déclencheur entre deux entités →
  triplet `(sujet, RELATION, objet)`), tolérantes à la normalisation u/v.
- **Graphe** : NetworkX (entités = nœuds typés, relations = arêtes), export GraphML/GEXF.
- **TEI** : `<persName>`, `<placeName>`, `<date>`, `<orgName>`, `<roleName>` dans un TEI valide.

## 5. Évaluation sans vérité terrain

Les manuscrits BnF/Gallica n'ont pas de vérité terrain alignée → **CER relatif** entre
versions successives d'une même transcription (`evaluate_relative`), à la manière de
l'outil *Evaluation-HTR*. Donne une courbe d'évolution objectivant chaque étape.
