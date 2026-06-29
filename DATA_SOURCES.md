# Sources, licences et attribution

## Corpus — CATMuS Medieval
- Source : <https://huggingface.co/datasets/CATMuS/medieval>
- Sous-ensemble : **français** (fichiers `L-Fre*`), splits officiels `gen_split`
  (train 49 201 / validation 2 712 / test 4 135 lignes).
- Images majoritairement **BnF / Gallica** ; lignes transcrites par des spécialistes.
- Licence : corpus de référence sous **licence ouverte** (citer la mention exacte de la
  fiche HuggingFace dans l'article ; seuls des corpus libres sont utilisés — brief §7).

## Modèles pré-entraînés
- `microsoft/trocr-base-handwritten` (usage recherche).
- `almanach/camembert-base` (MLM, correction contextuelle) ; alternative médiévale possible.
- stanza `frm` (POS moyen français). Kraken BLLA (segmentation, optionnel).

## Scellement / anti-contamination
- SHA-256 train : `11a7b277d73e53c540aba23fdd2f7533ea7068f790e16e4699a5d69fcc87c26c`
- Seed : 42.

## À finaliser avant rendu
- [ ] Licence exacte de CATMuS et des manuscrits réutilisés.
- [x] Modèle HTR publié : <https://huggingface.co/FaridBenamara/trocr-catmus-french-2026>
- [x] Modèle NER publié : <https://huggingface.co/FaridBenamara/camembert-ner-medieval-2026>
