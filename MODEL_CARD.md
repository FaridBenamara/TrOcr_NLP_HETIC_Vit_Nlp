# Model Card — `trocr-fr-lora`

🤗 **Modèle publié : <https://huggingface.co/FaridBenamara/trocr-catmus-french-2026>**

## Résumé
Adaptateur **LoRA** spécialisant `microsoft/trocr-base-handwritten` (encodeur ViT +
décodeur) sur la transcription de **lignes** de manuscrits médiévaux **français**
(CATMuS Medieval). ≈0,63 % des paramètres entraînés.

## Données
CATMuS Medieval, sous-ensemble français (`L-Fre*`) ; splits officiels 49 201 / 2 712 / 4 135.
Convention semi-diplomatique, NFC. SHA-256 train `11a7b277…c26c`, seed 42.

## Entraînement
| Hyperparamètre | Valeur |
|---|---|
| LoRA | r=16, α=32, dropout 0,05, cibles `query/value/q_proj/v_proj` |
| Optim | lr 1e-4, warmup 0,05, 3 epochs, batch 16, bf16 |
| Matériel | 1× A100 40 Go, ~50 min |
| Courbe val | CER 32,7 % (800 steps) → 16,6 % |

Variante : r=32, α=64 + augmentation (contraste, rotation ±2°, bruit), comparaison
r=16 vs r=32 par **test de McNemar**.

## Performances (test scellé **complet**, n=4135)
CER **14,51 %** (IC95 % bootstrap [14,19 ; 14,85]) · WER 44,28 % · baseline 76,7 % (÷5,3).

## Limitations & biais
Biais 13ᵉ–15ᵉ s. / *Textualis* ; WER élevé ; qualité page-entière dépendante de la
segmentation (projection → Kraken BLLA prévu) ; erreurs résiduelles = lettres
visuellement proches (c/e, n/u). Usage recherche non commerciale.
