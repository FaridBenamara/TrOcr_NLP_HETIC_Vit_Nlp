# Conventions de transcription (Volet 1 — HTR)

## Niveau : semi-diplomatique

| Choix | Règle | Pourquoi |
|---|---|---|
| Encodage | Unicode **NFC** systématique | encodage cohérent, métriques fiables |
| Abréviations | **conservées** (⁊, q̃, ꝑ, tilde…) | résolution laissée au Volet 2 (NLP) |
| Casse | conservée | pas de sur-interprétation au niveau HTR |
| Espaces | bords ôtés, multiples réduits | bruit de segmentation |
| u/v, i/j | **non** normalisés au niveau HTR | variantes d'époque ; normalisation = règle Volet 2 |
| Incertitude | drapeau `needs_review` (confiance < 0,70) | relecture humaine guidée par la confiance |

## Système de coordonnées
Origine **en haut à gauche**, unité **pixels** (déclaré dans
`metadata.systeme_coordonnees` du data contract et dans le PAGE XML).

## Implémentation
`trocr_nlp.htr.data.nettoyer_texte` (NFC + espaces, signes médiévaux préservés) ;
testé dans `tests/`.
