"""TrOcr_NLP_HETIC — pipeline HTR (Volet 1, TrOCR/ViT) + NLP (Volet 2).

Chaîne complète manuscrit médiéval français -> texte localisé et calibré ->
analyse linguistique (normalisation, NER, POS, relations, graphe, TEI).

Sous-paquets :
    htr : Volet 1 (prétraitement, segmentation, TrOCR+LoRA, métriques, data contract).
    nlp : Volet 2 (normalisation, correction guidée par confiance, NER, POS,
          relations, graphe NetworkX, export TEI, évaluation relative).
    cli : points d'entrée (trocr-train, trocr-evaluate, trocr-nlp).
"""

__version__ = "0.1.0"
