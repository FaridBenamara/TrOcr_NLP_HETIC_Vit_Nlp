# dataset_nlp/

- `dataset_nlp.json` — data contract (sortie Volet 1) : texte + polygone + confiance
  globale et **par caractère** + candidats par caractère + `needs_review`. Validé par
  `schemas/data_contract.schema.json`. L'exemple fourni (6 lignes) permet de lancer le
  Volet 2 sans GPU ; le vrai fichier (300+ lignes) est généré par `trocr contract`.
- `gazetteer.json` — entités connues `{type: [formes]}` pour la NER par gazetteer.

```bash
trocr-nlp --input dataset_nlp/dataset_nlp.json --gazetteer dataset_nlp/gazetteer.json --output outputs/nlp
```
