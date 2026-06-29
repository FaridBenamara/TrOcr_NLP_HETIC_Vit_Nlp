"""Dashboard Streamlit — démonstration interactive du pipeline HTR + NLP.

Lancement :
    streamlit run src/trocr_nlp/viz/dashboard.py

La logique de traitement (:func:`stats_confiance`, :func:`traiter`) est **pure**
(sans dépendance Streamlit) et testée dans ``tests/test_dashboard.py`` ; seule
:func:`rendre` construit l'interface.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Imports ABSOLUS (le script est exécuté en top-level par `streamlit run`, où les
# imports relatifs échoueraient). Le package doit être installé : pip install -e .
from trocr_nlp.nlp import correction, evaluate_relative, lexicon, ner, normalize, relations, tei

RACINE = Path(__file__).resolve().parents[3]
DATASET_DEFAUT = RACINE / "dataset_nlp" / "dataset_nlp.json"
GAZETTEER_DEFAUT = RACINE / "dataset_nlp" / "gazetteer.json"


# ── Logique pure (testable) ─────────────────────────────────────────────────

def charger_doc(chemin: str | Path) -> dict[str, Any]:
    """Charge un data contract JSON."""
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def stats_confiance(doc: dict[str, Any]) -> dict[str, Any]:
    """Statistiques de confiance et taux de needs_review du data contract."""
    lignes = doc["lignes"]
    confs = [l["confiance"] for l in lignes]
    n = len(confs)
    moyenne = sum(confs) / n if n else 0.0
    nr = sum(1 for l in lignes if l.get("needs_review"))
    bins = {
        "<0.5": sum(c < 0.5 for c in confs),
        "0.5–0.7": sum(0.5 <= c < 0.7 for c in confs),
        "0.7–0.9": sum(0.7 <= c < 0.9 for c in confs),
        "≥0.9": sum(c >= 0.9 for c in confs),
    }
    return {
        "n": n, "confiance_moyenne": moyenne,
        "needs_review": nr, "taux_review": (nr / n if n else 0.0),
        "histogramme": bins,
    }


def lignes_a_relire(doc: dict[str, Any], seuil: float = 0.70) -> list[dict[str, Any]]:
    """Retourne les lignes à relire : confiance strictement inférieure au seuil.

    Règle : à partir du seuil (0,70 par défaut), une ligne est considérée fiable ;
    en dessous, elle est signalée pour relecture humaine.

    Args:
        doc: Data contract.
        seuil: Seuil de confiance de relecture (défaut 0,70).

    Returns:
        Liste des lignes dont ``confiance < seuil``.
    """
    return [l for l in doc["lignes"] if l["confiance"] < seuil]


def traiter(
    doc: dict[str, Any],
    seuil: float = 0.70,
    gazetteer: dict[str, set[str]] | None = None,
    scorer=None,
) -> dict[str, Any]:
    """Exécute le Volet 2 et renvoie tous les détails utiles à l'affichage.

    Args:
        doc: Data contract.
        seuil: Seuil de confiance pour la correction caractère.
        gazetteer: Entités connues (NER).
        scorer: Sélecteur contextuel MLM optionnel (CamemBERT) pour la correction lexicale.

    Returns:
        Dict avec ``brut``, ``normalise``, ``corrige`` (listes de textes),
        ``corrections`` (par ligne), ``entites``, ``relations``, ``courbe_cer``.
    """
    lignes = doc["lignes"]
    brut = [l["texte"] for l in lignes]
    normalise = [normalize.normaliser_cer(t) for t in brut]
    lex = lexicon.construire_lexique(normalise, freq_min=2)

    corrige, corrections = [], []
    for ligne, tn in zip(lignes, normalise):
        r = correction.corriger_ligne({**ligne, "texte": tn}, lex, scorer=scorer, seuil_confiance=seuil)
        corrige.append(r["texte"])
        corrections.append(r)

    entites, rels, ents_par_ligne = [], [], []
    for txt in corrige:
        e = ner.entites_depuis_bio(ner.annoter_bio(txt, gazetteer))
        ents_par_ligne.append(e)
        entites += e
        rels += relations.extraire_relations(txt.split(), e)

    courbe = evaluate_relative.courbe_evolution(
        [("brut", brut), ("normalise", normalise), ("corrige", corrige)]
    )
    return {
        "brut": brut, "normalise": normalise, "corrige": corrige,
        "corrections": corrections, "entites": entites, "relations": rels,
        "entites_par_ligne": ents_par_ligne, "courbe_cer": courbe,
    }


# ── Interface Streamlit ──────────────────────────────────────────────────────

def rendre() -> None:  # pragma: no cover - UI (testée via la logique pure)
    """Construit l'interface Streamlit."""
    import collections

    import matplotlib.pyplot as plt
    import streamlit as st

    # Charge les clés API depuis le .env à la racine du dépôt (jamais commité) si présent.
    try:
        from dotenv import load_dotenv
        load_dotenv(RACINE / ".env")
    except ImportError:
        pass

    st.set_page_config(page_title="TrOcr_NLP HETIC — Manuscrits médiévaux",
                       page_icon="📜", layout="wide")
    st.title("📜 Transcription & analyse de manuscrits médiévaux français")
    st.caption("Volet 1 (HTR TrOCR+LoRA) → Volet 2 (NLP) — projet MD5, HETIC")

    with st.sidebar:
        st.header("Paramètres")
        chemin = st.text_input("Data contract (JSON)", value=str(DATASET_DEFAUT))
        seuil_review = st.slider(
            "Seuil de relecture (needs_review)", 0.0, 1.0, 0.70, 0.05,
            help="À partir de ce seuil la ligne est fiable ; en dessous elle est signalée à relire.",
        )
        seuil = st.slider("Seuil de confiance (correction caractère)", 0.0, 1.0, 0.70, 0.05)
        util_gaz = st.checkbox("Utiliser le gazetteer", value=GAZETTEER_DEFAUT.exists())
        use_mlm = st.checkbox(
            "Correction contextuelle CamemBERT (MLM)",
            help="Re-scoring des candidats par un modèle de langue. Lent au 1er chargement (~1 min sur CPU).",
        )
        mlm_model = st.text_input("Modèle MLM", value="almanach/camembert-base") if use_mlm else None
        st.markdown("---")
        st.metric("CER (test scellé complet, n=4135)", "14,51 %", "seuil < 15 %")

    try:
        doc = charger_doc(chemin)
    except Exception as e:
        st.error(f"Impossible de charger le data contract : {e}")
        return

    gazetteer = None
    if util_gaz and GAZETTEER_DEFAUT.exists():
        brut = json.loads(GAZETTEER_DEFAUT.read_text(encoding="utf-8"))
        gazetteer = {t: set(v) for t, v in brut.items()}

    stats = stats_confiance(doc)

    # Chargement paresseux + mis en cache (session) du scorer MLM CamemBERT.
    scorer = None
    if use_mlm:
        cle = f"scorer::{mlm_model}"
        if cle not in st.session_state:
            with st.spinner(f"Chargement de {mlm_model} (CPU, ~1 min au 1er appel)…"):
                try:
                    from trocr_nlp.nlp import correction as _corr
                    st.session_state[cle] = _corr.construire_scorer_mlm(mlm_model)
                except Exception as exc:  # torch/transformers absents, réseau…
                    st.session_state[cle] = None
                    st.sidebar.warning(f"MLM indisponible : {exc}")
        scorer = st.session_state.get(cle)

    # Analyse recalculée seulement si un paramètre change (évite de refaire le MLM à chaque clic).
    sig = (chemin, round(seuil, 2), bool(gazetteer), bool(use_mlm and scorer), str(mlm_model))
    if st.session_state.get("analyse_sig") != sig:
        with st.spinner("Analyse du corpus…"):
            st.session_state["analyse"] = traiter(doc, seuil=seuil, gazetteer=gazetteer, scorer=scorer)
        st.session_state["analyse_sig"] = sig
    res = st.session_state["analyse"]
    if use_mlm and scorer:
        st.sidebar.success("CamemBERT MLM actif ✔")

    a_relire = lignes_a_relire(doc, seuil_review)
    taux = len(a_relire) / stats["n"] if stats["n"] else 0.0

    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Lignes", stats["n"])
    o2.metric("Confiance moyenne", f"{stats['confiance_moyenne']*100:.1f} %")
    o3.metric(f"À relire (< {seuil_review:.2f})", f"{len(a_relire)} · {taux*100:.1f} %")
    o4.metric("Entités / relations", f"{len(res['entites'])} / {len(res['relations'])}")

    t1, t2, t3, t4, t5 = st.tabs(
        ["Vue d'ensemble", "Transcriptions & confiance", "Normalisation → correction",
         "Entités · relations · TEI", "Évaluations (HTR · segmentation · NER)"]
    )

    with t1:
        st.subheader("Distribution de la confiance")
        st.bar_chart(stats["histogramme"])
        st.subheader("Apport de chaque étape (CER relatif, sans vérité terrain)")
        st.line_chart({e["version"]: e["cer_vs_brut"] * 100 for e in res["courbe_cer"]})
        st.dataframe(res["courbe_cer"], use_container_width=True)

    with t2:
        st.subheader("Transcriptions du modèle")
        st.caption(f"Une ligne est signalée « à relire » si sa confiance est < {seuil_review:.2f}.")
        seulement_review = st.checkbox("Afficher seulement les lignes à relire", value=False)
        table = [
            {"id": l["id"], "confiance": round(l["confiance"], 2),
             "à_relire": l["confiance"] < seuil_review, "texte": l["texte"]}
            for l in doc["lignes"]
            if (not seulement_review) or (l["confiance"] < seuil_review)
        ]
        st.dataframe(table, use_container_width=True, height=420)

    with t3:
        st.subheader("Brut → normalisé → corrigé")
        i = st.number_input("Ligne", 0, len(res["brut"]) - 1, 0)
        st.text(f"brut       : {res['brut'][i]}")
        st.text(f"normalisé  : {res['normalise'][i]}")
        st.text(f"corrigé    : {res['corrige'][i]}")
        corr = res["corrections"][i]
        if corr["corrections_char"] or corr["corrections_mot"]:
            st.write("Corrections appliquées :", corr["corrections_char"] + corr["corrections_mot"])
        else:
            st.write("Aucune correction sur cette ligne.")
        n_corr = sum(1 for c in res["corrections"] if c["corrections_char"] or c["corrections_mot"])
        actif = " (+ CamemBERT MLM)" if use_mlm and scorer else ""
        st.info(f"{n_corr}/{len(res['brut'])} lignes corrigées{actif}.")

        st.markdown("---")
        with st.expander("🤖 Correction générative par LLM (optionnel — clé API requise)"):
            from trocr_nlp.nlp import llm_correction
            c1, c2 = st.columns([2, 1])
            prov = c1.selectbox("Fournisseur", ["(aucun)", "anthropic", "gemini", "openai"],
                                help="anthropic = Claude (recommandé). Clé lue dans une variable d'environnement.")
            nmax = c2.number_input("Lignes à envoyer", 1, 40, 8)
            st.caption("⚠️ Envoie les transcriptions à un service externe (clé API, coût, débit).")
            if prov != "(aucun)" and st.button("Lancer la correction LLM"):
                try:
                    appeler = llm_correction.construire_appel(prov)
                    with st.spinner(f"Appel {prov} sur {int(nmax)} lignes…"):
                        out = llm_correction.corriger_llm(res["corrige"][: int(nmax)], appeler)
                    st.dataframe(
                        [{"avant": o["avant"], "après (LLM)": o["apres"],
                          "modifié": o["modifie"], "erreur": o.get("erreur", "")} for o in out],
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(f"LLM indisponible : {exc}\n"
                             "Clé API définie ? (ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY)")

    with t4:
        st.subheader("Entités reconnues")
        comptes = collections.Counter(e["type"] for e in res["entites"])
        st.bar_chart(dict(comptes))
        st.dataframe(res["entites"][:200], use_container_width=True, height=260)
        if res["relations"]:
            st.subheader("Relations extraites")
            st.dataframe(res["relations"], use_container_width=True)
            st.subheader("Graphe de connaissances")
            _dessiner_graphe(res["entites"], res["relations"], plt, st)
        st.subheader("Extrait TEI-XML")
        lignes_tei = [{"texte": t, "entites": e}
                      for t, e in zip(res["corrige"], res["entites_par_ligne"]) if e][:8]
        if lignes_tei:
            st.code(tei.exporter_tei(lignes_tei).decode("utf-8")[:2500], language="xml")

    with t5:
        _onglet_evaluations(st)


def _onglet_evaluations(st) -> None:  # pragma: no cover - rendu
    """Onglet « Évaluations » : HTR test complet, segmentation (IoU), NER fine-tuné, POS."""
    RES = RACINE / "dataset_nlp" / "resultats"
    FIG = RACINE / "paper" / "figures"

    def _charge(chemin: Path):
        try:
            return json.loads(chemin.read_text(encoding="utf-8"))
        except Exception:
            return None

    # --- HTR : test scellé complet -------------------------------------------------
    st.subheader("HTR — test scellé complet (n = 4 135)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CER", "14,51 %", "seuil < 15 % ✔")
    c2.metric("IC 95 % (bootstrap)", "[14,19 ; 14,85]")
    c3.metric("WER", "44,28 %", "seuil < 25 %", delta_color="inverse")
    c4.metric("Baseline sans fine-tuning", "76,7 %", "÷ 5,3")

    # --- Segmentation page réelle ---------------------------------------------------
    seg = _charge(RES / "segmentation_iou.json")
    st.markdown("---")
    st.subheader("Segmentation sur page réelle (lignes CATMuS)")
    if seg:
        c1, c2, c3 = st.columns(3)
        c1.metric("IoU moyen", f"{seg['iou_moyen']:.3f}", "seuil > 0,75 ✔" if seg["atteint"] else "sous le seuil")
        c2.metric("Lignes détectées / référence", f"{seg['n_detectees']} / {seg['n_reference']}")
        c3.metric("Deskew appliqué", f"{seg['pretraitement']['deskew_deg']}°")
        st.bar_chart({f"L{i+1}": v for i, v in enumerate(seg["iou_par_ligne"])})
    if (FIG / "segmentation_page.png").exists():
        st.image(str(FIG / "segmentation_page.png"),
                 caption="Prédictions (traits pleins) vs référence (pointillés)", width=520)

    # --- NER fine-tuné ---------------------------------------------------------------
    ner_ft = _charge(RES / "ner_finetune.json")
    st.markdown("---")
    st.subheader("NER — fine-tuning CamemBERT (BIO, alignement −100)")
    if ner_ft:
        c1, c2, c3 = st.columns(3)
        c1.metric("F1 seqeval (validation)", f"{ner_ft['f1_seqeval_val']:.3f}")
        c2.metric("Loss finale", f"{ner_ft['loss_finale']:.3f}", f"{ner_ft['epochs']} époques")
        c3.metric("Échantillon annoté", f"{ner_ft['n_train']} train / {ner_ft['n_val']} val")
        st.line_chart({"loss (train)": ner_ft["courbe_loss"]})
    if (FIG / "ner_loss.png").exists():
        st.image(str(FIG / "ner_loss.png"), width=460)

    # --- NER modèle médiéval pré-entraîné (analyse d'erreurs) -------------------------
    ner_med = _charge(RES / "ner_medieval_sample.json")
    if ner_med:
        st.markdown("---")
        st.subheader("NER — modèle médiéval pré-entraîné (analyse d'erreurs)")
        st.caption(f"{ner_med['modele']} · {ner_med['total']} entités sur {ner_med['n_lignes']} lignes — "
                   "faux positifs fréquents sur texte OCR bruité (propagation d'erreurs HTR → NLP).")
        exemples = [
            {"ligne": item["texte"][:60], "entités": ", ".join(f"{e['texte']}→{e['type']}({e['score']})" for e in item["entites"])}
            for item in ner_med.get("lignes_avec_entites", [])[:10]
        ]
        if exemples:
            st.dataframe(exemples, use_container_width=True)

    # --- POS ---------------------------------------------------------------------------
    pos = _charge(RES / "pos_sample.json")
    if pos:
        st.markdown("---")
        st.subheader("POS + lemmes — stanza (ancien français `fro`)")
        st.caption(f"{pos['n_lignes']} lignes annotées · modèle {pos['langue']}")
        st.bar_chart(pos["distribution_upos"])
        ex = pos["lignes"][0]
        st.code("  ".join(f"{t['texte']}/{t['upos']}" for t in ex["tokens"][:14]), language=None)


def _dessiner_graphe(entites, rels, plt, st):  # pragma: no cover - rendu
    """Dessine le graphe (top nœuds par degré) via networkx + matplotlib."""
    try:
        import networkx as nx
    except ImportError:
        st.write("networkx non installé.")
        return
    g = nx.DiGraph()
    for r in rels:
        g.add_edge(r["sujet"], r["objet"], relation=r["relation"])
    if g.number_of_nodes() == 0:
        st.write("Pas assez de relations pour un graphe.")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    pos = nx.spring_layout(g, seed=42)
    nx.draw(g, pos, ax=ax, with_labels=True, node_color="#c9a227", node_size=900,
            font_size=8, edge_color="#555")
    etiquettes = nx.get_edge_attributes(g, "relation")
    nx.draw_networkx_edge_labels(g, pos, edge_labels=etiquettes, ax=ax, font_size=7)
    ax.axis("off")
    st.pyplot(fig)


if __name__ == "__main__":  # exécuté par `streamlit run`
    rendre()
