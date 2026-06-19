"""Correction générative par LLM (opt-in) — Claude (recommandé) / Gemini / OpenAI.

Complément « IA lourde » aux règles + MLM : un LLM réécrit chaque ligne pour corriger
les erreurs résiduelles de HTR en français médiéval, **en conservant la graphie
semi-diplomatique** (abréviations préservées, pas de modernisation ni de traduction).

Fournisseur recommandé : **Claude (Anthropic)** — voir :func:`appel_anthropic`.

⚠️ Envoie les transcriptions à un service externe (clé API requise, coût, latence).
Désactivé par défaut — à réserver à la finalisation. Le cœur (:func:`corriger_llm`)
prend un *callable* ``appeler(prompt) -> str`` : il est donc testable avec un faux LLM,
et découplé du fournisseur.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Sequence

Appel = Callable[[str], str]

INSTRUCTION = (
    "Tu es paléographe spécialiste du français médiéval. Corrige UNIQUEMENT les erreurs "
    "de reconnaissance automatique (HTR) dans la ligne ci-dessous. Règles impératives : "
    "conserve la graphie d'époque et les abréviations (⁊, tilde nasal, lettres barrées) ; "
    "ne modernise pas, ne traduis pas, n'ajoute ni ponctuation ni commentaire ; si la ligne "
    "est déjà correcte ou illisible, renvoie-la telle quelle. Réponds par la SEULE ligne corrigée.\n"
    "Ligne : {texte}\nLigne corrigée :"
)


def _nettoyer_reponse(reponse: str | None, repli: str) -> str:
    """Extrait la ligne corrigée de la réponse brute du LLM (défensif)."""
    if not reponse:
        return repli
    ligne = reponse.strip().splitlines()[0].strip().strip('"').strip("«»").strip()
    return ligne or repli


def corriger_ligne_llm(texte: str, appeler: Appel) -> str:
    """Corrige une ligne via le LLM (via le callable ``appeler``)."""
    return _nettoyer_reponse(appeler(INSTRUCTION.format(texte=texte)), texte)


def corriger_llm(lignes: Sequence[str], appeler: Appel) -> list[dict[str, Any]]:
    """Corrige une liste de lignes ; renvoie avant/après par ligne.

    Args:
        lignes: Textes à corriger (idéalement déjà passés par règles + MLM).
        appeler: Fonction ``prompt -> réponse`` (fournisseur ou faux LLM de test).

    Returns:
        Liste de dicts ``{"avant", "apres", "modifie"}``.

    Example:
        >>> faux = lambda p: "creature qui croira"
        >>> corriger_llm(["cieatur qui croira"], faux)[0]["apres"]
        'creature qui croira'
    """
    sortie = []
    for texte in lignes:
        try:
            apres = corriger_ligne_llm(texte, appeler)
            sortie.append({"avant": texte, "apres": apres, "modifie": apres != texte})
        except Exception as exc:  # quota, réseau, refus… : on garde l'original
            sortie.append({"avant": texte, "apres": texte, "modifie": False,
                           "erreur": type(exc).__name__})
    return sortie


# ── Fournisseurs (imports paresseux) ─────────────────────────────────────────

def appel_gemini(api_key: str | None = None, model: str = "gemini-2.5-flash") -> Appel:
    """Construit un appel Gemini (Google Generative AI). Clé : ``GEMINI_API_KEY``.

    Args:
        api_key: Clé API ; sinon lue dans ``GEMINI_API_KEY`` ou ``GOOGLE_API_KEY``.
        model: Modèle Gemini. Défaut ``gemini-2.5-flash`` (testé en live) ; selon le
            projet, ``gemini-2.0-flash`` peut renvoyer NotFound et ``gemini-1.5-*`` est retiré.

    Raises:
        ImportError: Si ``google-generativeai`` n'est pas installé.
        RuntimeError: Si aucune clé n'est trouvée.
    """
    try:
        import google.generativeai as genai
    except ImportError as exc:  # pragma: no cover
        raise ImportError("appel_gemini nécessite 'google-generativeai'.") from exc
    cle = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not cle:
        raise RuntimeError("Clé API Gemini manquante (variable d'env GEMINI_API_KEY).")
    genai.configure(api_key=cle)
    mdl = genai.GenerativeModel(model)

    def appeler(prompt: str) -> str:
        return mdl.generate_content(prompt).text

    return appeler


def appel_anthropic(api_key: str | None = None, model: str = "claude-opus-4-8") -> Appel:
    """Construit un appel Claude (Anthropic) — **fournisseur recommandé**.

    Utilise le SDK officiel ``anthropic``. ``Anthropic()`` lit automatiquement la
    clé depuis ``ANTHROPIC_API_KEY`` (ou un profil ``ant auth login``) ; on ne
    code pas la clé en dur.

    Args:
        api_key: Clé API explicite (sinon résolue depuis l'environnement).
        model: Modèle Claude. Défaut : Claude Opus 4.8 (``claude-opus-4-8``).

    Raises:
        ImportError: Si le paquet ``anthropic`` n'est pas installé.
    """
    try:
        from anthropic import Anthropic
    except ImportError as exc:  # pragma: no cover
        raise ImportError("appel_anthropic nécessite 'anthropic' (pip install anthropic).") from exc
    client = Anthropic(api_key=api_key) if api_key else Anthropic()

    def appeler(prompt: str) -> str:
        msg = client.messages.create(
            model=model, max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        # Le contenu est une liste de blocs ; on prend le premier bloc texte.
        return next((b.text for b in msg.content if b.type == "text"), "")

    return appeler


def appel_openai(api_key: str | None = None, model: str = "gpt-4o-mini") -> Appel:
    """Construit un appel OpenAI. Clé : ``OPENAI_API_KEY``."""
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise ImportError("appel_openai nécessite 'openai'.") from exc
    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def appeler(prompt: str) -> str:
        rep = client.chat.completions.create(
            model=model, max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        return rep.choices[0].message.content

    return appeler


FOURNISSEURS: dict[str, Callable[..., Appel]] = {
    "anthropic": appel_anthropic,   # recommandé (Claude)
    "gemini": appel_gemini,
    "openai": appel_openai,
}


def construire_appel(fournisseur: str, **kwargs) -> Appel:
    """Fabrique un callable pour le fournisseur demandé ('gemini'/'anthropic'/'openai')."""
    if fournisseur not in FOURNISSEURS:
        raise ValueError(f"Fournisseur inconnu : {fournisseur} (choix : {list(FOURNISSEURS)})")
    return FOURNISSEURS[fournisseur](**kwargs)
