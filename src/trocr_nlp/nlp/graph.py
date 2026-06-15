"""Graphe de connaissances (NetworkX) à partir des entités et des relations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence


def construire_graphe(
    entites: Sequence[dict[str, Any]],
    relations: Sequence[dict[str, Any]],
):
    """Construit un graphe orienté entités -> relations.

    Args:
        entites: Entités ``{"texte","type",...}`` (nœuds).
        relations: Relations ``{"sujet","relation","objet",...}`` (arêtes).

    Returns:
        Un ``networkx.DiGraph`` (nœuds étiquetés par type, arêtes par relation).

    Raises:
        ImportError: Si ``networkx`` n'est pas installé.
    """
    try:
        import networkx as nx
    except ImportError as exc:  # pragma: no cover
        raise ImportError("construire_graphe nécessite 'networkx'.") from exc

    g = nx.DiGraph()
    for ent in entites:
        g.add_node(ent["texte"], type=ent.get("type", "MISC"))
    for rel in relations:
        g.add_node(rel["sujet"], type=rel.get("sujet_type", "MISC"))
        g.add_node(rel["objet"], type=rel.get("objet_type", "MISC"))
        g.add_edge(rel["sujet"], rel["objet"],
                   relation=rel["relation"], verbe=rel.get("verbe", ""))
    return g


def stats_graphe(graphe) -> dict[str, Any]:
    """Statistiques descriptives du graphe (nœuds, arêtes, degrés, types)."""
    from collections import Counter
    types = Counter(d.get("type", "MISC") for _, d in graphe.nodes(data=True))
    degres = dict(graphe.degree())
    plus_central = max(degres, key=degres.get) if degres else None
    return {
        "n_noeuds": graphe.number_of_nodes(),
        "n_aretes": graphe.number_of_edges(),
        "types": dict(types),
        "noeud_plus_connecte": plus_central,
    }


def exporter(graphe, chemin: str | Path) -> Path:
    """Exporte le graphe (GraphML ou GEXF selon l'extension du chemin)."""
    import networkx as nx
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    if chemin.suffix == ".gexf":
        nx.write_gexf(graphe, chemin)
    else:
        nx.write_graphml(graphe, chemin)
    return chemin
