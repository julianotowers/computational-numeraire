"""Market graph topology generators for K-agent barter hypergraphs."""

from __future__ import annotations


def complete_market(k: int) -> tuple[tuple[int, int], ...]:
    """Every agent can trade directly with every other agent."""
    return tuple((i, j) for i in range(k) for j in range(k) if i != j)


def star_hub_market(k: int, hub: int = 0) -> tuple[tuple[int, int], ...]:
    """Star topology: `hub` connects bidirectionally to all other agents; leaves cannot meet."""
    edges: list[tuple[int, int]] = []
    for i in range(k):
        if i != hub:
            edges.append((hub, i))
            edges.append((i, hub))
    return tuple(edges)


def ring_market(k: int) -> tuple[tuple[int, int], ...]:
    """Undirected ring: each agent connects only to immediate neighbors (i-1) and (i+1)."""
    edges: list[tuple[int, int]] = []
    for i in range(k):
        nxt = (i + 1) % k
        edges.append((i, nxt))
        edges.append((nxt, i))
    return tuple(edges)


def two_cluster_bridge_market(
    cluster_a: tuple[int, ...],
    cluster_b: tuple[int, ...],
    bridge: tuple[int, int],
) -> tuple[tuple[int, int], ...]:
    """Two complete clusters connected by a single bidirectional bridge edge."""
    edges: set[tuple[int, int]] = set()
    for cluster in (cluster_a, cluster_b):
        for i in cluster:
            for j in cluster:
                if i != j:
                    edges.add((i, j))
    u, v = bridge
    edges.add((u, v))
    edges.add((v, u))
    return tuple(sorted(edges))
