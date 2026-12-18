"""KinetiMotif-32 dictionary, canonical forms, complete <=4-node library and
walk-support realizability."""
from __future__ import annotations

import itertools
from functools import lru_cache

import networkx as nx
import numpy as np

# ---------------------------------------------------------------- dictionary
TRIADS = {
    "021D": [(1, 0), (1, 2)],
    "021U": [(0, 1), (2, 1)],
    "021C": [(0, 1), (1, 2)],
    "111D": [(0, 1), (1, 0), (2, 1)],
    "111U": [(0, 1), (1, 0), (1, 2)],
    "030T": [(0, 1), (2, 1), (0, 2)],
    "030C": [(1, 0), (2, 1), (0, 2)],
    "201": [(0, 1), (1, 0), (1, 2), (2, 1)],
    "120D": [(1, 0), (1, 2), (0, 2), (2, 0)],
    "120U": [(0, 1), (2, 1), (0, 2), (2, 0)],
    "120C": [(0, 1), (1, 2), (0, 2), (2, 0)],
    "210": [(0, 1), (1, 2), (2, 1), (0, 2), (2, 0)],
    "300": [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)],
}

MOTIFS = {
    "M01": ("Direct transfer", 2, [(0, 1)]),
    "M02": ("Reciprocal transfer", 2, [(0, 1), (1, 0)]),
    "M03": ("021D", 3, TRIADS["021D"]),
    "M04": ("021U", 3, TRIADS["021U"]),
    "M05": ("021C", 3, TRIADS["021C"]),
    "M06": ("111D", 3, TRIADS["111D"]),
    "M07": ("111U", 3, TRIADS["111U"]),
    "M08": ("030T", 3, TRIADS["030T"]),
    "M09": ("030C", 3, TRIADS["030C"]),
    "M10": ("201", 3, TRIADS["201"]),
    "M11": ("120D", 3, TRIADS["120D"]),
    "M12": ("120U", 3, TRIADS["120U"]),
    "M13": ("120C", 3, TRIADS["120C"]),
    "M14": ("210", 3, TRIADS["210"]),
    "M15": ("300", 3, TRIADS["300"]),
    "M16": ("Long Chain", 4, [(0, 1), (1, 2), (2, 3)]),
    "M17": ("Out-Star", 4, [(0, 1), (0, 2), (0, 3)]),
    "M18": ("In-Star", 4, [(1, 0), (2, 0), (3, 0)]),
    "M19": ("Long Cycle", 4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
    "M20": ("Diamond", 4, [(0, 1), (0, 2), (1, 3), (2, 3)]),
    "M21": ("Bi-Fan", 4, [(0, 2), (0, 3), (1, 2), (1, 3)]),
    "M22": ("Reversible Chain", 4, [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)]),
    "M23": ("Double Reservoir", 4, [(0, 1), (1, 0), (1, 2), (2, 3), (3, 2)]),
    "M24": ("Cycle Release", 4, [(0, 1), (1, 2), (2, 0), (2, 3)]),
    "M25": ("Cycle Injection", 4, [(0, 1), (1, 2), (2, 0), (3, 2)]),
    "M26": ("Feed-Forward", 4, [(0, 1), (0, 2), (1, 2), (2, 3)]),
    "M27": ("Feedback Hub", 4, [(0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 0)]),
    "M28": ("Parallel Feedback", 4, [(0, 1), (1, 3), (0, 2), (2, 3), (3, 0)]),
    "M29": ("Sequential Trap", 4, [(0, 1), (1, 2), (2, 3), (3, 2)]),
    "M30": ("Dual Source Merge", 4, [(0, 2), (1, 2), (2, 3)]),
    "M31": ("Source Split", 4, [(0, 1), (1, 2), (1, 3)]),
    "M32": ("Reversible Diamond", 4, [(0, 1), (1, 0), (0, 2), (2, 0), (1, 3), (3, 1), (2, 3), (3, 2)]),
}
MOTIF_IDS = list(MOTIFS)

PHYSICAL = {
    "M01": "one-way transfer, e.g. surface water to sediment settling",
    "M02": "reversible exchange, e.g. sorption-desorption or water-sediment exchange",
    "M03": "one compartment feeding two receptors (branching export)",
    "M04": "two sources converging on one receptor",
    "M05": "serial transport chain of three media",
    "M06": "reversible pair receiving an external feed (fed reservoir)",
    "M07": "reversible pair leaking to a third medium (leaky reservoir)",
    "M08": "transport with a parallel bypass (feed-forward triangle)",
    "M09": "three-medium recirculation loop",
    "M10": "reversible serial chain (diffusive column)",
    "M11": "source feeding a reversible pair from one side",
    "M12": "reversible pair draining into a common sink",
    "M13": "loop with one reversible link",
    "M14": "near-complete exchange with one one-way link",
    "M15": "fully mixed three-medium exchange",
    "M16": "four-medium serial chain (plug-flow-like transport)",
    "M17": "single source dispersing to three media",
    "M18": "three media converging on one receptor",
    "M19": "four-medium recirculation loop",
    "M20": "split and re-merge of two parallel pathways",
    "M21": "two sources each feeding two receptors",
    "M22": "four-cell diffusive column (tanks with back-exchange)",
    "M23": "two reversible reservoirs linked by one-way transfer",
    "M24": "recirculation loop with an export branch",
    "M25": "recirculation loop with an external injection",
    "M26": "chain with a short-cut bypass",
    "M27": "hub exchanging reversibly with three satellites",
    "M28": "two parallel pathways closed by a return flow",
    "M29": "chain terminating in a reversible trap",
    "M30": "two sources merging before export",
    "M31": "single pathway splitting into two",
    "M32": "reversible four-cell ring (two-dimensional exchange)",
}


# ---------------------------------------------------------------- canonical forms
def _code(edges, n, perm):
    c = 0
    for (a, b) in edges:
        pa, pb = perm[a], perm[b]
        c |= 1 << (pa * n + pb)
    return c


@lru_cache(maxsize=None)
def _perms(n):
    return list(itertools.permutations(range(n)))


def canonical(edges, n):
    """Canonical integer code of a directed graph on nodes 0..n-1 (min over relabelings)."""
    edges = list(edges)
    return (n, min(_code(edges, n, p) for p in _perms(n)))


def decode(code):
    n, c = code
    return n, [(a, b) for a in range(n) for b in range(n) if a != b and (c >> (a * n + b)) & 1]


CANON_TO_MOTIF = {}
for mid, (_, n, e) in MOTIFS.items():
    key = canonical(e, n)
    CANON_TO_MOTIF.setdefault(key, []).append(mid)


def duplicates():
    return {k: v for k, v in CANON_TO_MOTIF.items() if len(v) > 1}


def to_digraph(edges, n):
    G = nx.DiGraph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
    return G


def validate_triads():
    """Return {motif: networkx triad label} for the 13 triads (must equal names)."""
    out = {}
    for mid in MOTIF_IDS[2:15]:
        name, n, e = MOTIFS[mid]
        out[mid] = (name, nx.triad_type(to_digraph(e, n)))
    return out


def enumerate_classes(n):
    """All weakly connected simple digraph isomorphism classes on n nodes."""
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    seen = set()
    for mask in range(1, 1 << len(pairs)):
        e = [pairs[k] for k in range(len(pairs)) if (mask >> k) & 1]
        G = to_digraph(e, n)
        if not nx.is_weakly_connected(G):
            continue
        seen.add(canonical(e, n))
    return sorted(seen)


# ---------------------------------------------------------------- walk realizability
def walk_realizable_bruteforce(edges, n):
    """True iff some finite walk traverses every edge of the graph."""
    eidx = {e: k for k, e in enumerate(edges)}
    full = (1 << len(edges)) - 1
    out = {a: [b for (x, b) in edges if x == a] for a in range(n)}
    for s in range(n):
        stack = [(s, 0)]; seen = {(s, 0)}
        while stack:
            u, m = stack.pop()
            if m == full:
                return True
            for v in out[u]:
                st = (v, m | (1 << eidx[(u, v)]))
                if st not in seen:
                    seen.add(st); stack.append(st)
    return False


def walk_realizable_condensation(edges, n):
    """Criterion: condensation is a directed path C1->...->Cm with exactly one edge
    between consecutive SCCs, no edge between non-consecutive SCCs and every node used."""
    G = to_digraph(edges, n)
    if not nx.is_weakly_connected(G):
        return False
    C = nx.condensation(G)
    order = list(nx.topological_sort(C))
    if any(C.out_degree(c) > 1 or C.in_degree(c) > 1 for c in C):
        return False
    for a, b in zip(order[:-1], order[1:]):
        if not C.has_edge(a, b):
            return False
        Sa, Sb = C.nodes[a]["members"], C.nodes[b]["members"]
        cnt = sum(1 for (x, y) in edges if x in Sa and y in Sb)
        if cnt != 1:
            return False
    return True


def invariants(edges, n):
    G = to_digraph(edges, n)
    U = G.to_undirected()
    A = nx.to_numpy_array(G, nodelist=range(n))
    recip = sum(1 for (a, b) in edges if (b, a) in set(edges)) // 2
    gm = nx.algorithms.isomorphism.DiGraphMatcher(G, G)
    aut = sum(1 for _ in gm.isomorphisms_iter())
    cycles = len(list(nx.simple_cycles(G)))
    return {
        "nodes": n, "edges": len(edges), "reciprocal_pairs": recip,
        "sccs": nx.number_strongly_connected_components(G),
        "strongly_connected": nx.is_strongly_connected(G),
        "simple_cycles": cycles, "automorphisms": aut,
        "sources": sum(1 for v in G if G.in_degree(v) == 0),
        "sinks": sum(1 for v in G if G.out_degree(v) == 0),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "max_out_degree": max(dict(G.out_degree()).values()),
        "max_in_degree": max(dict(G.in_degree()).values()),
        "undirected_edges": U.number_of_edges(),
        "walk_realizable": walk_realizable_bruteforce(edges, n),
    }


def library():
    """Complete library: 2 dyads + 13 triads + 199 tetrads with dictionary labels."""
    rows = []
    for n in (2, 3, 4):
        for k, code in enumerate(enumerate_classes(n)):
            _, e = decode(code)
            mids = CANON_TO_MOTIF.get(code, [])
            rows.append({"code": code, "n": n, "edges": e, "motif": mids[0] if mids else None})
    return rows


# ---------------------------------------------------------------- induced instances
def induced_instances(K, size_set=(2, 3, 4)):
    """Yield (motif_id, nodes, edges) for every induced connected subgraph of the support
    of K that is isomorphic to a dictionary motif.  Node tuples are sorted."""
    n = K.shape[0]
    adj = K > 0
    und = adj | adj.T
    out = []
    for s in size_set:
        for nodes in itertools.combinations(range(n), s):
            sub = adj[np.ix_(nodes, nodes)]
            if not _connected(und[np.ix_(nodes, nodes)]):
                continue
            e = [(a, b) for a in range(s) for b in range(s) if a != b and sub[a, b]]
            code = canonical(e, s)
            mids = CANON_TO_MOTIF.get(code)
            if mids:
                out.append((mids[0], nodes, [(nodes[a], nodes[b]) for a, b in e]))
    return out


def _connected(U):
    s = U.shape[0]
    seen = {0}; st = [0]
    while st:
        u = st.pop()
        for v in range(s):
            if U[u, v] and v not in seen:
                seen.add(v); st.append(v)
    return len(seen) == s
