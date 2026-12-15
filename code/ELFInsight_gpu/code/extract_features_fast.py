#!/usr/bin/env python3
"""
Run the author's VEX-IR feature extractor (ELFInsight_work/raw_feature_extraction_26oct2025.py)
unchanged, except that networkx.betweenness_centrality is computed with igraph (C implementation).

The values are the same as networkx (normalized, directed, endpoints excluded):
    nx_value = igraph_raw / ((n - 1) * (n - 2))
Check this with --verify on small binaries before using it.

Usage
  .venv/bin/python extract_features_fast.py --input <elf> --output <raw.txt>
  .venv/bin/python extract_features_fast.py --input-dir <dir> --output-dir <dir>
  .venv/bin/python extract_features_fast.py --verify <elf> [<elf> ...]
"""
import importlib.util
import os
import sys
import time

import igraph as ig
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
AUTHOR_SCRIPT = os.path.join(HERE, "..", "ELFInsight_work", "raw_feature_extraction_26oct2025.py")
_nx_betweenness = nx.betweenness_centrality


def igraph_betweenness(G, k=None, normalized=True, weight=None, endpoints=False, seed=None):
    """Drop-in for nx.betweenness_centrality on an unweighted nx.DiGraph (exact, no sampling)."""
    assert k is None and weight is None and not endpoints, "only the exact, unweighted case is supported"
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    index = {v: i for i, v in enumerate(nodes)}
    g = ig.Graph(n=n, edges=[(index[u], index[v]) for u, v in G.edges()], directed=G.is_directed())
    raw = g.betweenness(directed=G.is_directed())
    # networkx rescaling (igraph counts each undirected pair once, networkx twice)
    scale = 1.0
    if normalized and n > 2:
        scale = (1.0 if G.is_directed() else 2.0) / ((n - 1) * (n - 2))
    return {v: raw[i] * scale for v, i in index.items()}


def load_author_module():
    spec = importlib.util.spec_from_file_location("author_extractor", AUTHOR_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify(paths):
    import contextlib
    import io
    mod = load_author_module()
    for p in paths:
        results = {}
        for name, fn in (("networkx", _nx_betweenness), ("igraph", igraph_betweenness)):
            mod.nx.betweenness_centrality = fn
            t = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                bbs = mod.extract_features(p)
            results[name] = ({b.addr: (b.betweenness, b.offspring, tuple(b.insts), tuple(b.statements), tuple(b.api_calls)) for b in bbs},
                             time.time() - t)
        a, ta = results["networkx"]
        b, tb = results["igraph"]
        same_keys = a.keys() == b.keys()
        max_diff = max((abs(a[k][0] - b[k][0]) for k in a if k in b), default=0.0)
        same_rest = all(a[k][1:] == b[k][1:] for k in a if k in b)
        ok = same_keys and same_rest and max_diff < 1e-9
        print(f"{'OK ' if ok else 'BAD'} {os.path.basename(p):28s} blocks={len(a):6d}  max|Δbetweenness|={max_diff:.2e}  "
              f"networkx={ta:6.2f}s  igraph={tb:6.2f}s")
    mod.nx.betweenness_centrality = _nx_betweenness


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        verify(sys.argv[2:])
        return
    mod = load_author_module()
    mod.nx.betweenness_centrality = igraph_betweenness
    mod.main()


if __name__ == "__main__":
    main()
