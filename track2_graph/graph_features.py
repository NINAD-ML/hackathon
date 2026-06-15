"""
Track 2 — Part A: NetworkX graph + centrality + community (fraud-ring) detection.

Auto-detects the edge strategy:
  * REAL graph  -> if relationship columns (sender/receiver/device/phone/IP/...) exist
  * SIMILARITY  -> otherwise, a k-NN graph on the account feature vectors (documented proxy)

Run:  python track2_graph/graph_features.py
Output: track2_graph/graph_features.csv  and  track2_graph/fraud_rings.csv
"""
import os
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from common import load_clean, find_relationship_columns

HERE = os.path.dirname(os.path.abspath(__file__))
KNN_K = 8  # neighbours per node when falling back to a similarity graph


def build_similarity_graph(X, k=KNN_K):
    """k-NN graph on standardized features. Edge = 'these accounts behave alike'."""
    Xs = StandardScaler().fit_transform(X.values)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(Xs)
    _, idx = nn.kneighbors(Xs)
    G = nx.Graph()
    G.add_nodes_from(range(len(X)))
    for i, neigh in enumerate(idx):
        for j in neigh[1:]:           # skip self (first neighbour)
            G.add_edge(int(i), int(j))
    return G


def build_real_graph(df, rel_cols):
    """
    Best-effort real graph: connect accounts that share a value in any relationship column.
    Works for sender/receiver pairs AND shared device/phone/IP style columns.
    Node id = dataframe row index (account index), matching the feature table.
    """
    G = nx.Graph()
    G.add_nodes_from(range(len(df)))
    for col in rel_cols:
        # group rows that share the same non-null value -> connect them
        groups = df.reset_index().groupby(col)["index"].apply(list)
        for members in groups:
            if len(members) > 1:
                for a in range(len(members)):
                    for b in range(a + 1, len(members)):
                        G.add_edge(int(members[a]), int(members[b]))
    return G


def compute_features(G):
    """Per-node centrality / structural features."""
    print("Computing degree, pagerank, clustering ...")
    deg = nx.degree_centrality(G)
    pr = nx.pagerank(G, max_iter=100)
    clus = nx.clustering(G)

    # betweenness is O(n*m); approximate on large graphs via sampling
    n = G.number_of_nodes()
    k = None if n <= 1500 else min(500, n)
    print(f"Computing betweenness (sampling k={k}) ...")
    btw = nx.betweenness_centrality(G, k=k, seed=42)

    return pd.DataFrame({
        "account_idx": list(range(n)),
        "degree_centrality": [deg.get(i, 0) for i in range(n)],
        "pagerank": [pr.get(i, 0) for i in range(n)],
        "clustering": [clus.get(i, 0) for i in range(n)],
        "betweenness": [btw.get(i, 0) for i in range(n)],
    })


def detect_rings(G, y):
    """Greedy-modularity communities -> flag those with high fraud rate as rings."""
    print("Detecting communities (fraud rings) ...")
    comms = list(nx.community.greedy_modularity_communities(G))
    rows, node_comm = [], {}
    for cid, members in enumerate(comms):
        members = list(members)
        for m in members:
            node_comm[m] = cid
        frauds = int(sum(int(y.iloc[m]) for m in members))
        rate = frauds / len(members) if members else 0
        rows.append({
            "community_id": cid,
            "size": len(members),
            "fraud_count": frauds,
            "fraud_rate": round(rate, 3),
            "members": ";".join(map(str, members[:50])),  # cap for readability
        })
    ring_df = pd.DataFrame(rows).sort_values("fraud_rate", ascending=False)
    return ring_df, node_comm


def main():
    X, y, df = load_clean()

    rel_cols = find_relationship_columns(df)
    if rel_cols:
        print(f"REAL relationship columns found: {rel_cols} -> building transaction graph")
        G = build_real_graph(df, rel_cols)
        mode = "real"
    else:
        print("No relationship columns -> building k-NN SIMILARITY graph (proxy).")
        print("  NOTE: edges are feature-similarity, NOT real money flow. Documented limitation.")
        G = build_similarity_graph(X)
        mode = "similarity"

    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges ({mode})")

    feats = compute_features(G)
    feats["target"] = y.values

    ring_df, node_comm = detect_rings(G, y)
    feats["community_id"] = feats["account_idx"].map(node_comm).fillna(-1).astype(int)

    feats_path = os.path.join(HERE, "graph_features.csv")
    rings_path = os.path.join(HERE, "fraud_rings.csv")
    feats.to_csv(feats_path, index=False)
    ring_df.to_csv(rings_path, index=False)

    print(f"\nSaved {feats_path}")
    print(f"Saved {rings_path}")
    print("\nTop suspected fraud rings (by fraud_rate):")
    print(ring_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
