"""
Track 2 — Part C: Graph Neural Network (GraphSAGE) for mule detection.

Node = account, node features = cleaned account features, edges = same graph as Part A
(real relationships if present, else k-NN similarity). Learns to flag accounts using
BOTH their own features AND their neighbours.

Requires: torch, torch-geometric
Run (after graph_features.py builds the graph idea):  python track2_graph/gnn_model.py
"""
import os
import numpy as np
import pandas as pd

from common import load_clean, find_relationship_columns
from graph_features import build_similarity_graph, build_real_graph

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    try:
        import torch
        import torch.nn.functional as F
        from torch_geometric.data import Data
        from torch_geometric.nn import SAGEConv
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import roc_auc_score, average_precision_score
    except Exception as e:
        print("Install GNN deps first:  pip install torch torch-geometric")
        print("Import error:", e)
        return

    X, y, df = load_clean()

    rel = find_relationship_columns(df)
    G = build_real_graph(df, rel) if rel else build_similarity_graph(X)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
          f"({'real' if rel else 'similarity'})")

    # tensors
    Xs = StandardScaler().fit_transform(X.values).astype(np.float32)
    x = torch.tensor(Xs)
    yt = torch.tensor(y.values, dtype=torch.long)
    edges = np.array(G.edges()).T if G.number_of_edges() else np.zeros((2, 0))
    edge_index = torch.tensor(np.hstack([edges, edges[::-1]]), dtype=torch.long)  # undirected
    data = Data(x=x, edge_index=edge_index, y=yt)

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=42)
    train_mask = torch.zeros(len(y), dtype=torch.bool); train_mask[tr] = True
    test_mask = torch.zeros(len(y), dtype=torch.bool); test_mask[te] = True

    class SAGE(torch.nn.Module):
        def __init__(self, in_dim, hid=64):
            super().__init__()
            self.c1 = SAGEConv(in_dim, hid)
            self.c2 = SAGEConv(hid, 2)
        def forward(self, x, ei):
            x = F.relu(self.c1(x, ei))
            x = F.dropout(x, p=0.3, training=self.training)
            return self.c2(x, ei)

    model = SAGE(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    # weighted loss for the ~1% positive class
    w = torch.tensor([1.0, float((y == 0).sum() / max(1, y.sum()))], dtype=torch.float32)

    print("Training GraphSAGE ...")
    for epoch in range(1, 201):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask], weight=w)
        loss.backward(); opt.step()
        if epoch % 40 == 0:
            print(f"  epoch {epoch}  loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        prob = F.softmax(model(data.x, data.edge_index), dim=1)[:, 1].numpy()

    yte = y.values[te]
    print("\n=== GraphSAGE results (held-out 30%) ===")
    print(f"ROC-AUC: {roc_auc_score(yte, prob[te]):.3f}")
    print(f"PR-AUC : {average_precision_score(yte, prob[te]):.3f}")

    pd.DataFrame({"account_idx": idx, "mule_probability": prob,
                  "target": y.values}).sort_values(
        "mule_probability", ascending=False).to_csv(
        os.path.join(HERE, "gnn_scores.csv"), index=False)
    print(f"Saved {os.path.join(HERE, 'gnn_scores.csv')}")


if __name__ == "__main__":
    main()
