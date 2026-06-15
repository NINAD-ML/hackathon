import pandas as pd
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "/Users/ninad/hackathon/DataSet.csv"
TARGET = "F3924"
DROP_COLS = ["Unnamed: 0", "F2230", "F3912"]

print("Loading data...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

GRAPH_COLS = ["F3886", "F3889", "F3890", "F3891", "F3892", "F3893"]
for c in GRAPH_COLS:
    if c in df.columns:
        df[c] = df[c].fillna("Missing").astype(str)

print("Building graph...")
G = nx.Graph()

# Step 2: Create account nodes
for idx in df.index:
    fraud_val = int(df.loc[idx, TARGET])
    G.add_node(f"ACC_{idx}", node_type="account", fraud=fraud_val)

# Step 3: Connect attributes
for c in GRAPH_COLS:
    if c not in df.columns: continue
    for idx, row in df.iterrows():
        val = row[c]
        attr_node = f"{c}_{val}"
        if not G.has_node(attr_node):
            G.add_node(attr_node, node_type="attribute")
        G.add_edge(f"ACC_{idx}", attr_node)

print(f"Graph created: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# Step 6: Attribute Risk Table
print("\nCalculating attribute risk...")
attr_stats = []
attribute_nodes = [n for n, attr in G.nodes(data=True) if attr["node_type"] == "attribute"]

for attr_node in attribute_nodes:
    # accounts connected to this attribute
    acc_neighbors = [n for n in G.neighbors(attr_node) if G.nodes[n]["node_type"] == "account"]
    total_accs = len(acc_neighbors)
    if total_accs == 0: continue
    
    fraud_accs = sum(1 for n in acc_neighbors if G.nodes[n]["fraud"] == 1)
    fraud_rate = (fraud_accs / total_accs) * 100
    
    attr_stats.append({
        "Attribute": attr_node,
        "Total Accounts": total_accs,
        "Fraud Accounts": fraud_accs,
        "Fraud %": round(fraud_rate, 4)
    })

attr_df = pd.DataFrame(attr_stats).sort_values("Fraud %", ascending=False)

# Step 4: Community Detection
print("\nRunning community detection... (Using Louvain if available for speed on bipartite hubs)")
try:
    from networkx.algorithms.community import louvain_communities
    communities = list(louvain_communities(G, seed=42))
    print("-> Successfully used Louvain_communities.")
except ImportError:
    print("-> Louvain not available in this NetworkX version, falling back to greedy_modularity_communities...")
    communities = list(greedy_modularity_communities(G))

print(f"\n--- Output 1 ---")
print(f"Total Communities: {len(communities)}")
sizes = [len(c) for c in communities]
print(f"Largest Community Size: {max(sizes)}")

# Step 5: Fraud Rate per Community
comm_stats = []
for i, comm in enumerate(communities):
    account_nodes = [n for n in comm if G.nodes[n]["node_type"] == "account"]
    total_accs = len(account_nodes)
    if total_accs == 0: continue
    
    fraud_accs = sum(1 for n in account_nodes if G.nodes[n]["fraud"] == 1)
    fraud_rate = (fraud_accs / total_accs) * 100
    
    comm_stats.append({
        "Community": f"C{i+1}",
        "Accounts": total_accs,
        "Frauds": fraud_accs,
        "Fraud Rate %": round(fraud_rate, 4)
    })

comm_df = pd.DataFrame(comm_stats).sort_values("Fraud Rate %", ascending=False)

print("\n--- Output 2: Top 10 Communities by Fraud % ---")
print(comm_df.head(10).to_string(index=False))

print("\n--- Output 3: Top 20 Attribute Nodes by Fraud % ---")
print(attr_df.head(20).to_string(index=False))
