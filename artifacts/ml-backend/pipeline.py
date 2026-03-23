import os
import pandas as pd
import numpy as np
import networkx as nx
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, accuracy_score

from gnn_model import GCNModel, get_predictions
from federated_learning import run_federated_learning


DATA_PATH = os.path.join(os.path.dirname(__file__), "../../attached_assets/multi_bank_aml_dataset_1774248629779.csv")


def load_and_preprocess(path=None, sample_size=500):
    if path is None:
        path = DATA_PATH

    df = pd.read_csv(path)

    df = df.dropna(subset=["from_account", "to_account", "amount"])

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["amount"])

    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    scaler = MinMaxScaler()
    df["amount_norm"] = scaler.fit_transform(df[["amount"]])

    return df


def build_graph(df):
    G = nx.DiGraph()

    for _, row in df.iterrows():
        src = row["from_account"]
        dst = row["to_account"]
        amt = row["amount_norm"]
        raw_amt = row["amount"]

        G.add_edge(src, dst, amount=amt, raw_amount=raw_amt)

    return G


def compute_node_features(G, df):
    nodes = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}

    features = []
    for node in nodes:
        out_degree = G.out_degree(node)
        in_degree = G.in_degree(node)
        total_degree = out_degree + in_degree

        out_edges = G.out_edges(node, data=True)
        in_edges = G.in_edges(node, data=True)

        out_amount = sum(d.get("amount", 0) for _, _, d in out_edges)
        in_amount = sum(d.get("amount", 0) for _, _, d in in_edges)
        total_amount = out_amount + in_amount

        out_freq = out_degree
        in_freq = in_degree
        total_freq = total_degree

        features.append([
            float(out_degree),
            float(in_degree),
            float(total_degree),
            float(out_amount),
            float(in_amount),
            float(total_amount),
            float(out_freq),
            float(in_freq),
            float(total_freq),
        ])

    feature_arr = np.array(features, dtype=np.float32)
    if feature_arr.max() > 0:
        scaler = MinMaxScaler()
        feature_arr = scaler.fit_transform(feature_arr).astype(np.float32)

    return nodes, node_to_idx, feature_arr


def generate_labels(G, nodes, node_to_idx, df, high_amount_thresh=0.7, high_degree_thresh=None):
    labels = np.zeros(len(nodes), dtype=np.int64)

    fraud_accounts = set()
    if "label" in df.columns:
        fraud_txns = df[df["label"] == 1]
        for _, row in fraud_txns.iterrows():
            fraud_accounts.add(row["from_account"])
            fraud_accounts.add(row["to_account"])

    for i, node in enumerate(nodes):
        if node in fraud_accounts:
            labels[i] = 1

    fraud_ratio = labels.sum() / len(labels) if len(labels) > 0 else 0

    if fraud_ratio < 0.08:
        if high_degree_thresh is None:
            degrees = [G.out_degree(n) + G.in_degree(n) for n in nodes]
            high_degree_thresh = np.percentile(degrees, 80)

        normal_indices = np.where(labels == 0)[0]
        target_fraud = max(int(len(nodes) * 0.12), labels.sum())
        needed = target_fraud - labels.sum()

        if needed > 0 and len(normal_indices) > 0:
            node_scores = []
            for idx in normal_indices:
                node = nodes[idx]
                out_edges = list(G.out_edges(node, data=True))
                in_edges = list(G.in_edges(node, data=True))
                high_out = any(d.get("amount", 0) > high_amount_thresh for _, _, d in out_edges)
                high_in = any(d.get("amount", 0) > high_amount_thresh for _, _, d in in_edges)
                deg = G.out_degree(node) + G.in_degree(node)
                score = (1 if high_out else 0) + (1 if high_in else 0) + (1 if deg > high_degree_thresh else 0)
                node_scores.append((idx, score, deg))

            node_scores.sort(key=lambda x: (-x[1], -x[2]))
            for idx, _, _ in node_scores[:needed]:
                labels[idx] = 1

    return labels


def build_pyg_data(G, nodes, node_to_idx, features, labels):
    x = torch.tensor(features, dtype=torch.float)
    y = torch.tensor(labels, dtype=torch.long)

    edges = list(G.edges())
    if len(edges) > 0:
        edge_src = [node_to_idx[s] for s, _ in edges]
        edge_dst = [node_to_idx[d] for _, d in edges]
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    num_nodes = len(nodes)
    perm = torch.randperm(num_nodes)
    train_size = int(0.8 * num_nodes)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[perm[:train_size]] = True

    data = Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask)
    return data


def train_final_model(model, data, epochs=30, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    losses = []

    y_train = data.y[data.train_mask]
    num_normal = (y_train == 0).sum().float()
    num_fraud = (y_train == 1).sum().float()
    if num_fraud > 0:
        class_weights = torch.tensor([1.0, num_normal / num_fraud])
    else:
        class_weights = torch.tensor([1.0, 5.0])

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask], weight=class_weights)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                out_eval = model(data.x, data.edge_index)
                preds = out_eval.argmax(dim=1)
                acc = (preds == data.y).float().mean().item()
            print(f"  Epoch {epoch+1:2d}/{epochs} | Loss: {loss.item():.4f} | Acc: {acc:.4f}")
            losses.append({"epoch": epoch + 1, "loss": round(loss.item(), 4), "accuracy": round(acc, 4)})

    return model, losses


def compute_risk_scores(model, data, nodes, threshold=0.3):
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        probs = F.softmax(out, dim=1)
        fraud_probs = probs[:, 1].numpy()

    risk_scores = {nodes[i]: float(round(fraud_probs[i], 4)) for i in range(len(nodes))}

    suspicious = [n for n, score in risk_scores.items() if score > threshold]
    return risk_scores, suspicious


def get_important_nodes(G, nodes, risk_scores, top_k=10):
    node_scores = []
    for node in nodes:
        degree = G.out_degree(node) + G.in_degree(node)
        risk = risk_scores.get(node, 0)
        combined = 0.6 * risk + 0.4 * (degree / max(1, max(G.out_degree(n) + G.in_degree(n) for n in nodes)))
        node_scores.append((node, combined, degree, risk))

    node_scores.sort(key=lambda x: -x[1])
    return node_scores[:top_k]


def run_full_pipeline():
    print("=" * 60)
    print("AML Graph-Based Detection Pipeline")
    print("=" * 60)

    print("\n[1] Loading and preprocessing data...")
    df = load_and_preprocess()
    print(f"  Transactions loaded: {len(df)}")
    print(f"  Unique accounts: {len(set(df['from_account'].tolist() + df['to_account'].tolist()))}")

    print("\n[2] Building transaction graph...")
    G = build_graph(df)
    print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

    print("\n[3] Computing node features...")
    nodes, node_to_idx, features = compute_node_features(G, df)
    print(f"  Feature shape: {features.shape}")

    print("\n[4] Generating labels via anomaly rules...")
    labels = generate_labels(G, nodes, node_to_idx, df)
    print(f"  Fraud nodes: {labels.sum()}, Normal nodes: {(labels == 0).sum()}")

    print("\n[5] Building PyTorch Geometric data object...")
    data = build_pyg_data(G, nodes, node_to_idx, features, labels)
    print(f"  x: {data.x.shape}, edge_index: {data.edge_index.shape}, y: {data.y.shape}")

    print("\n[6] Initializing 2-layer GCN model...")
    in_channels = features.shape[1]
    global_model = GCNModel(in_channels=in_channels, hidden_channels=64, out_channels=2)
    print(f"  Model: GCN (in={in_channels}, hidden=64, out=2)")

    print("\n[7] Federated Learning simulation (3 clients)...")
    global_model, fed_losses = run_federated_learning(
        global_model, data, num_clients=3, local_epochs=20, rounds=1
    )

    print("\n[8] Final training of global model (30 epochs)...")
    global_model, training_log = train_final_model(global_model, data, epochs=30, lr=0.01)

    print("\n[9] Computing risk scores...")
    risk_scores, suspicious_accounts = compute_risk_scores(global_model, data, nodes, threshold=0.5)
    print(f"  Suspicious accounts: {len(suspicious_accounts)}")
    print(f"  Risk score range: [{min(risk_scores.values()):.4f}, {max(risk_scores.values()):.4f}]")

    print("\n[10] Evaluating model (confusion matrix)...")
    global_model.eval()
    with torch.no_grad():
        out = global_model(data.x, data.edge_index)
        preds = out.argmax(dim=1).numpy()

    true_labels = labels
    acc = accuracy_score(true_labels, preds)
    cm = confusion_matrix(true_labels, preds).tolist()
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Confusion Matrix: {cm}")

    print("\n[11] Identifying important nodes (explainability)...")
    important = get_important_nodes(G, nodes, risk_scores, top_k=10)
    print("  Top influential nodes:")
    for node, score, deg, risk in important[:5]:
        print(f"    {node}: combined_score={score:.4f}, degree={deg}, risk={risk:.4f}")

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)

    return {
        "G": G,
        "nodes": nodes,
        "data": data,
        "model": global_model,
        "risk_scores": risk_scores,
        "suspicious_accounts": suspicious_accounts,
        "accuracy": round(acc, 4),
        "confusion_matrix": cm,
        "training_log": training_log,
        "important_nodes": important,
        "fed_losses": fed_losses,
        "total_transactions": len(df),
        "total_accounts": len(nodes),
    }


if __name__ == "__main__":
    results = run_full_pipeline()
