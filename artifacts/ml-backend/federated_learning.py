import copy
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from gnn_model import GCNModel


def train_local_model(model, data, epochs=20, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    model.train()
    losses = []

    y_train = data.y[data.train_mask]
    num_normal = (y_train == 0).sum().float()
    num_fraud = (y_train == 1).sum().float()
    if num_fraud > 0:
        class_weights = torch.tensor([1.0, num_normal / num_fraud])
    else:
        class_weights = torch.tensor([1.0, 5.0])

    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask], weight=class_weights)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses


def federated_average(global_model, local_models, weights=None):
    if weights is None:
        weights = [1.0 / len(local_models)] * len(local_models)

    global_state = global_model.state_dict()
    for key in global_state:
        global_state[key] = torch.zeros_like(global_state[key], dtype=torch.float32)
        for i, local_model in enumerate(local_models):
            local_state = local_model.state_dict()
            global_state[key] += weights[i] * local_state[key].float()

    global_model.load_state_dict(global_state)
    return global_model


def split_graph_data(data, num_splits=3):
    num_nodes = data.x.shape[0]
    indices = torch.randperm(num_nodes)
    split_size = num_nodes // num_splits
    splits = []

    for i in range(num_splits):
        start = i * split_size
        end = (i + 1) * split_size if i < num_splits - 1 else num_nodes
        node_subset = indices[start:end]
        node_set = set(node_subset.tolist())

        edge_mask = torch.tensor([
            (src.item() in node_set and dst.item() in node_set)
            for src, dst in zip(data.edge_index[0], data.edge_index[1])
        ])

        if edge_mask.sum() == 0:
            edge_index_sub = torch.zeros((2, 0), dtype=torch.long)
        else:
            edge_index_sub = data.edge_index[:, edge_mask]
            node_map = {old: new for new, old in enumerate(sorted(node_set))}
            edge_index_sub = torch.tensor([
                [node_map[e.item()] for e in edge_index_sub[0]],
                [node_map[e.item()] for e in edge_index_sub[1]]
            ], dtype=torch.long)

        node_list = sorted(node_set)
        x_sub = data.x[node_list]
        y_sub = data.y[node_list]
        train_mask_sub = data.train_mask[node_list] if data.train_mask is not None else torch.ones(len(node_list), dtype=torch.bool)

        sub_data = Data(
            x=x_sub,
            edge_index=edge_index_sub,
            y=y_sub,
            train_mask=train_mask_sub
        )
        splits.append(sub_data)

    return splits


def run_federated_learning(global_model, data, num_clients=3, local_epochs=20, rounds=1):
    print(f"\n[Federated Learning] Starting with {num_clients} clients, {local_epochs} local epochs, {rounds} round(s)")
    splits = split_graph_data(data, num_splits=num_clients)
    client_sizes = [s.x.shape[0] for s in splits]
    total = sum(client_sizes)
    weights = [s / total for s in client_sizes]

    all_losses = []

    for round_num in range(rounds):
        print(f"\n  Round {round_num + 1}/{rounds}")
        local_models = []
        for i, split_data in enumerate(splits):
            local_model = copy.deepcopy(global_model)
            local_model, losses = train_local_model(local_model, split_data, epochs=local_epochs)
            local_models.append(local_model)
            print(f"    Client {i+1}: nodes={split_data.x.shape[0]}, final_loss={losses[-1]:.4f}")
            all_losses.extend(losses)

        global_model = federated_average(global_model, local_models, weights=weights)
        print(f"  Federated averaging complete (round {round_num + 1})")

    return global_model, all_losses
