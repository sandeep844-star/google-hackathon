import torch
import json
from pathlib import Path
from torch_geometric.data import Data


def build_graph(dataset_path):
    file_path = Path(dataset_path) / "data.json"

    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found")

    data = json.loads(file_path.read_text())

    if not data:
        raise ValueError("Dataset is empty")

    edge_index = torch.tensor(
        [(int(d["source"]), int(d["target"])) for d in data],
        dtype=torch.long
    ).t().contiguous()

    num_nodes = int(edge_index.max()) + 1
    x = torch.randn(num_nodes, 16)

    print("✅ Graph built")
    print("Nodes:", num_nodes)
    print("Edges:", edge_index.shape[1])

    return Data(x=x, edge_index=edge_index)