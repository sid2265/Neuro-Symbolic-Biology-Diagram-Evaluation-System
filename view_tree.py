import json
from collections import defaultdict

with open("ontology/reference_graphs/reference_graph_001.json", "r", encoding="utf-8") as f:
    graph = json.load(f)

nodes = {n["node_id"]: n["label"] for n in graph["nodes"]}
children = defaultdict(list)

for edge in graph["edges"]:
    children[edge["source"]].append((edge["relation"], edge["target"]))

def print_tree(node_id, prefix="", relation=None, visited=None):
    if visited is None:
        visited = set()
    rel_text = f"-[{relation}]-> " if relation else ""
    print(f"{prefix}{rel_text}{nodes[node_id]} ({node_id})")
    if node_id in visited:
        return
    visited.add(node_id)
    for i, (rel, target) in enumerate(children[node_id]):
        branch = "└── " if i == len(children[node_id]) - 1 else "├── "
        print_tree(target, prefix + ("    " if "└" in prefix else "") + branch, rel, visited.copy())

print("Neuron Reference Graph Tree:\n")
print_tree("neuron_001")