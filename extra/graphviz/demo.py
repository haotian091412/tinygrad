#!/usr/bin/env python3
import sys
import time
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/10/tinygrad')

from tinygrad import Tensor
from extra.graphviz import visualize, extract_compute_graph, register_graph

def demo_simple():
    print("=" * 60)
    print("Demo 1: Simple arithmetic")
    print("=" * 60)
    
    a = Tensor([1, 2, 3, 4])
    b = Tensor([5, 6, 7, 8])
    c = a + b
    d = c * 2
    
    graph = extract_compute_graph(d)
    graph_id = register_graph(graph)
    
    print(f"  Graph ID: {graph_id}")
    print(f"  Nodes: {len(graph.nodes)}")
    print(f"  Edges: {len(graph.edges)}")
    
    ops = set(node.op for node in graph.nodes.values())
    print(f"  Operators: {sorted(ops)}")
    
    return graph_id

def demo_matmul():
    print("\n" + "=" * 60)
    print("Demo 2: Matrix multiplication")
    print("=" * 60)
    
    x = Tensor.ones((2, 3))
    w = Tensor.ones((3, 4))
    y = x @ w
    
    graph = extract_compute_graph(y)
    graph_id = register_graph(graph)
    
    print(f"  Graph ID: {graph_id}")
    print(f"  Nodes: {len(graph.nodes)}")
    print(f"  Edges: {len(graph.edges)}")
    
    ops = set(node.op for node in graph.nodes.values())
    print(f"  Operators: {sorted(ops)}")
    
    return graph_id

def demo_mlp():
    print("\n" + "=" * 60)
    print("Demo 3: MLP forward pass")
    print("=" * 60)
    
    x = Tensor.randn((4, 16))
    w1 = Tensor.randn((16, 32))
    b1 = Tensor.randn((32,))
    w2 = Tensor.randn((32, 10))
    b2 = Tensor.randn((10,))
    
    h = x.matmul(w1) + b1
    h = h.relu()
    out = h.matmul(w2) + b2
    out = out.softmax()
    
    graph = extract_compute_graph(out)
    graph_id = register_graph(graph)
    
    print(f"  Graph ID: {graph_id}")
    print(f"  Nodes: {len(graph.nodes)}")
    print(f"  Edges: {len(graph.edges)}")
    
    ops = set(node.op for node in graph.nodes.values())
    print(f"  Operators: {sorted(ops)}")
    
    return graph_id

def main():
    print("=" * 60)
    print("tinygrad Compute Graph Visualizer - Interactive Demo")
    print("=" * 60)
    
    graph_ids = []
    
    graph_ids.append(demo_simple())
    graph_ids.append(demo_matmul())
    graph_ids.append(demo_mlp())
    
    print("\n" + "=" * 60)
    print("Starting visualization server...")
    print("=" * 60)
    
    from extra.graphviz import start_server
    server, url = start_server(port=8080, open_browser=True)
    
    print(f"\nServer running at: {url}")
    print(f"Registered {len(graph_ids)} graphs:")
    for gid in graph_ids:
        print(f"  - {gid}")
    
    print("\n" + "=" * 60)
    print("Usage:")
    print("  1. Open your browser to the URL above")
    print("  2. Select a graph from the dropdown")
    print("  3. Click nodes to see their details")
    print("  4. Click expand/collapse arrows (▶/▼) to navigate")
    print("=" * 60)
    
    try:
        print("\nServer running. Press Ctrl+C to stop...")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping server...")

if __name__ == '__main__':
    main()
