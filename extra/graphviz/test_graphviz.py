#!/usr/bin/env python3
import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/10/tinygrad')

from tinygrad import Tensor
from extra.graphviz import visualize, extract_compute_graph

def test_basic():
    print("Test 1: Basic arithmetic")
    a = Tensor([1, 2, 3, 4])
    b = Tensor([5, 6, 7, 8])
    c = a + b
    d = c * 2
    
    graph = extract_compute_graph(d)
    print(f"  Nodes: {len(graph.nodes)}")
    print(f"  Edges: {len(graph.edges)}")
    
    for nid, node in graph.nodes.items():
        print(f"    Node {nid}: {node.op} {node.dtype} {node.shape}")
    
    return True

def test_matmul():
    print("\nTest 2: Matrix multiplication")
    a = Tensor.ones((2, 3))
    b = Tensor.ones((3, 4))
    c = a @ b
    
    graph = extract_compute_graph(c)
    print(f"  Nodes: {len(graph.nodes)}")
    print(f"  Edges: {len(graph.edges)}")
    
    ops = set(node.op for node in graph.nodes.values())
    print(f"  Unique ops: {ops}")
    
    return True

def test_mlp():
    print("\nTest 3: Simple MLP-like computation")
    x = Tensor.randn((8, 64))
    w1 = Tensor.randn((64, 128))
    b1 = Tensor.randn((128,))
    w2 = Tensor.randn((128, 10))
    b2 = Tensor.randn((10,))
    
    h = x.matmul(w1) + b1
    h = h.relu()
    out = h.matmul(w2) + b2
    out = out.softmax()
    
    graph = extract_compute_graph(out)
    print(f"  Nodes: {len(graph.nodes)}")
    print(f"  Edges: {len(graph.edges)}")
    
    ops = set(node.op for node in graph.nodes.values())
    print(f"  Unique ops: {ops}")
    
    return True

def test_gradient():
    print("\nTest 4: With gradient tracking")
    x = Tensor([1, 2, 3, 4], requires_grad=True)
    y = Tensor([5, 6, 7, 8], requires_grad=True)
    z = x * y + x.sum()
    
    graph = extract_compute_graph(z)
    print(f"  Nodes: {len(graph.nodes)}")
    print(f"  Edges: {len(graph.edges)}")
    
    return True

if __name__ == '__main__':
    print("=" * 60)
    print("Testing tinygrad Compute Graph Visualizer")
    print("=" * 60)
    
    tests = [
        test_basic,
        test_matmul,
        test_mlp,
        test_gradient
    ]
    
    all_passed = True
    for test in tests:
        try:
            passed = test()
            if passed:
                print(f"  ✓ PASSED")
            else:
                print(f"  ✗ FAILED")
                all_passed = False
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("All tests passed!")
    else:
        print("Some tests failed!")
    print("=" * 60)
    
    print("\nTo start the visualizer with a live demo, run:")
    print("  python -c \"from tinygrad import Tensor; from extra.graphviz import visualize; x = Tensor.ones((3,4)); y = Tensor.ones((4,5)); z = x@y + 1; visualize(z)\"")
