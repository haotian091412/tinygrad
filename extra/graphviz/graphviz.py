#!/usr/bin/env python3
from __future__ import annotations
import json
import threading
import time
import webbrowser
import socket
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse
from typing import Any, Iterator
from dataclasses import dataclass, field

from tinygrad.tensor import Tensor
from tinygrad.uop.ops import UOp, Ops, GroupOp
from tinygrad.dtype import DType
from tinygrad.helpers import getenv, Context, START_TIME, colored, temp

@dataclass
class ComputeGraphNode:
    id: int
    op: str
    dtype: str
    shape: tuple[int, ...] | None
    arg: Any
    srcs: list[int]
    device: str | None
    is_buffer: bool = False
    is_const: bool = False

@dataclass
class ComputeGraph:
    nodes: dict[int, ComputeGraphNode] = field(default_factory=dict)
    edges: list[tuple[int, int]] = field(default_factory=list)
    
    def add_node(self, uop: UOp) -> ComputeGraphNode:
        node_id = id(uop)
        if node_id in self.nodes:
            return self.nodes[node_id]
        
        shape = None
        try:
            if uop._shape is not None:
                shape = tuple(int(x) if not isinstance(x, UOp) else x for x in uop._shape)
        except Exception:
            pass
        
        device = None
        if uop.op is Ops.DEVICE:
            device = uop.arg
        elif hasattr(uop, '_device'):
            device = uop._device
        
        node = ComputeGraphNode(
            id=node_id,
            op=str(uop.op).split('.')[-1],
            dtype=str(uop.dtype),
            shape=shape,
            arg=uop.arg,
            srcs=[id(s) for s in uop.src],
            device=device,
            is_buffer=uop.op is Ops.BUFFER,
            is_const=uop.op in {Ops.CONST, Ops.VCONST}
        )
        
        self.nodes[node_id] = node
        
        for src in uop.src:
            src_node = self.add_node(src)
            self.edges.append((src_node.id, node_id))
        
        return node
    
    def to_dict(self) -> dict[str, Any]:
        nodes_dict = {}
        for nid, node in self.nodes.items():
            nodes_dict[str(nid)] = {
                'id': str(nid),
                'op': node.op,
                'dtype': node.dtype,
                'shape': node.shape,
                'arg': _make_json_serializable(node.arg),
                'srcs': [str(s) for s in node.srcs],
                'device': node.device,
                'is_buffer': node.is_buffer,
                'is_const': node.is_const
            }
        
        return {
            'nodes': nodes_dict,
            'edges': [[str(e[0]), str(e[1])] for e in self.edges]
        }

def _make_json_serializable(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return list(obj)
    if hasattr(obj, '__dict__'):
        return str(obj)
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)

def extract_compute_graph(tensor: Tensor) -> ComputeGraph:
    graph = ComputeGraph()
    graph.add_node(tensor.uop)
    return graph

def graph_to_tree(graph: ComputeGraph, root_ids: list[int]) -> dict[str, Any]:
    nodes = graph.nodes
    edges = graph.edges
    
    consumers: dict[int, list[int]] = {}
    for src, dst in edges:
        consumers.setdefault(src, []).append(dst)
    
    providers: dict[int, list[int]] = {}
    for src, dst in edges:
        providers.setdefault(dst, []).append(src)
    
    def build_node(node_id: int, visited: set[int] | None = None) -> dict[str, Any] | None:
        if visited is None:
            visited = set()
        if node_id in visited:
            return None
        visited.add(node_id)
        
        if node_id not in nodes:
            return None
        
        node = nodes[node_id]
        children = []
        for src_id in node.srcs:
            child = build_node(src_id, visited.copy())
            if child:
                children.append(child)
        
        return {
            'id': str(node_id),
            'op': node.op,
            'dtype': node.dtype,
            'shape': node.shape,
            'arg': _make_json_serializable(node.arg),
            'device': node.device,
            'is_buffer': node.is_buffer,
            'is_const': node.is_const,
            'children': children
        }
    
    roots = []
    for root_id in root_ids:
        root = build_node(root_id)
        if root:
            roots.append(root)
    
    return {'roots': roots}

_graph_store: dict[str, ComputeGraph] = {}
_next_graph_id = 0
_store_lock = threading.Lock()

def register_graph(graph: ComputeGraph) -> str:
    global _next_graph_id
    with _store_lock:
        graph_id = f"graph_{_next_graph_id}"
        _next_graph_id += 1
        _graph_store[graph_id] = graph
        return graph_id

def get_graph(graph_id: str) -> ComputeGraph | None:
    with _store_lock:
        return _graph_store.get(graph_id)

def list_graphs() -> list[dict[str, str]]:
    with _store_lock:
        return [{'id': gid, 'node_count': len(g.nodes)} for gid, g in _graph_store.items()]

class GraphVizHandler(BaseHTTPRequestHandler):
    def send_json(self, data: dict, status_code: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    
    def send_html(self, html: str, status_code: int = 200):
        body = html.encode('utf-8')
        self.send_response(status_code)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    
    def log_message(self, format, *args):
        pass
    
    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        
        if url.path == '/' or url.path == '/index.html':
            self.send_html(INDEX_HTML)
            return
        
        if url.path == '/api/graphs':
            self.send_json({'graphs': list_graphs()})
            return
        
        if url.path == '/api/graph':
            graph_id = query.get('id', [None])[0]
            if not graph_id:
                self.send_json({'error': 'Missing graph id'}, 400)
                return
            
            graph = get_graph(graph_id)
            if not graph:
                self.send_json({'error': 'Graph not found'}, 404)
                return
            
            root_ids = query.get('root', [])
            if not root_ids:
                all_srcs = set()
                for e in graph.edges:
                    all_srcs.add(e[0])
                all_dsts = set(e[1] for e in graph.edges)
                root_ids = [nid for nid in graph.nodes if nid not in all_srcs or nid not in all_dsts]
                if not root_ids:
                    root_ids = list(graph.nodes.keys())
            else:
                root_ids = [int(r) for r in root_ids]
            
            self.send_json({
                'graph': graph.to_dict(),
                'tree': graph_to_tree(graph, root_ids)
            })
            return
        
        if url.path == '/api/node':
            graph_id = query.get('graph_id', [None])[0]
            node_id = query.get('node_id', [None])[0]
            
            if not graph_id or not node_id:
                self.send_json({'error': 'Missing graph_id or node_id'}, 400)
                return
            
            graph = get_graph(graph_id)
            if not graph:
                self.send_json({'error': 'Graph not found'}, 404)
                return
            
            try:
                nid = int(node_id)
            except ValueError:
                self.send_json({'error': 'Invalid node_id'}, 400)
                return
            
            if nid not in graph.nodes:
                self.send_json({'error': 'Node not found'}, 404)
                return
            
            node = graph.nodes[nid]
            
            inputs = []
            for src_id in node.srcs:
                if src_id in graph.nodes:
                    src_node = graph.nodes[src_id]
                    inputs.append({
                        'id': str(src_id),
                        'op': src_node.op,
                        'dtype': src_node.dtype,
                        'shape': src_node.shape
                    })
            
            outputs = []
            for src, dst in graph.edges:
                if src == nid and dst in graph.nodes:
                    dst_node = graph.nodes[dst]
                    outputs.append({
                        'id': str(dst),
                        'op': dst_node.op,
                        'dtype': dst_node.dtype,
                        'shape': dst_node.shape
                    })
            
            self.send_json({
                'id': str(nid),
                'op': node.op,
                'dtype': node.dtype,
                'shape': node.shape,
                'arg': _make_json_serializable(node.arg),
                'device': node.device,
                'is_buffer': node.is_buffer,
                'is_const': node.is_const,
                'inputs': inputs,
                'outputs': outputs
            })
            return
        
        self.send_json({'error': 'Not found'}, 404)

def start_server(port: int = 8080, open_browser: bool = True) -> tuple[HTTPServer, str]:
    host = '127.0.0.1'
    
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((host, port)) == 0:
            for p in range(port + 1, port + 100):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
                    if s2.connect_ex((host, p)) != 0:
                        port = p
                        break
    
    server = HTTPServer((host, port), GraphVizHandler)
    url = f"http://{host}:{port}"
    
    print(colored(f"*** GraphViz server starting at {url}", "green"))
    
    if open_browser:
        webbrowser.open(url)
    
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    
    return server, url

def visualize(tensor: Tensor, port: int = 8080, open_browser: bool = True) -> str:
    graph = extract_compute_graph(tensor)
    graph_id = register_graph(graph)
    print(f"Extracted compute graph with {len(graph.nodes)} nodes and {len(graph.edges)} edges")
    
    server, url = start_server(port=port, open_browser=open_browser)
    return url

INDEX_HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>tinygrad Compute Graph</title>
  <style>
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 14px;
      background: #1a1a2e;
      color: #eee;
      overflow: hidden;
    }
    #app {
      display: flex;
      width: 100%;
      height: 100%;
    }
    #tree-panel {
      width: 40%;
      min-width: 300px;
      max-width: 600px;
      height: 100%;
      overflow-y: auto;
      border-right: 1px solid #333;
      padding: 16px;
    }
    #detail-panel {
      flex: 1;
      height: 100%;
      overflow-y: auto;
      padding: 16px;
    }
    h1, h2, h3 { margin-top: 0; }
    h1 { font-size: 18px; color: #88f; }
    h2 { font-size: 16px; color: #aaf; border-bottom: 1px solid #333; padding-bottom: 8px; }
    h3 { font-size: 14px; color: #ccc; }
    .tree-node {
      cursor: pointer;
      user-select: none;
    }
    .tree-node-content {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 4px 8px;
      border-radius: 4px;
      transition: background 0.15s;
    }
    .tree-node-content:hover { background: #2a2a4e; }
    .tree-node-content.selected { background: #3a3a6e; }
    .expand-btn {
      width: 16px;
      text-align: center;
      color: #888;
      font-size: 12px;
      flex-shrink: 0;
    }
    .expand-btn.placeholder { visibility: hidden; }
    .node-label {
      display: flex;
      gap: 8px;
      align-items: center;
      flex: 1;
    }
    .node-op {
      font-weight: 600;
      color: #fc6;
    }
    .node-op.buffer { color: #6cf; }
    .node-op.const { color: #6f6; }
    .node-shape {
      color: #aaa;
      font-family: monospace;
      font-size: 12px;
    }
    .node-dtype {
      color: #a8a;
      font-size: 12px;
    }
    .node-id {
      color: #666;
      font-size: 11px;
      font-family: monospace;
    }
    .tree-children {
      margin-left: 24px;
      border-left: 1px solid #333;
      padding-left: 4px;
    }
    .empty-msg { color: #666; font-style: italic; }
    .detail-section { margin-bottom: 20px; }
    .detail-row {
      display: flex;
      padding: 6px 0;
      border-bottom: 1px solid #2a2a3e;
    }
    .detail-label {
      width: 100px;
      color: #888;
      flex-shrink: 0;
    }
    .detail-value {
      flex: 1;
      word-break: break-all;
      font-family: monospace;
    }
    .io-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .io-item {
      background: #223;
      border: 1px solid #334;
      border-radius: 4px;
      padding: 8px 12px;
      cursor: pointer;
      transition: border-color 0.15s;
    }
    .io-item:hover { border-color: #66f; }
    .io-item-header {
      display: flex;
      gap: 8px;
      align-items: center;
      margin-bottom: 4px;
    }
    .io-item-op {
      font-weight: 600;
      color: #fc6;
    }
    .io-item-detail {
      font-size: 12px;
      color: #888;
    }
    #graph-selector {
      margin-bottom: 16px;
      padding-bottom: 16px;
      border-bottom: 1px solid #333;
    }
    select {
      background: #2a2a3e;
      color: #eee;
      border: 1px solid #444;
      border-radius: 4px;
      padding: 6px 10px;
      font-size: 14px;
    }
    select:focus { outline: none; border-color: #66f; }
    .loading {
      color: #888;
      font-style: italic;
    }
    .error { color: #f66; }
    .tab {
      display: inline-block;
      padding: 8px 16px;
      margin-right: 4px;
      background: #223;
      border: 1px solid #334;
      border-bottom: none;
      border-radius: 4px 4px 0 0;
      cursor: pointer;
      color: #888;
    }
    .tab.active {
      background: #2a2a4e;
      color: #fff;
      border-color: #445;
    }
    .tab-content {
      background: #2a2a4e;
      border: 1px solid #445;
      border-radius: 0 4px 4px 4px;
      padding: 16px;
    }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .edge-list {
      display: flex;
      flex-direction: column;
      gap: 4px;
      max-height: 300px;
      overflow-y: auto;
    }
    .edge-item {
      display: flex;
      gap: 8px;
      align-items: center;
      padding: 4px 8px;
      background: #223;
      border-radius: 4px;
    }
    .edge-arrow { color: #66f; }
  </style>
</head>
<body>
<div id="app">
  <div id="tree-panel">
    <h1>tinygrad Compute Graph</h1>
    <div id="graph-selector">
      <select id="graph-select" onchange="loadGraph(this.value)">
        <option value="">Loading graphs...</option>
      </select>
    </div>
    <div class="tabs">
      <span class="tab active" onclick="switchTab('tree')">Tree View</span>
      <span class="tab" onclick="switchTab('edges')">Edges</span>
    </div>
    <div id="tab-tree" class="tab-panel active">
      <div id="tree-container"><span class="loading">Loading...</span></div>
    </div>
    <div id="tab-edges" class="tab-panel">
      <div id="edges-container"><span class="loading">Loading...</span></div>
    </div>
  </div>
  <div id="detail-panel">
    <h2>Node Details</h2>
    <div id="detail-container">
      <span class="empty-msg">Click a node to see its details</span>
    </div>
  </div>
</div>

<script>
let currentGraphId = null;
let currentGraph = null;
let selectedNodeId = null;
let expandedNodes = new Set();

async function fetchGraphs() {
  const res = await fetch('/api/graphs');
  const data = await res.json();
  return data.graphs;
}

async function fetchGraph(graphId) {
  const res = await fetch(`/api/graph?id=${encodeURIComponent(graphId)}`);
  return await res.json();
}

async function fetchNodeDetails(graphId, nodeId) {
  const res = await fetch(`/api/node?graph_id=${encodeURIComponent(graphId)}&node_id=${encodeURIComponent(nodeId)}`);
  return await res.json();
}

function formatShape(shape) {
  if (!shape || shape.length === 0) return '()';
  return '(' + shape.map(s => s === null ? '?' : s).join(', ') + ')';
}

function renderNode(node, level) {
  const hasChildren = node.children && node.children.length > 0;
  const isExpanded = expandedNodes.has(node.id);
  
  let opClass = '';
  if (node.is_buffer) opClass = 'buffer';
  else if (node.is_const) opClass = 'const';
  
  const html = `
    <div class="tree-node" data-id="${node.id}">
      <div class="tree-node-content ${selectedNodeId === node.id ? 'selected' : ''}"
           onclick="handleNodeClick(event, '${node.id}')">
        <span class="expand-btn ${hasChildren ? '' : 'placeholder'}">${hasChildren ? (isExpanded ? '▼' : '▶') : ''}</span>
        <span class="node-label">
          <span class="node-op ${opClass}">${escapeHtml(node.op)}</span>
          ${node.shape ? `<span class="node-shape">${escapeHtml(formatShape(node.shape))}</span>` : ''}
          <span class="node-dtype">${escapeHtml(node.dtype)}</span>
          <span class="node-id">#${node.id.substring(0, 8)}</span>
        </span>
      </div>
      ${hasChildren && isExpanded ? `
        <div class="tree-children">
          ${node.children.map(child => renderNode(child, level + 1)).join('')}
        </div>
      ` : ''}
    </div>
  `;
  return html;
}

function escapeHtml(str) {
  if (str == null) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function renderTree(graphData) {
  const container = document.getElementById('tree-container');
  
  if (!graphData || !graphData.tree || !graphData.tree.roots || graphData.tree.roots.length === 0) {
    container.innerHTML = '<span class="empty-msg">No nodes in graph</span>';
    return;
  }
  
  let html = '';
  for (const root of graphData.tree.roots) {
    expandedNodes.add(root.id);
  }
  
  for (const root of graphData.tree.roots) {
    html += renderNode(root, 0);
  }
  
  container.innerHTML = html || '<span class="empty-msg">No nodes in graph</span>';
}

function renderEdges(graphData) {
  const container = document.getElementById('edges-container');
  
  if (!graphData || !graphData.graph || !graphData.graph.edges) {
    container.innerHTML = '<span class="empty-msg">No edges in graph</span>';
    return;
  }
  
  const nodes = graphData.graph.nodes;
  const edges = graphData.graph.edges;
  
  let html = '<div class="edge-list">';
  for (const [srcId, dstId] of edges) {
    const src = nodes[srcId];
    const dst = nodes[dstId];
    if (src && dst) {
      html += `
        <div class="edge-item">
          <span class="io-item-op" onclick="selectNode('${srcId}')" style="cursor:pointer">
            ${escapeHtml(src.op)}
          </span>
          <span class="edge-arrow">→</span>
          <span class="io-item-op" onclick="selectNode('${dstId}')" style="cursor:pointer">
            ${escapeHtml(dst.op)}
          </span>
          <span class="io-item-detail">${escapeHtml(src.dtype)} → ${escapeHtml(dst.dtype)}</span>
        </div>
      `;
    }
  }
  html += '</div>';
  
  container.innerHTML = html;
}

function switchTab(tabName) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  
  event.target.classList.add('active');
  document.getElementById(`tab-${tabName}`).classList.add('active');
}

async function handleNodeClick(event, nodeId) {
  const target = event.target;
  
  if (target.classList.contains('expand-btn') && !target.classList.contains('placeholder')) {
    if (expandedNodes.has(nodeId)) {
      expandedNodes.delete(nodeId);
    } else {
      expandedNodes.add(nodeId);
    }
    if (currentGraph) renderTree(currentGraph);
    return;
  }
  
  await selectNode(nodeId);
}

async function selectNode(nodeId) {
  selectedNodeId = nodeId;
  if (currentGraph) renderTree(currentGraph);
  
  const container = document.getElementById('detail-container');
  container.innerHTML = '<span class="loading">Loading...</span>';
  
  try {
    const details = await fetchNodeDetails(currentGraphId, nodeId);
    renderDetails(details);
  } catch (err) {
    container.innerHTML = `<span class="error">Error: ${escapeHtml(err.message)}</span>`;
  }
}

function renderDetails(details) {
  const container = document.getElementById('detail-container');
  
  let opClass = '';
  if (details.is_buffer) opClass = 'buffer';
  else if (details.is_const) opClass = 'const';
  
  let html = `
    <div class="detail-section">
      <h3>Basic Info</h3>
      <div class="detail-row">
        <span class="detail-label">Operator:</span>
        <span class="detail-value node-op ${opClass}">${escapeHtml(details.op)}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Data Type:</span>
        <span class="detail-value">${escapeHtml(details.dtype)}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Shape:</span>
        <span class="detail-value">${escapeHtml(formatShape(details.shape))}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Device:</span>
        <span class="detail-value">${escapeHtml(details.device || 'N/A')}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Argument:</span>
        <span class="detail-value">${escapeHtml(JSON.stringify(details.arg, null, 2))}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Node ID:</span>
        <span class="detail-value">${escapeHtml(details.id)}</span>
      </div>
    </div>
  `;
  
  if (details.inputs && details.inputs.length > 0) {
    html += `
      <div class="detail-section">
        <h3>Inputs (${details.inputs.length})</h3>
        <div class="io-list">
          ${details.inputs.map(input => `
            <div class="io-item" onclick="selectNode('${escapeHtml(input.id)}')">
              <div class="io-item-header">
                <span class="io-item-op">${escapeHtml(input.op)}</span>
                <span class="node-shape">${escapeHtml(formatShape(input.shape))}</span>
                <span class="node-dtype">${escapeHtml(input.dtype)}</span>
              </div>
              <div class="io-item-detail">ID: ${escapeHtml(input.id)}</div>
            </div>
          `).join('')}
        </div>
      </div>
    `;
  } else {
    html += `
      <div class="detail-section">
        <h3>Inputs</h3>
        <span class="empty-msg">No inputs</span>
      </div>
    `;
  }
  
  if (details.outputs && details.outputs.length > 0) {
    html += `
      <div class="detail-section">
        <h3>Outputs (${details.outputs.length})</h3>
        <div class="io-list">
          ${details.outputs.map(output => `
            <div class="io-item" onclick="selectNode('${escapeHtml(output.id)}')">
              <div class="io-item-header">
                <span class="io-item-op">${escapeHtml(output.op)}</span>
                <span class="node-shape">${escapeHtml(formatShape(output.shape))}</span>
                <span class="node-dtype">${escapeHtml(output.dtype)}</span>
              </div>
              <div class="io-item-detail">ID: ${escapeHtml(output.id)}</div>
            </div>
          `).join('')}
        </div>
      </div>
    `;
  } else {
    html += `
      <div class="detail-section">
        <h3>Outputs</h3>
        <span class="empty-msg">No outputs (leaf/sink node)</span>
      </div>
    `;
  }
  
  container.innerHTML = html;
}

async function loadGraph(graphId) {
  if (!graphId) return;
  
  currentGraphId = graphId;
  selectedNodeId = null;
  expandedNodes.clear();
  
  const treeContainer = document.getElementById('tree-container');
  const edgesContainer = document.getElementById('edges-container');
  const detailContainer = document.getElementById('detail-container');
  
  treeContainer.innerHTML = '<span class="loading">Loading...</span>';
  edgesContainer.innerHTML = '<span class="loading">Loading...</span>';
  detailContainer.innerHTML = '<span class="empty-msg">Click a node to see its details</span>';
  
  try {
    currentGraph = await fetchGraph(graphId);
    renderTree(currentGraph);
    renderEdges(currentGraph);
  } catch (err) {
    treeContainer.innerHTML = `<span class="error">Error: ${escapeHtml(err.message)}</span>`;
    edgesContainer.innerHTML = `<span class="error">Error: ${escapeHtml(err.message)}</span>`;
  }
}

async function init() {
  const select = document.getElementById('graph-select');
  
  try {
    const graphs = await fetchGraphs();
    
    if (graphs.length === 0) {
      select.innerHTML = '<option value="">No graphs available</option>';
      return;
    }
    
    let html = '';
    for (const g of graphs) {
      html += `<option value="${escapeHtml(g.id)}">${escapeHtml(g.id)} (${g.node_count} nodes)</option>`;
    }
    select.innerHTML = html;
    
    if (graphs.length > 0) {
      loadGraph(graphs[0].id);
    }
  } catch (err) {
    select.innerHTML = `<option value="">Error loading graphs</option>`;
    console.error(err);
  }
}

document.addEventListener('DOMContentLoaded', init);
</script>
</body>
</html>
"""
