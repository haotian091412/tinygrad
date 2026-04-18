#!/usr/bin/env python3
import json
import os
import sys
import threading
import webbrowser
import socket
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse
from typing import Any, Sequence, Optional
from dataclasses import dataclass, field
from tinygrad.uop.ops import UOp, Ops, GroupOp
from tinygrad.dtype import dtypes
from tinygrad.helpers import printable, getenv, START_TIME
import time


@dataclass
class UOpNode:
    id: int
    op: str
    dtype: str
    arg: Any
    src_ids: list[int]
    is_base: bool
    is_view: bool
    group: str
    tag: str | None
    has_shape: bool
    shape: str | None
    depth: int = 0
    consumer_ids: list[int] = field(default_factory=list)


@dataclass
class UOpGraph:
    nodes: dict[int, UOpNode] = field(default_factory=dict)
    op_types: dict[str, int] = field(default_factory=dict)
    groups: dict[str, int] = field(default_factory=dict)
    max_depth: int = 0


def get_uop_group(op: Ops) -> str:
    if op in GroupOp.Movement:
        return "Movement"
    if op in GroupOp.ALU:
        return "ALU"
    if op in GroupOp.Defines:
        return "Defines"
    if op in GroupOp.Buffer:
        return "Buffer"
    if op in {Ops.LOAD, Ops.STORE, Ops.INDEX}:
        return "LoadStore"
    if op in {Ops.RANGE, Ops.END, Ops.BARRIER, Ops.IF, Ops.ENDIF}:
        return "ControlFlow"
    if op in {Ops.CONST, Ops.VCONST}:
        return "Constant"
    if op in {Ops.WMMA, Ops.SHAPED_WMMA, Ops.REDUCE, Ops.REDUCE_AXIS, Ops.ALLREDUCE}:
        return "Reduce"
    if op in {Ops.BUFFER, Ops.BUFFER_VIEW, Ops.BUFFERIZE, Ops.COPY, Ops.MSELECT, Ops.MSTACK}:
        return "BufferOps"
    if op in {Ops.PROGRAM, Ops.LINEAR, Ops.SOURCE, Ops.BINARY, Ops.CALL, Ops.FUNCTION, Ops.PARAM}:
        return "Program"
    if op in {Ops.SINK, Ops.AFTER, Ops.GROUP, Ops.BEAM}:
        return "Flow"
    if op in {Ops.CONTIGUOUS, Ops.CONTIGUOUS_BACKWARD, Ops.DETACH}:
        return "Special"
    if op in {Ops.UNIQUE, Ops.LUNIQUE, Ops.DEVICE}:
        return "Meta"
    return "Other"


def _serialize_arg(arg: Any) -> Any:
    if arg is None:
        return None
    if isinstance(arg, (int, float, str, bool)):
        return arg
    if isinstance(arg, (tuple, list)):
        return [_serialize_arg(x) for x in arg]
    if isinstance(arg, dict):
        return {str(k): _serialize_arg(v) for k, v in arg.items()}
    try:
        return printable(arg)
    except Exception:
        return str(arg)


def uop_to_graph(root_uop: UOp, include_meta: bool = False) -> UOpGraph:
    graph = UOpGraph()
    toposort = list(root_uop.toposort())

    for u in toposort:
        if not include_meta and u.op in {Ops.DEVICE, Ops.UNIQUE, Ops.LUNIQUE}:
            continue

        is_base = u is u.base
        is_view = u.op in GroupOp.Movement or u.op is Ops.MULTI

        shape_str = None
        has_shape = False
        try:
            if u._shape is not None:
                has_shape = True
                shape_str = str(u.shape)
        except Exception:
            pass

        node = UOpNode(
            id=id(u),
            op=str(u.op).split(".")[-1],
            dtype=str(u.dtype),
            arg=_serialize_arg(u.arg),
            src_ids=[id(s) for s in u.src if (include_meta or s.op not in {Ops.DEVICE, Ops.UNIQUE, Ops.LUNIQUE})],
            is_base=is_base,
            is_view=is_view,
            group=get_uop_group(u.op),
            tag=repr(u.tag) if u.tag is not None else None,
            has_shape=has_shape,
            shape=shape_str
        )
        graph.nodes[node.id] = node

        graph.op_types[node.op] = graph.op_types.get(node.op, 0) + 1
        graph.groups[node.group] = graph.groups.get(node.group, 0) + 1

    for node in graph.nodes.values():
        for src_id in node.src_ids:
            if src_id in graph.nodes:
                graph.nodes[src_id].consumer_ids.append(node.id)

    id_to_uop = {id(u): u for u in toposort}
    for uop_id in graph.nodes:
        uop = id_to_uop.get(uop_id)
        if uop is None:
            continue

        max_src_depth = -1
        for src in uop.src:
            src_id = id(src)
            if src_id in graph.nodes:
                max_src_depth = max(max_src_depth, graph.nodes[src_id].depth)

        graph.nodes[uop_id].depth = max_src_depth + 1
        graph.max_depth = max(graph.max_depth, graph.nodes[uop_id].depth)

    return graph


def graph_to_json(graph: UOpGraph) -> str:
    data = {
        "nodes": [
            {
                "id": node.id,
                "op": node.op,
                "dtype": node.dtype,
                "arg": node.arg,
                "src_ids": node.src_ids,
                "consumer_ids": node.consumer_ids,
                "is_base": node.is_base,
                "is_view": node.is_view,
                "group": node.group,
                "tag": node.tag,
                "has_shape": node.has_shape,
                "shape": node.shape,
                "depth": node.depth
            }
            for node in graph.nodes.values()
        ],
        "op_types": graph.op_types,
        "groups": graph.groups,
        "max_depth": graph.max_depth,
        "total_nodes": len(graph.nodes)
    }
    return json.dumps(data, indent=2)


def uops_to_json(uops: Sequence[UOp], include_meta: bool = False) -> str:
    all_nodes: dict[int, UOpNode] = {}
    op_types: dict[str, int] = {}
    groups: dict[str, int] = {}
    max_depth = 0

    for uop in uops:
        graph = uop_to_graph(uop, include_meta)
        for node_id, node in graph.nodes.items():
            if node_id not in all_nodes:
                all_nodes[node_id] = node
                op_types[node.op] = op_types.get(node.op, 0) + 1
                groups[node.group] = groups.get(node.group, 0) + 1
        max_depth = max(max_depth, graph.max_depth)

    for node in all_nodes.values():
        node.consumer_ids = [
            cid for cid in node.consumer_ids if cid in all_nodes
        ]

    data = {
        "nodes": [
            {
                "id": node.id,
                "op": node.op,
                "dtype": node.dtype,
                "arg": node.arg,
                "src_ids": node.src_ids,
                "consumer_ids": node.consumer_ids,
                "is_base": node.is_base,
                "is_view": node.is_view,
                "group": node.group,
                "tag": node.tag,
                "has_shape": node.has_shape,
                "shape": node.shape,
                "depth": node.depth
            }
            for node in all_nodes.values()
        ],
        "op_types": op_types,
        "groups": groups,
        "max_depth": max_depth,
        "total_nodes": len(all_nodes)
    }
    return json.dumps(data, indent=2)


_current_graph: Optional[str] = None


def set_graph_data(uop: UOp | Sequence[UOp]) -> None:
    global _current_graph
    if isinstance(uop, UOp):
        graph = uop_to_graph(uop)
        _current_graph = graph_to_json(graph)
    else:
        _current_graph = uops_to_json(uop)


def get_graph_data() -> Optional[str]:
    return _current_graph


HTML_PAGE = '''<!DOCTYPE html>
<html>
<head>
  <title>UOp Graph Viewer</title>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="icon" href="data:;base64,iVBORw0KGgo=">
  <style>
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }
    html, body {
      color: #e0e0e8;
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 13px;
      overflow: hidden;
      background-color: #0a0b10;
    }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #151720; }
    ::-webkit-scrollbar-thumb { background: #4a4b57; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #5a5b67; }

    .main-container {
      display: flex;
      flex-direction: column;
      width: 100%;
      height: 100%;
    }

    .header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 16px;
      background-color: #12131a;
      border-bottom: 1px solid #2a2b36;
      flex-shrink: 0;
    }
    .header h1 {
      font-size: 16px;
      font-weight: 600;
      color: #9fdde6;
    }
    .header-info {
      display: flex;
      gap: 16px;
      font-size: 12px;
      color: #888;
    }

    .content {
      display: flex;
      flex: 1;
      overflow: hidden;
    }

    .sidebar {
      width: 280px;
      background-color: #0f1018;
      border-right: 1px solid #2a2b36;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      flex-shrink: 0;
    }

    .filter-section {
      padding: 12px;
      border-bottom: 1px solid #2a2b36;
      overflow-y: auto;
      max-height: 40%;
    }
    .filter-section h3 {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: #666;
      margin-bottom: 10px;
    }
    .filter-group {
      margin-bottom: 12px;
    }
    .filter-label {
      display: flex;
      align-items: center;
      gap: 6px;
      padding: 4px 0;
      cursor: pointer;
      font-size: 12px;
    }
    .filter-label:hover {
      color: #fff;
    }
    .filter-label input {
      accent-color: #5cd68d;
    }
    .filter-count {
      margin-left: auto;
      color: #555;
      font-size: 11px;
    }

    .stats {
      padding: 12px;
      border-bottom: 1px solid #2a2b36;
      font-size: 12px;
      background-color: #0d0e14;
    }
    .stat-row {
      display: flex;
      justify-content: space-between;
      padding: 3px 0;
    }
    .stat-label {
      color: #666;
    }
    .stat-value {
      color: #9fdde6;
      font-weight: 500;
    }

    .node-list-container {
      flex: 1;
      overflow-y: auto;
    }
    .node-list-header {
      position: sticky;
      top: 0;
      padding: 8px 12px;
      background-color: #12131a;
      border-bottom: 1px solid #2a2b36;
      font-size: 11px;
      font-weight: 600;
      color: #666;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .node-item {
      padding: 8px 12px;
      border-bottom: 1px solid #1a1b24;
      cursor: pointer;
      display: flex;
      align-items: flex-start;
      gap: 8px;
    }
    .node-item:hover {
      background-color: #1a1b24;
    }
    .node-item.selected {
      background-color: #1e2030;
      border-left: 2px solid #5cd68d;
    }
    .node-badge {
      font-size: 9px;
      padding: 1px 4px;
      border-radius: 3px;
      font-weight: 600;
      flex-shrink: 0;
    }
    .badge-view { background-color: #4a3a5c; color: #e0c0ff; }
    .badge-base { background-color: #3a4a3c; color: #b0f0b8; }
    .badge-other { background-color: #2a2b36; color: #888; }

    .node-main {
      flex: 1;
      min-width: 0;
    }
    .node-op {
      font-weight: 600;
      font-size: 13px;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .node-op-name {
      color: #e0e0e8;
    }
    .node-group {
      font-size: 10px;
      color: #666;
      padding: 1px 4px;
      background-color: #1a1b24;
      border-radius: 2px;
    }
    .node-dtype {
      font-size: 11px;
      color: #9fdde6;
      margin-top: 2px;
    }
    .node-shape {
      font-size: 11px;
      color: #f0c674;
      margin-top: 2px;
    }
    .node-depth {
      font-size: 10px;
      color: #555;
      flex-shrink: 0;
    }

    .main-panel {
      flex: 1;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .panel-header {
      padding: 12px 16px;
      background-color: #12131a;
      border-bottom: 1px solid #2a2b36;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .panel-title {
      font-size: 14px;
      font-weight: 600;
      color: #9fdde6;
    }

    .detail-content {
      flex: 1;
      overflow-y: auto;
      padding: 16px;
    }

    .no-selection {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      height: 100%;
      color: #555;
    }
    .no-selection-icon {
      font-size: 48px;
      margin-bottom: 16px;
      opacity: 0.3;
    }

    .detail-section {
      margin-bottom: 20px;
    }
    .detail-section h3 {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: #666;
      margin-bottom: 10px;
      padding-bottom: 6px;
      border-bottom: 1px solid #2a2b36;
    }

    .detail-grid {
      display: grid;
      grid-template-columns: 120px 1fr;
      gap: 8px 4px;
    }
    .detail-label {
      color: #666;
      font-size: 12px;
    }
    .detail-value {
      font-size: 12px;
      font-family: "SF Mono", Monaco, monospace;
    }
    .detail-value code {
      background-color: #1a1b24;
      padding: 2px 6px;
      border-radius: 3px;
      color: #f0c674;
    }

    .connections {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }
    .connection-list {
      background-color: #0d0e14;
      border-radius: 4px;
      border: 1px solid #2a2b36;
      max-height: 300px;
      overflow-y: auto;
    }
    .connection-header {
      padding: 8px 12px;
      background-color: #12131a;
      border-bottom: 1px solid #2a2b36;
      font-size: 11px;
      font-weight: 600;
      color: #888;
      position: sticky;
      top: 0;
    }
    .connection-item {
      padding: 8px 12px;
      border-bottom: 1px solid #1a1b24;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .connection-item:hover {
      background-color: #1a1b24;
    }
    .connection-item:last-child {
      border-bottom: none;
    }
    .connection-op {
      font-weight: 600;
      font-size: 12px;
    }
    .connection-info {
      font-size: 10px;
      color: #666;
      margin-left: auto;
    }

    .arg-display {
      background-color: #0d0e14;
      border: 1px solid #2a2b36;
      border-radius: 4px;
      padding: 12px;
      font-family: "SF Mono", Monaco, monospace;
      font-size: 12px;
      white-space: pre-wrap;
      word-break: break-all;
      max-height: 200px;
      overflow-y: auto;
    }

    .empty-list {
      padding: 20px;
      text-align: center;
      color: #555;
      font-size: 12px;
    }

    .search-box {
      padding: 8px 12px;
      border-bottom: 1px solid #2a2b36;
    }
    .search-box input {
      width: 100%;
      padding: 6px 10px;
      background-color: #1a1b24;
      border: 1px solid #2a2b36;
      border-radius: 4px;
      color: #e0e0e8;
      font-size: 12px;
      outline: none;
    }
    .search-box input:focus {
      border-color: #5cd68d;
    }
    .search-box input::placeholder {
      color: #555;
    }

    .filter-actions {
      display: flex;
      gap: 8px;
      padding: 0 12px 12px;
      border-bottom: 1px solid #2a2b36;
    }
    .filter-btn {
      padding: 4px 10px;
      background-color: #1a1b24;
      border: 1px solid #2a2b36;
      border-radius: 3px;
      color: #888;
      font-size: 11px;
      cursor: pointer;
    }
    .filter-btn:hover {
      background-color: #2a2b36;
      color: #aaa;
    }

    .tag-badge {
      display: inline-block;
      padding: 1px 4px;
      border-radius: 3px;
      font-size: 10px;
      margin-right: 4px;
    }
    .tag-view { background-color: #4a2a4a; color: #e0a0e0; }
    .tag-base { background-color: #2a4a3a; color: #a0e0c0; }
  </style>
</head>
<body>
  <div class="main-container">
    <div class="header">
      <h1>UOp Graph Viewer</h1>
      <div class="header-info" id="headerInfo">
        <span>Loading...</span>
      </div>
    </div>

    <div class="content">
      <div class="sidebar">
        <div class="stats" id="statsPanel">
          <div class="stat-row">
            <span class="stat-label">Total Nodes</span>
            <span class="stat-value" id="totalNodes">-</span>
          </div>
          <div class="stat-row">
            <span class="stat-label">Displayed</span>
            <span class="stat-value" id="displayedNodes">-</span>
          </div>
          <div class="stat-row">
            <span class="stat-label">Max Depth</span>
            <span class="stat-value" id="maxDepth">-</span>
          </div>
          <div class="stat-row">
            <span class="stat-label">View Ops</span>
            <span class="stat-value" id="viewOps">-</span>
          </div>
        </div>

        <div class="search-box">
          <input type="text" id="searchInput" placeholder="Search by op name..." />
        </div>

        <div class="filter-actions">
          <button class="filter-btn" id="selectAllBtn">Select All</button>
          <button class="filter-btn" id="deselectAllBtn">Deselect All</button>
        </div>

        <div class="filter-section" id="typeFilters">
          <h3>Filter by Group</h3>
        </div>

        <div class="node-list-container">
          <div class="node-list-header">
            <span>Nodes</span>
            <span id="nodeCount">0</span>
          </div>
          <div id="nodeList"></div>
        </div>
      </div>

      <div class="main-panel">
        <div class="panel-header">
          <span class="panel-title" id="panelTitle">Node Details</span>
        </div>
        <div class="detail-content" id="detailContent">
          <div class="no-selection">
            <div class="no-selection-icon">📊</div>
            <p>Select a node to view details</p>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    let graphData = null;
    let selectedNodeId = null;
    let activeFilters = new Set();
    let searchQuery = '';

    const groupColors = {
      'ALU': '#ffffc0',
      'Movement': '#D8F9E4',
      'LoadStore': '#cef263',
      'Constant': '#e0e0e0',
      'BufferOps': '#B0BDFF',
      'Program': '#7DF4FF',
      'ControlFlow': '#c8a0e0',
      'Reduce': '#FF5B5B',
      'Defines': '#f2cb91',
      'Flow': '#8A7866',
      'Buffer': '#87CEEB',
      'Special': '#FFC14D',
      'Meta': '#666666',
      'Other': '#aaaaaa'
    };

    async function loadGraphData() {
      try {
        const response = await fetch('/api/graph');
        if (response.ok) {
          graphData = await response.json();
          initializeUI();
          return;
        }

        if (window.demoData) {
          graphData = window.demoData;
          initializeUI();
          return;
        }

        document.getElementById('headerInfo').innerHTML =
          '<span style="color: #f08080;">No data available. Use show_uop_graph() to display data.</span>';
      } catch (error) {
        console.error('Error loading graph data:', error);
        document.getElementById('headerInfo').innerHTML =
          '<span style="color: #f08080;">Error loading data</span>';
      }
    }

    function initializeUI() {
      if (!graphData) return;

      document.getElementById('totalNodes').textContent = graphData.total_nodes;
      document.getElementById('maxDepth').textContent = graphData.max_depth;
      document.getElementById('viewOps').textContent =
        graphData.nodes.filter(n => n.is_view).length;

      document.getElementById('headerInfo').innerHTML = `
        <span>Total: ${graphData.total_nodes} nodes</span>
        <span>Groups: ${Object.keys(graphData.groups).length}</span>
        <span>Op types: ${Object.keys(graphData.op_types).length}</span>
      `;

      buildTypeFilters();
      renderNodeList();
      setupEventListeners();
    }

    function buildTypeFilters() {
      const container = document.getElementById('typeFilters');
      container.innerHTML = '<h3>Filter by Group</h3>';

      const groups = Object.entries(graphData.groups)
        .sort((a, b) => b[1] - a[1]);

      const filterGroup = document.createElement('div');
      filterGroup.className = 'filter-group';

      groups.forEach(([group, count]) => {
        activeFilters.add(group);

        const label = document.createElement('label');
        label.className = 'filter-label';
        label.innerHTML = `
          <input type="checkbox" value="${group}" checked>
          <span style="color: ${groupColors[group] || '#aaa'};">${group}</span>
          <span class="filter-count">${count}</span>
        `;
        filterGroup.appendChild(label);
      });

      container.appendChild(filterGroup);
    }

    function getFilteredNodes() {
      if (!graphData) return [];

      return graphData.nodes.filter(node => {
        if (!activeFilters.has(node.group)) return false;

        if (searchQuery) {
          const query = searchQuery.toLowerCase();
          if (!node.op.toLowerCase().includes(query) &&
              !node.dtype.toLowerCase().includes(query) &&
              !node.group.toLowerCase().includes(query)) {
            return false;
          }
        }

        return true;
      });
    }

    function renderNodeList() {
      const container = document.getElementById('nodeList');
      const nodes = getFilteredNodes();

      nodes.sort((a, b) => {
        if (a.depth !== b.depth) return a.depth - b.depth;
        return a.op.localeCompare(b.op);
      });

      document.getElementById('displayedNodes').textContent = nodes.length;
      document.getElementById('nodeCount').textContent = nodes.length;

      if (nodes.length === 0) {
        container.innerHTML = '<div class="empty-list">No nodes match the filters</div>';
        return;
      }

      container.innerHTML = nodes.map(node => {
        const badgeClass = node.is_view ? 'badge-view' : (node.is_base ? 'badge-base' : 'badge-other');
        const badgeText = node.is_view ? 'VIEW' : (node.is_base ? 'BASE' : '');
        const selectedClass = selectedNodeId === node.id ? 'selected' : '';

        return `
          <div class="node-item ${selectedClass}" data-id="${node.id}">
            ${badgeText ? `<span class="node-badge ${badgeClass}">${badgeText}</span>` : ''}
            <div class="node-main">
              <div class="node-op">
                <span class="node-op-name" style="color: ${groupColors[node.group] || '#aaa'};">${node.op}</span>
                <span class="node-group">${node.group}</span>
              </div>
              ${node.dtype !== 'void' ? `<div class="node-dtype">${node.dtype}</div>` : ''}
              ${node.has_shape ? `<div class="node-shape">${node.shape}</div>` : ''}
            </div>
            <span class="node-depth">d${node.depth}</span>
          </div>
        `;
      }).join('');

      container.querySelectorAll('.node-item').forEach(item => {
        item.addEventListener('click', () => {
          const nodeId = parseInt(item.dataset.id);
          selectNode(nodeId);
        });
      });
    }

    function selectNode(nodeId) {
      selectedNodeId = nodeId;

      document.querySelectorAll('.node-item').forEach(item => {
        item.classList.toggle('selected', parseInt(item.dataset.id) === nodeId);
      });

      renderNodeDetail(nodeId);
    }

    function renderNodeDetail(nodeId) {
      const node = graphData.nodes.find(n => n.id === nodeId);
      if (!node) return;

      const container = document.getElementById('detailContent');
      document.getElementById('panelTitle').textContent = `${node.op} (${node.group})`;

      const srcNodes = node.src_ids.map(id => graphData.nodes.find(n => n.id === id)).filter(Boolean);
      const consumerNodes = node.consumer_ids.map(id => graphData.nodes.find(n => n.id === id)).filter(Boolean);

      const argStr = node.arg !== null ? JSON.stringify(node.arg, null, 2) : '(null)';

      container.innerHTML = `
        <div class="detail-section">
          <h3>Basic Info</h3>
          <div class="detail-grid">
            <div class="detail-label">Operation</div>
            <div class="detail-value"><code>${node.op}</code></div>

            <div class="detail-label">Group</div>
            <div class="detail-value" style="color: ${groupColors[node.group] || '#aaa'};">${node.group}</div>

            <div class="detail-label">Data Type</div>
            <div class="detail-value"><code>${node.dtype}</code></div>

            <div class="detail-label">Depth</div>
            <div class="detail-value">${node.depth}</div>

            <div class="detail-label">Is Base</div>
            <div class="detail-value">
              <span class="tag-badge ${node.is_base ? 'tag-base' : ''}">${node.is_base ? 'Yes' : 'No'}</span>
            </div>

            <div class="detail-label">Is View</div>
            <div class="detail-value">
              <span class="tag-badge ${node.is_view ? 'tag-view' : ''}">${node.is_view ? 'Yes (Movement op)' : 'No'}</span>
            </div>

            ${node.has_shape ? `
            <div class="detail-label">Shape</div>
            <div class="detail-value"><code>${node.shape}</code></div>
            ` : ''}

            ${node.tag !== null ? `
            <div class="detail-label">Tag</div>
            <div class="detail-value"><code>${node.tag}</code></div>
            ` : ''}
          </div>
        </div>

        <div class="detail-section">
          <h3>Argument</h3>
          <div class="arg-display">${escapeHtml(argStr)}</div>
        </div>

        <div class="detail-section">
          <h3>Dependencies</h3>
          <div class="connections">
            <div>
              <div class="connection-list">
                <div class="connection-header">Sources (${srcNodes.length})</div>
                ${srcNodes.length === 0 ?
                  '<div class="empty-list">No source nodes</div>' :
                  srcNodes.map((n, idx) => `
                  <div class="connection-item" data-id="${n.id}">
                    <span class="node-badge ${n.is_view ? 'badge-view' : (n.is_base ? 'badge-base' : 'badge-other')}" style="font-size: 8px;">
                      ${n.is_view ? 'V' : (n.is_base ? 'B' : '')}
                    </span>
                    <span class="connection-op" style="color: ${groupColors[n.group] || '#aaa'};">${n.op}</span>
                    <span class="connection-info">[${idx}] d${n.depth}</span>
                  </div>
                `).join('')}
              </div>
            </div>
            <div>
              <div class="connection-list">
                <div class="connection-header">Consumers (${consumerNodes.length})</div>
                ${consumerNodes.length === 0 ?
                  '<div class="empty-list">No consumer nodes</div>' :
                  consumerNodes.map((n, idx) => `
                  <div class="connection-item" data-id="${n.id}">
                    <span class="node-badge ${n.is_view ? 'badge-view' : (n.is_base ? 'badge-base' : 'badge-other')}" style="font-size: 8px;">
                      ${n.is_view ? 'V' : (n.is_base ? 'B' : '')}
                    </span>
                    <span class="connection-op" style="color: ${groupColors[n.group] || '#aaa'};">${n.op}</span>
                    <span class="connection-info">[${idx}] d${n.depth}</span>
                  </div>
                `).join('')}
              </div>
            </div>
          </div>
        </div>
      `;

      container.querySelectorAll('.connection-item').forEach(item => {
        item.addEventListener('click', () => {
          const id = parseInt(item.dataset.id);
          selectNode(id);

          const nodeEl = document.querySelector(`.node-item[data-id="${id}"]`);
          if (nodeEl) {
            nodeEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
          }
        });
      });
    }

    function escapeHtml(text) {
      const div = document.createElement('div');
      div.textContent = text;
      return div.innerHTML;
    }

    function setupEventListeners() {
      document.getElementById('searchInput').addEventListener('input', (e) => {
        searchQuery = e.target.value;
        renderNodeList();
      });

      document.getElementById('typeFilters').addEventListener('change', (e) => {
        if (e.target.type === 'checkbox') {
          const group = e.target.value;
          if (e.target.checked) {
            activeFilters.add(group);
          } else {
            activeFilters.delete(group);
          }
          renderNodeList();
        }
      });

      document.getElementById('selectAllBtn').addEventListener('click', () => {
        document.querySelectorAll('#typeFilters input[type="checkbox"]').forEach(cb => {
          cb.checked = true;
          activeFilters.add(cb.value);
        });
        renderNodeList();
      });

      document.getElementById('deselectAllBtn').addEventListener('click', () => {
        document.querySelectorAll('#typeFilters input[type="checkbox"]').forEach(cb => {
          cb.checked = false;
        });
        activeFilters.clear();
        renderNodeList();
      });
    }

    loadGraphData();
  </script>
</body>
</html>
'''


class UOpGraphHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        global _current_graph
        ret, status_code, content_type = b"", 200, "text/html"
        url = urlparse(self.path)

        if url.path == "/" or url.path == "":
            ret = HTML_PAGE.encode("utf-8")
        elif url.path == "/api/graph":
            if _current_graph is not None:
                ret, content_type = _current_graph.encode("utf-8"), "application/json"
            else:
                status_code = 404
                ret = json.dumps({"error": "No graph data available"}).encode("utf-8")
        else:
            status_code = 404

        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(ret)))
        self.end_headers()
        self.wfile.write(ret)


_server_instance: Optional[HTTPServer] = None
_server_thread: Optional[threading.Thread] = None
_port: int = 8765


def _find_available_port(start_port: int) -> int:
    port = start_port
    while port < start_port + 100:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return port
        except OSError:
            port += 1
    return port


def start_server(port: Optional[int] = None, open_browser: bool = True) -> tuple[str, int]:
    global _server_instance, _server_thread, _port

    if _server_instance is not None:
        if port is not None and port != _port:
            stop_server()
        else:
            host = f"http://127.0.0.1:{_port}"
            if open_browser:
                webbrowser.open(host)
            return host, _port

    if port is None:
        port = _find_available_port(_port)
    _port = port

    _server_instance = HTTPServer(("127.0.0.1", port), UOpGraphHandler)

    def run_server():
        print(f"*** UOp Graph Viewer started at http://127.0.0.1:{port} at {time.perf_counter()-START_TIME:.2f} s")
        _server_instance.serve_forever()

    _server_thread = threading.Thread(target=run_server, daemon=True)
    _server_thread.start()

    host = f"http://127.0.0.1:{port}"
    if open_browser:
        webbrowser.open(host)

    return host, port


def stop_server():
    global _server_instance, _server_thread
    if _server_instance is not None:
        _server_instance.shutdown()
        _server_instance = None
    if _server_thread is not None:
        _server_thread.join(timeout=2.0)
        _server_thread = None


def show_uop_graph(uop: UOp | Sequence[UOp], port: Optional[int] = None, open_browser: bool = True) -> str:
    set_graph_data(uop)
    host, _ = start_server(port=port, open_browser=open_browser)
    return host
