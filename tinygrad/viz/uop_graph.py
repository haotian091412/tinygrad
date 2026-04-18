from __future__ import annotations
import json
import sys
import os
from typing import Any, TypedDict, Sequence, cast
from dataclasses import dataclass, field
from tinygrad.uop.ops import UOp, Ops, GroupOp
from tinygrad.dtype import DType, dtypes
from tinygrad.helpers import printable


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

    _calculate_depths(graph, toposort)

    return graph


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


def _calculate_depths(graph: UOpGraph, toposort: list[UOp]):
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


def print_uop_summary(uop: UOp):
    graph = uop_to_graph(uop)
    print(f"Total nodes: {len(graph.nodes)}")
    print(f"Max depth: {graph.max_depth}")
    print("\nGroups:")
    for group, count in sorted(graph.groups.items(), key=lambda x: -x[1]):
        print(f"  {group}: {count}")
    print("\nOp types:")
    for op, count in sorted(graph.op_types.items(), key=lambda x: -x[1]):
        print(f"  {op}: {count}")
    print("\nView ops (movement):")
    view_nodes = [n for n in graph.nodes.values() if n.is_view]
    print(f"  Total: {len(view_nodes)}")
