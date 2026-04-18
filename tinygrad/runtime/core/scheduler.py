from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, Iterator, List, Optional, Set, Tuple, TypeVar, Union
from collections import deque

from tinygrad.ir.node import IRNode, IRGraph, get_consumer_map
from tinygrad.ir.ops import IROp, GroupOp
from tinygrad.dtype import DType


T = TypeVar('T')


@dataclass
class ScheduleItem:
    node: IRNode
    inputs: List[IRNode] = field(default_factory=list)
    outputs: List[IRNode] = field(default_factory=list)
    dependencies: List[ScheduleItem] = field(default_factory=list)
    dependents: List[ScheduleItem] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    index: int = -1

    def __hash__(self):
        return id(self.node)

    def __eq__(self, other):
        if not isinstance(other, ScheduleItem):
            return False
        return self.node is other.node


@dataclass
class Schedule:
    items: List[ScheduleItem] = field(default_factory=list)
    input_nodes: List[IRNode] = field(default_factory=list)
    output_nodes: List[IRNode] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[ScheduleItem]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> ScheduleItem:
        return self.items[idx]

    def reverse(self) -> List[ScheduleItem]:
        return list(reversed(self.items))

    def ready_items(self) -> List[ScheduleItem]:
        return [item for item in self.items if all(dep in item.dependencies for dep in item.dependencies)]


class Scheduler:
    def __init__(self):
        self._node_to_item: Dict[IRNode, ScheduleItem] = {}
        self._schedule: Optional[Schedule] = None

    def schedule(self, graph_or_nodes: Union[IRGraph, List[IRNode], IRNode]) -> Schedule:
        if isinstance(graph_or_nodes, IRGraph):
            return self._schedule_graph(graph_or_nodes)
        elif isinstance(graph_or_nodes, list):
            return self._schedule_nodes(graph_or_nodes)
        else:
            return self._schedule_nodes([graph_or_nodes])

    def _schedule_graph(self, graph: IRGraph) -> Schedule:
        all_nodes = graph.toposort()
        schedule = self._schedule_from_nodes(all_nodes)
        schedule.input_nodes = graph.inputs
        schedule.output_nodes = graph.outputs
        return schedule

    def _schedule_nodes(self, nodes: List[IRNode]) -> Schedule:
        all_nodes: Set[IRNode] = set()
        for node in nodes:
            all_nodes.update(node.toposort().keys())
        return self._schedule_from_nodes(list(all_nodes))

    def _schedule_from_nodes(self, nodes: List[IRNode]) -> Schedule:
        self._node_to_item.clear()

        for node in nodes:
            self._node_to_item[node] = ScheduleItem(node=node)

        consumer_map = get_consumer_map(nodes)

        for node in nodes:
            item = self._node_to_item[node]

            for src in node.src:
                if src in self._node_to_item:
                    src_item = self._node_to_item[src]
                    item.dependencies.append(src_item)
                    src_item.dependents.append(item)

            if node.op in {IROp.LOAD, IROp.CONST, IROp.VCONST, IROp.BUFFER, IROp.PARAM, IROp.DEFINE_VAR}:
                item.inputs.append(node)
            elif node.op in {IROp.STORE}:
                item.outputs.append(node)
            elif node.op in GroupOp.ALU:
                item.inputs = [s for s in node.src if s in self._node_to_item]
                item.outputs = [node]

        ordered_items = self._topological_sort()

        for idx, item in enumerate(ordered_items):
            item.index = idx

        schedule = Schedule(items=ordered_items)
        self._schedule = schedule
        return schedule

    def _topological_sort(self) -> List[ScheduleItem]:
        in_degree: Dict[ScheduleItem, int] = {}
        for item in self._node_to_item.values():
            in_degree[item] = len(item.dependencies)

        queue: deque[ScheduleItem] = deque()
        for item, degree in in_degree.items():
            if degree == 0:
                queue.append(item)

        result: List[ScheduleItem] = []
        while queue:
            item = queue.popleft()
            result.append(item)

            for dependent in item.dependents:
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    queue.append(dependent)

        if len(result) != len(self._node_to_item):
            raise RuntimeError("Graph contains a cycle")

        return result

    def get_item(self, node: IRNode) -> Optional[ScheduleItem]:
        return self._node_to_item.get(node)

    def last_schedule(self) -> Optional[Schedule]:
        return self._schedule


def schedule_graph(graph: IRGraph) -> Schedule:
    scheduler = Scheduler()
    return scheduler.schedule(graph)


def schedule_nodes(nodes: List[IRNode]) -> Schedule:
    scheduler = Scheduler()
    return scheduler.schedule(nodes)


def create_linear_schedule(schedule: Schedule) -> Schedule:
    return schedule


def optimize_schedule(schedule: Schedule) -> Schedule:
    return schedule
