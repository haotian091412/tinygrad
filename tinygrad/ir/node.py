from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, Generic, Iterator, List, Optional, Set, Tuple, TypeVar, Union
from enum import Enum
import hashlib
import weakref

from tinygrad.ir.ops import IROp, GroupOp
from tinygrad.dtype import DType


T = TypeVar('T')


@dataclass(eq=False, slots=True, weakref_slot=True)
class IRNode:
    op: IROp
    dtype: DType
    src: Tuple[IRNode, ...] = field(default_factory=tuple)
    arg: Any = None
    tag: Any = None
    _node_id: int = field(init=False, default=0)

    _node_cache: ClassVar[Dict[Tuple, weakref.ReferenceType[IRNode]]] = {}
    _id_counter: ClassVar[int] = 0

    def __post_init__(self):
        self._node_id = IRNode._id_counter
        IRNode._id_counter += 1

    @classmethod
    def create(cls, op: IROp, dtype: DType, src: Tuple[IRNode, ...] = tuple(),
               arg: Any = None, tag: Any = None) -> IRNode:
        key = (op, dtype, src, arg, tag)
        if (wref := cls._node_cache.get(key)) is not None and (ret := wref()) is not None:
            return ret
        node = cls(op, dtype, src, arg, tag)
        cls._node_cache[key] = weakref.ref(node)
        return node

    def __hash__(self):
        return self._node_id

    def __eq__(self, other):
        return self is other

    @property
    def key(self) -> bytes:
        return hashlib.sha256(
            str((self.op, self.dtype, self.arg)).encode() +
            b"".join([s.key for s in self.src])
        ).digest()

    def replace(self, **kwargs) -> IRNode:
        new_op = kwargs.pop("op", self.op)
        new_dtype = kwargs.pop("dtype", self.dtype)
        new_src = kwargs.pop("src", self.src)
        new_arg = kwargs.pop("arg", self.arg)
        new_tag = kwargs.pop("tag", self.tag)
        assert len(kwargs) == 0, f"unused kwargs in replace {list(kwargs)}"
        if (self.op, self.dtype, self.src, self.arg, self.tag) == (new_op, new_dtype, new_src, new_arg, new_tag):
            return self
        return IRNode.create(new_op, new_dtype, new_src, new_arg, new_tag)

    def toposort(self, gate: Optional[Callable[[IRNode], bool]] = None,
                  enter_calls: bool = True) -> Dict[IRNode, None]:
        cache: Dict[IRNode, None] = {}
        stack: List[Tuple[IRNode, bool]] = [(self, False)]
        while stack:
            node, visited = stack.pop()
            if node in cache: continue
            if not visited:
                if gate is None or gate(node):
                    stack.append((node, True))
                    srcs_to_process = node.src
                    if not enter_calls and node.op in {IROp.CALL, IROp.FUNCTION}:
                        srcs_to_process = node.src[1:]
                    for s in reversed(srcs_to_process):
                        stack.append((s, False))
            else:
                cache[node] = None
        return cache

    def children(self) -> Dict[IRNode, List[IRNode]]:
        children_map: Dict[IRNode, List[IRNode]] = {}
        for node in self.toposort():
            for s in node.src:
                children_map.setdefault(s, []).append(node)
        return children_map

    def depth_first(self) -> Iterator[IRNode]:
        for node in self.toposort():
            yield node

    def __repr__(self):
        src_repr = ", ".join(repr(s) for s in self.src) if self.src else ""
        arg_repr = f", arg={self.arg}" if self.arg is not None else ""
        return f"IRNode({self.op}, {self.dtype}{', src=(' + src_repr + ')' if self.src else ''}{arg_repr})"


@dataclass
class IRGraph:
    nodes: List[IRNode] = field(default_factory=list)
    outputs: List[IRNode] = field(default_factory=list)
    inputs: List[IRNode] = field(default_factory=list)

    def add_node(self, node: IRNode) -> IRNode:
        if node not in self.nodes:
            self.nodes.append(node)
        return node

    def add_output(self, node: IRNode) -> IRNode:
        if node not in self.outputs:
            self.outputs.append(node)
        return self.add_node(node)

    def add_input(self, node: IRNode) -> IRNode:
        if node not in self.inputs:
            self.inputs.append(node)
        return self.add_node(node)

    def toposort(self) -> List[IRNode]:
        all_nodes: Dict[IRNode, None] = {}
        for output in self.outputs:
            all_nodes.update(output.toposort())
        return list(all_nodes.keys())

    def get_input_nodes(self) -> List[IRNode]:
        all_nodes = self.toposort()
        inputs = []
        for node in all_nodes:
            if node.op in {IROp.BUFFER, IROp.PARAM, IROp.CONST} and len(node.src) == 0:
                inputs.append(node)
            elif node.op in {IROp.DEFINE_VAR}:
                inputs.append(node)
        return inputs

    def get_const_nodes(self) -> List[IRNode]:
        return [n for n in self.toposort() if n.op in {IROp.CONST, IROp.VCONST}]

    def sink(self) -> IRNode:
        from tinygrad.dtype import dtypes
        return IRNode.create(IROp.SINK, dtype=dtypes.void, src=tuple(self.outputs))


def create_node(op: IROp, dtype: DType, src: Tuple[IRNode, ...] = tuple(),
                arg: Any = None, tag: Any = None) -> IRNode:
    return IRNode.create(op, dtype, src, arg, tag)


def toposort(node: IRNode) -> List[IRNode]:
    return list(node.toposort().keys())


def collect_dependencies(node: IRNode) -> Set[IRNode]:
    return set(node.toposort().keys())


def get_consumer_map(nodes: List[IRNode]) -> Dict[IRNode, Set[IRNode]]:
    consumers: Dict[IRNode, Set[IRNode]] = {}
    all_nodes: Dict[IRNode, None] = {}
    for node in nodes:
        all_nodes.update(node.toposort())

    for node in all_nodes:
        consumers.setdefault(node, set())
        for s in node.src:
            consumers.setdefault(s, set()).add(node)

    return consumers
