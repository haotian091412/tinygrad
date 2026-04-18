from enum import auto, IntEnum, Enum
from typing import Set


class OpType(IntEnum):
    def __str__(self): return Enum.__str__(self)
    def __repr__(x): return str(x)

    @staticmethod
    def _generate_next_value_(_, __, ___, last_values):
        return 1 + max([0, *last_values, *[max(c) for c in OpType.__subclasses__()]])


class IROp(OpType):
    DEFINE_VAR = auto()
    BIND = auto()
    SPECIAL = auto()
    DEFINE_LOCAL = auto()
    DEFINE_REG = auto()

    NOOP = auto()
    REWRITE_ERROR = auto()
    PARAM = auto()
    FUNCTION = auto()
    CALL = auto()

    PROGRAM = auto()
    LINEAR = auto()
    SOURCE = auto()
    BINARY = auto()
    SINK = auto()
    AFTER = auto()
    GROUP = auto()
    BEAM = auto()

    GEP = auto()
    VECTORIZE = auto()

    TUPLE = auto()
    GETTUPLE = auto()

    INDEX = auto()
    LOAD = auto()
    STORE = auto()

    WMMA = auto()
    SHAPED_WMMA = auto()

    CAST = auto()
    BITCAST = auto()
    EXP2 = auto()
    LOG2 = auto()
    SIN = auto()
    SQRT = auto()
    RECIPROCAL = auto()
    NEG = auto()
    TRUNC = auto()

    ADD = auto()
    MUL = auto()
    SHL = auto()
    SHR = auto()
    IDIV = auto()
    MAX = auto()
    MOD = auto()
    CMPLT = auto()
    CMPNE = auto()
    CMPEQ = auto()
    XOR = auto()
    OR = auto()
    AND = auto()
    THREEFRY = auto()
    SUB = auto()
    FDIV = auto()
    POW = auto()

    WHERE = auto()
    MULACC = auto()

    BARRIER = auto()
    RANGE = auto()
    IF = auto()
    END = auto()
    ENDIF = auto()

    VCONST = auto()
    CONST = auto()

    CUSTOM = auto()
    CUSTOMI = auto()

    INS = auto()

    UNIQUE = auto()
    DEVICE = auto()
    LUNIQUE = auto()

    CONTIGUOUS = auto()
    CONTIGUOUS_BACKWARD = auto()
    DETACH = auto()

    BUFFERIZE = auto()
    COPY = auto()
    BUFFER = auto()
    BUFFER_VIEW = auto()
    MSELECT = auto()
    MSTACK = auto()
    CUSTOM_FUNCTION = auto()

    RESHAPE = auto()
    PERMUTE = auto()
    EXPAND = auto()
    PAD = auto()
    SHRINK = auto()
    FLIP = auto()
    MULTI = auto()

    REDUCE_AXIS = auto()
    REDUCE = auto()
    ALLREDUCE = auto()

    UNROLL = auto()
    CONTRACT = auto()
    VCAT = auto()
    PTRCAT = auto()


class GroupOp:
    Unary: Set[IROp] = {IROp.EXP2, IROp.LOG2, IROp.SIN, IROp.SQRT, IROp.RECIPROCAL, IROp.NEG, IROp.TRUNC}
    Binary: Set[IROp] = {
        IROp.ADD, IROp.MUL, IROp.IDIV, IROp.MAX, IROp.MOD,
        IROp.CMPLT, IROp.CMPNE, IROp.CMPEQ,
        IROp.XOR, IROp.SHL, IROp.SHR, IROp.OR, IROp.AND,
        IROp.THREEFRY, IROp.SUB, IROp.FDIV, IROp.POW
    }
    Ternary: Set[IROp] = {IROp.WHERE, IROp.MULACC}
    ALU: Set[IROp] = set.union(Unary, Binary, Ternary)

    Elementwise: Set[IROp] = set.union(ALU, {IROp.CAST, IROp.BITCAST})
    Defines: Set[IROp] = {IROp.PARAM, IROp.DEFINE_LOCAL, IROp.DEFINE_REG}
    Irreducible: Set[IROp] = {IROp.CONST, IROp.DEFINE_VAR, IROp.SPECIAL, IROp.RANGE}

    Movement: Set[IROp] = {
        IROp.RESHAPE, IROp.EXPAND, IROp.PERMUTE,
        IROp.PAD, IROp.SHRINK, IROp.FLIP
    }
    Buffer: Set[IROp] = {IROp.LOAD, IROp.STORE, IROp.CONST, IROp.DEFINE_VAR}

    Commutative: Set[IROp] = {
        IROp.ADD, IROp.MUL, IROp.MAX,
        IROp.CMPNE, IROp.CMPEQ, IROp.XOR, IROp.AND, IROp.OR
    }
    Associative: Set[IROp] = {IROp.ADD, IROp.MUL, IROp.AND, IROp.OR, IROp.MAX}
    Idempotent: Set[IROp] = {IROp.OR, IROp.AND, IROp.MAX}

    Comparison: Set[IROp] = {IROp.CMPLT, IROp.CMPNE, IROp.CMPEQ}

    UnsafePad: Set[IROp] = {
        IROp.RECIPROCAL, IROp.LOG2, IROp.EXP2, IROp.IDIV, IROp.POW
    }

    All: Set[IROp] = set(IROp)
