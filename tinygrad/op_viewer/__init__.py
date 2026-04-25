from typing import Optional
from pydantic import BaseModel
from enum import Enum
from tinygrad.uop import Ops, GroupOp


class OpType(str, Enum):
    UNARY = "Unary"
    BINARY = "Binary"
    TERNARY = "Ternary"
    MOVEMENT = "Movement"
    REDUCTION = "Reduction"
    COMPARISON = "Comparison"
    DEFINES = "Defines"
    LOAD_STORE = "LoadStore"
    CONTROL_FLOW = "ControlFlow"
    BUFFER = "Buffer"
    OTHER = "Other"


class OperatorInfo(BaseModel):
    id: int
    name: str
    op_type: OpType
    description: str
    is_differentiable: bool
    params_count: int = 0
    has_gradient_rule: bool = False
    gradient_rule: Optional[str] = None
    example_usage: Optional[str] = None
    category: str
    
    class Config:
        from_attributes = True


class OperatorDetail(OperatorInfo):
    input_shapes: list[str] = []
    output_shapes: list[str] = []
    dependencies: list[int] = []
    dependents: list[int] = []
    full_description: str
    code_example: Optional[str] = None


class PaginatedResponse(BaseModel):
    items: list[OperatorInfo]
    total: int
    page: int
    per_page: int
    total_pages: int
