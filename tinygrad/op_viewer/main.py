import math
from typing import Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Query, APIRouter
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path

from tinygrad.uop import Ops, GroupOp
from tinygrad.op_viewer import OpType, OperatorInfo, OperatorDetail, PaginatedResponse
from tinygrad.op_viewer.analyzer import (
    build_operator_database,
    get_operator_detail,
    get_op_type,
    get_op_category,
)


operators_db: dict[int, OperatorInfo] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global operators_db
    operators_db = build_operator_database()
    yield


app = FastAPI(
    title="tinygrad Operator Viewer",
    description="A web interface for exploring tinygrad operators",
    version="1.0.0",
    lifespan=lifespan,
)

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=BASE_DIR / "templates")

router = APIRouter(prefix="/api")


def filter_operators(
    search: Optional[str] = None,
    op_type: Optional[str] = None,
    is_differentiable: Optional[bool] = None,
    has_gradient_rule: Optional[bool] = None,
    category: Optional[str] = None,
):
    filtered = list(operators_db.values())
    
    if search:
        search_lower = search.lower()
        filtered = [
            op for op in filtered
            if search_lower in op.name.lower()
            or search_lower in op.description.lower()
            or search_lower in op.category.lower()
        ]
    
    if op_type:
        try:
            target_type = OpType(op_type)
            filtered = [op for op in filtered if op.op_type == target_type]
        except ValueError:
            pass
    
    if is_differentiable is not None:
        filtered = [op for op in filtered if op.is_differentiable == is_differentiable]
    
    if has_gradient_rule is not None:
        filtered = [op for op in filtered if op.has_gradient_rule == has_gradient_rule]
    
    if category:
        filtered = [op for op in filtered if op.category == category]
    
    return filtered


def sort_operators(operators: list[OperatorInfo], sort_by: str = "name", sort_order: str = "asc"):
    reverse = sort_order == "desc"
    
    if sort_by == "name":
        return sorted(operators, key=lambda x: x.name, reverse=reverse)
    elif sort_by == "type":
        return sorted(operators, key=lambda x: x.op_type.value, reverse=reverse)
    elif sort_by == "id":
        return sorted(operators, key=lambda x: x.id, reverse=reverse)
    elif sort_by == "category":
        return sorted(operators, key=lambda x: x.category, reverse=reverse)
    else:
        return sorted(operators, key=lambda x: x.id, reverse=reverse)


def paginate(operators: list[OperatorInfo], page: int = 1, per_page: int = 20):
    total = len(operators)
    total_pages = math.ceil(total / per_page)
    
    start = (page - 1) * per_page
    end = start + per_page
    
    items = operators[start:end]
    
    return PaginatedResponse(
        items=items,
        total=total,
        page=page,
        per_page=per_page,
        total_pages=total_pages,
    )


@router.get("/operators", response_model=PaginatedResponse)
async def get_operators(
    search: Optional[str] = Query(None, description="Search term for operator name or description"),
    op_type: Optional[str] = Query(None, description="Filter by operator type"),
    is_differentiable: Optional[bool] = Query(None, description="Filter by differentiability"),
    has_gradient_rule: Optional[bool] = Query(None, description="Filter by gradient rule existence"),
    category: Optional[str] = Query(None, description="Filter by category"),
    sort_by: str = Query("name", description="Sort field: name, type, id, category"),
    sort_order: str = Query("asc", description="Sort order: asc, desc"),
    page: int = Query(1, ge=1, description="Page number"),
    per_page: int = Query(20, ge=1, le=100, description="Items per page"),
):
    filtered = filter_operators(
        search=search,
        op_type=op_type,
        is_differentiable=is_differentiable,
        has_gradient_rule=has_gradient_rule,
        category=category,
    )
    
    sorted_ops = sort_operators(filtered, sort_by, sort_order)
    paginated = paginate(sorted_ops, page, per_page)
    
    return paginated


@router.get("/operators/{op_id}", response_model=Optional[OperatorDetail])
async def get_operator(op_id: int):
    detail = get_operator_detail(op_id, operators_db)
    if detail is None:
        return JSONResponse(status_code=404, content={"error": "Operator not found"})
    return detail


@router.get("/operators/{op_id}/dependencies")
async def get_operator_dependencies(op_id: int):
    if op_id not in operators_db:
        return JSONResponse(status_code=404, content={"error": "Operator not found"})
    
    detail = get_operator_detail(op_id, operators_db)
    
    return {
        "operator_id": op_id,
        "operator_name": operators_db[op_id].name,
        "dependencies": [
            {"id": dep_id, "name": operators_db[dep_id].name}
            for dep_id in detail.dependencies
            if dep_id in operators_db
        ],
        "dependents": [
            {"id": dep_id, "name": operators_db[dep_id].name}
            for dep_id in detail.dependents
            if dep_id in operators_db
        ],
    }


@router.get("/types")
async def get_op_types():
    return {
        "types": [t.value for t in OpType],
    }


@router.get("/categories")
async def get_categories():
    categories = set(op.category for op in operators_db.values())
    return {
        "categories": sorted(list(categories)),
    }


@router.get("/dag")
async def get_dag_data(
    op_type: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
):
    filtered = filter_operators(op_type=op_type, category=category)
    
    nodes = []
    edges = []
    
    for op in filtered:
        nodes.append({
            "id": op.id,
            "name": op.name,
            "type": op.op_type.value,
            "category": op.category,
            "is_differentiable": op.is_differentiable,
            "has_gradient_rule": op.has_gradient_rule,
        })
        
        detail = get_operator_detail(op.id, operators_db)
        for dep_id in detail.dependencies:
            if dep_id in operators_db:
                edges.append({
                    "source": dep_id,
                    "target": op.id,
                })
    
    return {
        "nodes": nodes,
        "edges": edges,
    }


@router.get("/stats")
async def get_stats():
    total_ops = len(operators_db)
    differentiable = sum(1 for op in operators_db.values() if op.is_differentiable)
    has_grad_rule = sum(1 for op in operators_db.values() if op.has_gradient_rule)
    
    type_counts = {}
    for op in operators_db.values():
        t = op.op_type.value
        type_counts[t] = type_counts.get(t, 0) + 1
    
    category_counts = {}
    for op in operators_db.values():
        c = op.category
        category_counts[c] = category_counts.get(c, 0) + 1
    
    return {
        "total": total_ops,
        "differentiable": differentiable,
        "has_gradient_rule": has_grad_rule,
        "by_type": type_counts,
        "by_category": category_counts,
    }


app.include_router(router)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "op_types": [t.value for t in OpType],
        },
    )


@app.get("/partials/operator-table", response_class=HTMLResponse)
async def partial_operator_table(
    request: Request,
    search: Optional[str] = Query(None),
    op_type: Optional[str] = Query(None),
    is_differentiable: Optional[bool] = Query(None),
    has_gradient_rule: Optional[bool] = Query(None),
    category: Optional[str] = Query(None),
    sort_by: str = Query("name"),
    sort_order: str = Query("asc"),
    page: int = Query(1),
    per_page: int = Query(20),
):
    result = await get_operators(
        search=search,
        op_type=op_type,
        is_differentiable=is_differentiable,
        has_gradient_rule=has_gradient_rule,
        category=category,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        per_page=per_page,
    )
    
    start_page = max(1, result.page - 2)
    end_page = min(result.total_pages, result.page + 2)
    page_range = list(range(start_page, end_page + 1))
    
    return templates.TemplateResponse(
        request=request,
        name="partials/operator_table.html",
        context={
            "operators": result.items,
            "total": result.total,
            "page": result.page,
            "per_page": result.per_page,
            "total_pages": result.total_pages,
            "start_page": start_page,
            "end_page": end_page,
            "page_range": page_range,
            "search": search,
            "op_type": op_type,
            "is_differentiable": is_differentiable,
            "has_gradient_rule": has_gradient_rule,
            "category": category,
            "sort_by": sort_by,
            "sort_order": sort_order,
        },
    )


@app.get("/partials/operator-detail/{op_id}", response_class=HTMLResponse)
async def partial_operator_detail(request: Request, op_id: int):
    detail = get_operator_detail(op_id, operators_db)
    if detail is None:
        return HTMLResponse(content="<div class='error'>Operator not found</div>", status_code=404)
    
    dependencies = [
        {"id": dep_id, "name": operators_db[dep_id].name}
        for dep_id in detail.dependencies
        if dep_id in operators_db
    ]
    
    dependents = [
        {"id": dep_id, "name": operators_db[dep_id].name}
        for dep_id in detail.dependents
        if dep_id in operators_db
    ]
    
    return templates.TemplateResponse(
        request=request,
        name="partials/operator_detail.html",
        context={
            "operator": detail,
            "dependencies": dependencies,
            "dependents": dependents,
        },
    )


@app.get("/partials/dag", response_class=HTMLResponse)
async def partial_dag(
    request: Request,
    op_type: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
):
    dag_data = await get_dag_data(op_type=op_type, category=category)
    
    return templates.TemplateResponse(
        request=request,
        name="partials/dag.html",
        context={
            "nodes": dag_data["nodes"],
            "edges": dag_data["edges"],
            "op_type": op_type,
            "category": category,
        },
    )


@app.get("/partials/stats", response_class=HTMLResponse)
async def partial_stats(request: Request):
    stats = await get_stats()
    
    return templates.TemplateResponse(
        request=request,
        name="partials/stats.html",
        context={
            "stats": stats,
        },
    )
