
import operator
from typing import Any

OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}

KNOWLEDGE_BASE = {
    "leave_policy": (
        "Employees receive 20 working days of annual leave per year."
    ),
    "remote_work": (
        "Employees may work remotely up to 3 days per week "
        "with manager approval."
    ),
    "sick_leave": (
        "Employees must notify their manager when taking sick leave."
    ),
}


def calculate(
    operation: str,
    a: float,
    b: float,
) -> dict[str, Any]:
    if operation not in OPERATIONS:
        raise ValueError(f"Unsupported operation: {operation}")

    if operation == "divide" and b == 0:
        raise ValueError("Division by zero is not allowed.")

    result = OPERATIONS[operation](a, b)

    return {
        "operation": operation,
        "a": a,
        "b": b,
        "result": result,
    }


def search_knowledge_base(query: str) -> dict[str, Any]:
    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    query_lower = query.lower()

    matches = [
        {
            "document_id": document_id,
            "content": content,
        }
        for document_id, content in KNOWLEDGE_BASE.items()
        if any(
            word in document_id.lower() or word in content.lower()
            for word in query_lower.split()
        )
    ]

    return {
        "query": query,
        "results": matches,
        "found": bool(matches),
    }


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
) -> Any:
    if tool_name == "calculate":
        return calculate(**arguments)

    if tool_name == "search_knowledge_base":
        return search_knowledge_base(**arguments)

    raise ValueError(f"Unknown tool: {tool_name}")
