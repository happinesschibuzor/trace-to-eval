
import pytest

from trace_to_eval.agent.tools import (
    calculate,
    execute_tool,
    search_knowledge_base,
)


def test_calculate_addition():
    result = calculate("add", 10, 5)

    assert result["result"] == 15


def test_calculate_subtraction():
    result = calculate("subtract", 10, 5)

    assert result["result"] == 5


def test_calculate_multiplication():
    result = calculate("multiply", 10, 5)

    assert result["result"] == 50


def test_calculate_division():
    result = calculate("divide", 10, 2)

    assert result["result"] == 5


def test_calculate_division_by_zero():
    with pytest.raises(ValueError, match="Division by zero"):
        calculate("divide", 10, 0)


def test_unsupported_operation():
    with pytest.raises(ValueError, match="Unsupported operation"):
        calculate("power", 2, 3)


def test_search_knowledge_base():
    result = search_knowledge_base("annual leave")

    assert result["found"] is True
    assert len(result["results"]) > 0


def test_search_knowledge_base_no_match():
    result = search_knowledge_base("unrelated topic")

    assert result["found"] is False


def test_search_empty_query():
    with pytest.raises(ValueError, match="cannot be empty"):
        search_knowledge_base("  ")


def test_execute_unknown_tool():
    with pytest.raises(ValueError, match="Unknown tool"):
        execute_tool("unknown_tool", {})
