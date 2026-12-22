
import re

from trace_to_eval.schemas.agent import AgentResponse
from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    EvaluationResult,
)


def normalize_output(value: str) -> str:
    """Normalize text before comparing agent outputs."""
    return " ".join(value.casefold().split())


def phrase_is_present(phrase: str, output: str) -> bool:
    """Check for a phrase without matching inside another word or number."""
    escaped_phrase = re.escape(phrase)
    pattern = rf"(?<!\w){escaped_phrase}(?!\w)"
    return re.search(pattern, output) is not None


def evaluate_agent_response(
    case: EvaluationCase,
    response: AgentResponse,
    model: str | None = None,
) -> EvaluationResult:
    """Evaluate an agent response against a verified test case."""
    actual_output = normalize_output(response.answer)

    if case.expected_output_contains:
        required_phrases = [
            normalize_output(phrase)
            for phrase in case.expected_output_contains
        ]

        invalid_phrases = [
            phrase for phrase in required_phrases if not phrase
        ]

        missing_phrases = [
            phrase
            for phrase in required_phrases
            if not phrase or not phrase_is_present(phrase, actual_output)
        ]

        output_matches = not missing_phrases and not invalid_phrases
    else:
        expected_output = normalize_output(case.expected_output)
        output_matches = actual_output == expected_output
        missing_phrases = []

    actual_tools = [
        tool_call.tool_name
        for tool_call in response.tool_calls
        if tool_call.success
    ]

    missing_tools = [
        tool
        for tool in case.expected_tools
        if tool not in actual_tools
    ]

    output_score = 1.0 if output_matches else 0.0

    if case.expected_tools:
        tools_score = (
            len(case.expected_tools) - len(missing_tools)
        ) / len(case.expected_tools)
        score = (output_score + tools_score) / 2
    else:
        score = output_score

    passed = output_matches and not missing_tools and response.success

    feedback_parts = []

    if output_matches:
        if case.expected_output_contains:
            feedback_parts.append(
                "All required output phrases were present."
            )
        else:
            feedback_parts.append("Output matched the expected result.")
    else:
        if case.expected_output_contains:
            feedback_parts.append(
                "Required output phrases missing: "
                f"{', '.join(missing_phrases)}."
            )
        else:
            feedback_parts.append(
                "Output did not match the expected result."
            )

    if missing_tools:
        feedback_parts.append(
            "Expected tools not called successfully: "
            f"{', '.join(missing_tools)}."
        )
    elif case.expected_tools:
        feedback_parts.append(
            "All expected tools were called successfully."
        )

    if not response.success:
        feedback_parts.append("Agent execution was unsuccessful.")

    return EvaluationResult(
        case_id=case.case_id,
        actual_output=response.answer,
        passed=passed,
        score=score,
        expected_output=case.expected_output,
        feedback=" ".join(feedback_parts),
        expected_tools=case.expected_tools,
        actual_tools=actual_tools,
        model=model,
        iterations=response.iterations,
    )
