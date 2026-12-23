
import json
from pathlib import Path


results_path = Path("artifacts/six-case-candidate.json")

data = json.loads(results_path.read_text(encoding="utf-8"))

results = data.get("results", data) if isinstance(data, dict) else data

for result in results:
    print(f"ID: {result['case_id']}")
    print(f"Passed: {result['passed']}")
    print(f"Score: {result['score']}")
    print(f"Answer: {result['actual_output']}")
    print(f"Expected tools: {result['expected_tools']}")
    print(f"Actual tools: {result['actual_tools']}")
    print(f"Feedback: {result['feedback']}")
    print("-" * 65)
