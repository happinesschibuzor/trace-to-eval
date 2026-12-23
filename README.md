# Trace-to-Eval

**Turn AI agent failures into evaluation tests. Detect regressions. Block bad changes in CI.**

Trace-to-Eval is an evaluation and regression-testing framework for AI agents. It provides a structured workflow for capturing agent failures, converting verified failures into reusable evaluation cases, measuring agent behavior, comparing evaluation runs against approved baselines, and enforcing quality gates.

Instead of relying exclusively on whether an agent appears to work during manual testing, Trace-to-Eval introduces a repeatable evaluation process that can be integrated into development and continuous integration workflows.

The project demonstrates how agent observability, failure analysis, evaluation datasets, regression testing, and automated quality gates can work together.

---

## 1. The problem

AI agents can produce incorrect responses, fail to use the appropriate tools, behave inconsistently, or regress after changes to prompts, models, tools, or application logic.

Traditional software testing does not fully address these problems.

An application may pass its conventional unit tests while its agent produces a poor response or fails to execute the expected tool.

Common challenges include:

- Agent failures are difficult to reproduce consistently.
- Production failures do not automatically become regression tests.
- Evaluation results are often disconnected from the failures that motivated them.
- Changes to an agent can introduce regressions without being detected.
- Teams lack a repeatable way to determine whether an agent meets defined quality thresholds.

Trace-to-Eval addresses these challenges through a failure-to-evaluation workflow.

## 2. How it works

The central idea is to turn observed agent failures into reusable tests and use those tests to evaluate future changes.

### End-to-end workflow

1. **Execute the agent:** Send a request to the agent and observe its behavior.
2. **Capture failures:** Record exceptions and unsuccessful agent responses as structured failure records.
3. **Review the failure:** Examine the captured failure and determine what the agent should have done.
4. **Create an evaluation case:** Convert the human-verified expected behavior into a reusable test case.
5. **Run evaluations:** Execute the golden dataset against the agent.
6. **Persist results:** Store evaluation cases and results in SQLite.
7. **Compare runs:** Compare candidate results with an approved baseline.
8. **Enforce quality gates:** Check whether the candidate meets the required quality thresholds.
9. **Block regressions:** Return a failing process exit code when the quality gate fails, allowing CI to reject the candidate.

A captured failure is not automatically a valid evaluation case. Human review is necessary to define the expected behavior and avoid turning an incorrect assumption into a test.

### Workflow overview

```text
             AI Agent Execution
                     |
                     v
              Agent Behavior
                     |
             +-------+-------+
             |               |
          Success          Failure
             |               |
             |               v
             |        Failure Capture
             |               |
             |               v
             |        SQLite Persistence
             |               |
             |               v
             |        Human Verification
             |               |
             |               v
             |       Evaluation Case
             |               |
             +-------+-------+
                     |
                     v
              Golden Dataset
                     |
                     v
              Agent Evaluation
                     |
                     v
             Evaluation Results
                     |
                     v
             Baseline Comparison
                     |
                     v
               Quality Gate
                     |
              +------+------+
              |             |
            PASS          FAIL
              |             |
              v             v
          Accept         Block CI
          Candidate      Candidate
```

## 3. Core capabilities

### Failure capture

The failure-capture component records unsuccessful agent behavior as structured data.

It supports capturing agent exceptions and response failures, making it possible to inspect failures outside the original execution.

Captured records can be persisted using the SQLite failure store.

### Failure-to-test conversion

A failure becomes useful for regression testing when its expected behavior is explicitly defined.

Trace-to-Eval supports associating evaluation cases with their originating failure through `source_failure_id`.

This creates traceability between an observed problem and the test intended to prevent its recurrence.

### Evaluation datasets

Evaluation datasets contain reusable cases describing what an agent should do.

An evaluation case can specify:

- A unique case identifier.
- A descriptive name.
- The input supplied to the agent.
- The expected output.
- Required output phrases.
- Expected tool calls.
- Additional metadata.
- An optional originating failure identifier.

The repository includes a golden dataset in `datasets/golden.json`.

### Deterministic evaluation

The deterministic evaluator checks agent responses against defined evaluation criteria.

The current implementation checks expected output phrases and expected tool usage.

This provides a repeatable way to assess specific behaviors without relying entirely on subjective inspection.

### LLM-as-judge evaluation

The project also includes a separate LLM-judge evaluation path.

This provides an additional model-based evaluation mechanism for assessing agent responses.

LLM-judge results can be persisted and inspected through the dashboard.

Model-based evaluation is not a guarantee of correctness. Its reliability depends on the evaluation criteria, judge instructions, and model behavior.

### Evaluation persistence

SQLite stores evaluation-related records, including:

- Evaluation cases.
- Evaluation results.
- Evaluation history.
- Captured failures.
- LLM-judge results.

Persisting these records makes it possible to inspect previous evaluations and compare candidate behavior over time.

### Regression comparison

The regression comparator compares a candidate evaluation run against an approved baseline.

The current implementation identifies pass-to-fail regressions and reports related comparison information, including:

- Compared cases.
- Regressions.
- Improvements.
- New cases.
- Removed cases.

This makes it possible to detect when a previously passing evaluation case starts failing.

### Quality gates

The quality gate evaluates candidate results against configurable thresholds.

The checks include:

- Minimum pass rate.
- Minimum average evaluation score.
- Maximum permitted regressions.

A failed quality gate produces a non-zero CLI exit code, allowing automated pipelines to detect unacceptable evaluation results.

## 4. Architecture

The project is organized into components with separate responsibilities.

```text
src/trace_to_eval/
|
|-- agent/
|   |-- agent.py
|   |-- tools.py
|   `-- tool_definitions.py
|
|-- evaluation/
|   |-- evaluators.py
|   |-- llm_judge.py
|   `-- runner.py
|
|-- instrumentation/
|   `-- tracing.py
|
|-- observability/
|
|-- regression/
|   |-- failure_capture.py
|   |-- comparator.py
|   `-- quality_gate.py
|
|-- schemas/
|   |-- agent.py
|   |-- evaluation.py
|   `-- failure.py
|
|-- storage/
|   |-- evaluation_store.py
|   `-- failure_store.py
|
|-- api.py
|-- cli.py
|-- config.py
`-- dashboard.py
```

### Component responsibilities

| Component | Responsibility |
|---|---|
| `agent/` | Agent execution and tool integration |
| `evaluation/` | Deterministic evaluation, LLM judge and evaluation runner |
| `instrumentation/` | Tracing integration |
| `observability/` | Observability-related functionality |
| `regression/` | Failure capture, baseline comparison and quality gates |
| `schemas/` | Structured data models and validation |
| `storage/` | SQLite persistence |
| `api.py` | FastAPI application and HTTP endpoints |
| `cli.py` | Command-line evaluation workflow |
| `config.py` | Environment-based application configuration |
| `dashboard.py` | Streamlit evaluation dashboard |

### Technology stack

| Technology | Purpose |
|---|---|
| Python 3.13+ | Application development |
| OpenAI API | Agent model execution |
| Langfuse | Tracing integration |
| FastAPI | HTTP API |
| Streamlit | Evaluation dashboard |
| Pydantic | Data validation and schemas |
| SQLite | Local persistence |
| Pytest | Automated testing |
| Ruff | Linting and formatting |
| uv | Dependency and environment management |

## 5. Repository structure

```text
trace-to-eval/
|
|-- datasets/
|   |-- golden.json
|   `-- golden-baseline.json
|
|-- notebooks/
|   `-- trace_to_eval_demo.ipynb
|
|-- scripts/
|   |-- inspect_results.py
|   |-- test_regression_quality_gate.py
|   `-- test_regression_simulation.py
|
|-- src/
|   `-- trace_to_eval/
|       |-- agent/
|       |-- evaluation/
|       |-- instrumentation/
|       |-- observability/
|       |-- regression/
|       |-- schemas/
|       |-- storage/
|       |-- api.py
|       |-- cli.py
|       |-- config.py
|       `-- dashboard.py
|
|-- tests/
|   |-- integration/
|   |-- regression/
|   `-- unit/
|
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|
|-- .env.example
|-- .gitignore
|-- pyproject.toml
`-- uv.lock
```

## 6. Requirements

Before installing the project, ensure you have:

- Python 3.13 or later.
- [uv](https://docs.astral.sh/uv/).
- An OpenAI API key for live agent execution and evaluation.
- Optional Langfuse credentials for tracing integration.

## 7. Installation and configuration

### Clone the repository

```bash
git clone https://github.com/happinesschibuzor/trace-to-eval.git

cd trace-to-eval
```

### Install dependencies

```bash
uv sync --frozen
```

This installs the project dependencies using the committed lockfile.

### Configure environment variables

Create a local environment file.

**PowerShell:**

```powershell
Copy-Item .env.example .env
```

**macOS/Linux:**

```bash
cp .env.example .env
```

Configure `.env`:

```dotenv
OPENAI_API_KEY=your_openai_api_key

LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://cloud.langfuse.com

APP_ENV=development
LOG_LEVEL=INFO
```

The OpenAI API key is required for live agent evaluations.

Langfuse credentials are optional. Configure them when you want to use the tracing integration.

Never commit `.env` or expose API credentials.

## 8. Running evaluations with the CLI

The CLI is the primary entry point for executing a dataset and enforcing a quality gate.

### View available commands

```bash
uv run trace-to-eval --help
```

### View evaluation options

```bash
uv run trace-to-eval evaluate --help
```

### Run the golden evaluation dataset

```bash
uv run trace-to-eval evaluate \
  --dataset datasets/golden.json \
  --baseline datasets/golden-baseline.json
```

On PowerShell, the same command can be entered on one line:

```powershell
uv run trace-to-eval evaluate --dataset datasets/golden.json --baseline datasets/golden-baseline.json
```

The evaluation workflow:

1. Loads and validates the dataset.
2. Loads and validates the approved baseline.
3. Verifies baseline case coverage.
4. Executes the agent against each evaluation case.
5. Persists evaluation results.
6. Saves candidate results to JSON.
7. Compares candidate results against the baseline.
8. Evaluates the configured quality gate.
9. Prints a report and returns an appropriate exit code.

### Default quality-gate thresholds

| Metric | Default threshold |
|---|---:|
| Minimum pass rate | 90% |
| Minimum average score | 0.85 |
| Maximum regressions | 0 |

### Customize quality-gate thresholds

```bash
uv run trace-to-eval evaluate \
  --dataset datasets/golden.json \
  --baseline datasets/golden-baseline.json \
  --min-pass-rate 0.95 \
  --min-average-score 0.90 \
  --max-regressions 0
```

### CLI arguments

| Argument | Required | Description |
|---|---|---|
| `--dataset` | Yes | Evaluation dataset JSON file |
| `--baseline` | No | Approved baseline results JSON |
| `--results-output` | No | Candidate results output path |
| `--database` | No | SQLite evaluation database |
| `--min-pass-rate` | No | Minimum acceptable pass rate |
| `--min-average-score` | No | Minimum acceptable average score |
| `--max-regressions` | No | Maximum permitted regressions |

Default output locations:

```text
artifacts/latest-results.json
data/evaluations.db
```

### CLI exit codes

| Exit code | Meaning |
|---|---|
| `0` | Quality gate passed |
| `1` | Quality gate failed |
| `2` | Configuration, validation or execution error |

The non-zero exit codes make the CLI suitable for automated CI quality checks.

**API cost:** A live evaluation invokes the configured OpenAI model. Running the full dataset can incur API charges.

## 9. Evaluation dataset format

The golden dataset is a collection of evaluation cases represented as JSON.

Example:

```json
[
  {
    "case_id": "calculator-addition-001",
    "name": "Calculator addition",
    "input": "Calculate 12 plus 8.",
    "expected_output": "The result is 20.",
    "expected_output_contains": [
      "20"
    ],
    "expected_tools": [
      "calculate"
    ],
    "metadata": {
      "category": "tool_usage",
      "difficulty": "easy",
      "operation": "addition"
    }
  }
]
```

### Dataset fields

| Field | Purpose |
|---|---|
| `case_id` | Unique evaluation case identifier |
| `name` | Human-readable test name |
| `input` | Input supplied to the agent |
| `expected_output` | Expected response |
| `expected_output_contains` | Required output phrases |
| `expected_tools` | Expected tools |
| `metadata` | Additional evaluation information |

Datasets must contain unique case identifiers.

The CLI validates the dataset before executing the agent.

### Approved baseline

The baseline is a collection of previously reviewed evaluation results.

The repository includes:

```text
datasets/golden-baseline.json
```

It provides the reference results used for regression comparison.

A baseline should represent an approved state of agent behavior. It should not be casually regenerated after a failing evaluation, because doing so can normalize an existing regression.

## 10. FastAPI service

Trace-to-Eval also exposes agent execution through a FastAPI application.

Start the service:

```bash
uv run uvicorn trace_to_eval.api:app --reload
```

The service runs locally at:

```text
http://127.0.0.1:8000
```

### API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Health check |
| POST | `/agent/run` | Execute the agent |

### API documentation

FastAPI automatically provides interactive documentation:

```text
http://127.0.0.1:8000/docs
```

Alternative documentation:

```text
http://127.0.0.1:8000/redoc
```

### Example request

Send a POST request to:

```text
http://127.0.0.1:8000/agent/run
```

Request body:

```json
{
  "message": "Calculate 12 plus 8."
}
```

The endpoint executes the agent and returns the response using the `AgentResponse` schema.

Agent execution errors are returned as HTTP 500 responses.

## 11. Streamlit evaluation dashboard

The dashboard provides a visual interface for inspecting persisted evaluation information.

Start it with:

```bash
uv run streamlit run src/trace_to_eval/dashboard.py
```

Streamlit will provide a local URL, typically:

```text
http://localhost:8501
```

### Dashboard sections

| Section | Purpose |
|---|---|
| Overview | High-level evaluation information |
| Evaluation runs | Inspect stored evaluation runs |
| Test cases | Inspect evaluation cases |
| Regression analysis | Review baseline comparison information |
| Failures | Inspect captured agent failures |
| LLM judge | Inspect model-based evaluation results |

### Database behavior

The dashboard reads its SQLite databases in read-only mode.

It does not create or modify the databases when loading dashboard information.

If a local database is missing, the dashboard displays an appropriate warning and continues rendering. Empty database states are expected when the project has not yet generated local evaluation history.

Run evaluations and populate the relevant databases before expecting historical records to appear.

## 12. Notebook demonstration

The repository includes an end-to-end Jupyter notebook:

```text
notebooks/trace_to_eval_demo.ipynb
```

Start Jupyter:

```bash
uv run jupyter lab
```

Run it from the repository root so that environment variables and relative file paths resolve correctly.

### Notebook walkthrough

The notebook demonstrates:

1. Project setup and imports.
2. Loading the golden dataset and approved baseline.
3. Capturing and persisting a controlled agent failure.
4. Converting a failure into a human-verified evaluation case.
5. Running the golden dataset against the live agent.
6. Persisting and inspecting candidate evaluation results.
7. Comparing candidate results against an approved baseline.
8. Evaluating quality-gate conditions.
9. Simulating a regression.
10. Inspecting persisted evaluation history.

The controlled regression demonstration verifies that a previously passing case changed to a failing case and that the quality gate blocks it.

The live evaluation section makes real OpenAI API calls and may incur charges.

## 13. Testing and code quality

The project includes unit and integration tests.

### Run the complete test suite

```bash
uv run pytest tests -q
```

### Run the regression integration test

```bash
uv run pytest tests/integration/test_regression_pipeline.py -q
```

### Run Ruff lint checks

```bash
uv run ruff check src tests
```

### Check code formatting

```bash
uv run ruff format --check src tests
```

### Format code

```bash
uv run ruff format src tests
```

Run formatting before committing changes if the formatting check reports files that need modification.

## 14. Continuous integration

GitHub Actions is configured in:

```text
.github/workflows/ci.yml
```

The workflow runs on pushes and pull requests targeting:

- `main`
- `master`
- `develop`

It performs the following checks:

1. Checks out the repository.
2. Installs uv.
3. Installs Python 3.13.
4. Installs dependencies using the frozen lockfile.
5. Runs Ruff lint checks.
6. Checks Ruff formatting.
7. Runs the regression pipeline integration test.
8. Runs the complete test suite.

The CLI's exit codes also make its quality-gate workflow suitable for future integration into deployment pipelines.

## 15. Current limitations and evaluation considerations

Trace-to-Eval is an engineering demonstration of a failure-to-evaluation workflow. Its current capabilities have important limitations.

### Regression comparison

The current comparator identifies pass-to-fail regressions.

It does not currently flag a score decline when a case remains passing.

For example, a case whose score decreases from `1.0` to `0.8` but remains passing is not necessarily classified as a regression by the current comparator.

### Deterministic evaluation

The deterministic evaluator checks expected output phrases and tool usage.

It does not guarantee that a response is factually correct, complete, or semantically appropriate.

A response can satisfy the required phrases without being entirely correct.

### LLM-as-judge

The LLM-judge path provides an additional evaluation mechanism, but model-based judgments can be inconsistent or incorrect.

Judge instructions, evaluation criteria, and results should be reviewed carefully.

### Baseline quality

Regression detection depends on the quality of the approved baseline.

An inaccurate or unreviewed baseline can lead to misleading quality-gate results.

### Failure verification

Captured failures require human review before they should become permanent evaluation cases.

The expected behavior must be clearly defined rather than inferred automatically from the failed response.

## 16. Security and operational considerations

- Keep API keys in local environment variables or a protected secrets manager.
- Never commit `.env` files.
- Avoid including credentials or sensitive user information in evaluation datasets.
- Treat evaluation records and failure traces as potentially sensitive data.
- Review baseline changes before accepting them.
- Monitor API usage when running live model evaluations.
- Back up SQLite databases when preserving evaluation history.

## 17. Project objective

The long-term engineering objective is to make AI agent quality measurable and regression-resistant.

The core principle is:

**An agent failure should not remain an isolated debugging incident. When verified, it should become a reusable evaluation case that helps prevent the same failure from returning.**

Trace-to-Eval demonstrates the foundations of that workflow by connecting failure capture, evaluation, persistence, regression comparison, and CI quality gates.

---

## License

No open-source license has currently been specified for this repository. All rights are reserved unless a license is added.
