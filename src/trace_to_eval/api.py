
from fastapi import FastAPI, HTTPException

from trace_to_eval.agent.agent import TraceableAgent
from trace_to_eval.config import get_settings
from trace_to_eval.schemas.agent import AgentRequest, AgentResponse

settings = get_settings()

app = FastAPI(
    title="Trace-to-Eval",
    description="Observability-driven AI agent evaluation system.",
    version="0.1.0",
)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "application": settings.app_name,
        "message": "Trace-to-Eval API is running.",
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "healthy",
        "environment": settings.app_env,
    }


@app.post("/agent/run", response_model=AgentResponse)
async def run_agent(request: AgentRequest) -> AgentResponse:
    try:
        agent = TraceableAgent()
        return await agent.run(request.message)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Agent execution failed.",
        ) from exc
