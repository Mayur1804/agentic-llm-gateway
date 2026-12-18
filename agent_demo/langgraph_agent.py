"""
LangGraph Agentic AI Demo Routed Through the LLM Gateway.

Demonstrates how a real multi-step tool-calling agent connects to our gateway
with ZERO custom SDK code—just point `ChatOpenAI(base_url=...)` at the gateway
and attach `x-agent-id` / `x-session-id` headers for per-agent cost tracking
and runaway-loop budget protection!

Usage:
    python agent_demo/langgraph_agent.py "Calculate 42 * 19 + 128 and check gateway pricing."
"""

from __future__ import annotations

import argparse
import ast
import operator
import os
import sys
import uuid
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent


# ------------------------------------------------------------------------------
# Safe Agent Tools (No external paid APIs needed to demonstrate tool calling)
# ------------------------------------------------------------------------------
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.left), _safe_eval_expr(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression such as '(42 * 19) + 128'."""
    try:
        parsed = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval_expr(parsed.body)
        return f"{expression} = {result:g}"
    except Exception as exc:
        return f"Calculation error: {exc}"


@tool
def lookup_model_pricing(model_name: str) -> str:
    """Look up approximate per-1M-token USD pricing for models configured in the gateway."""
    catalog = {
        "qwen2.5:3b": "Local Ollama model: $0.00 input / $0.00 output (free local CPU/GPU).",
        "gpt-oss-20b": "Groq OpenAI GPT-OSS 20B: $0.17 input / $0.36 output per 1M tokens.",
        "gpt-oss-120b": "Groq OpenAI GPT-OSS 120B: $0.33 input / $0.71 output per 1M tokens.",
        "gpt-6-luna": "OpenAI GPT-6 Luna: $0.10 input / $0.50 output per 1M tokens.",
        "gpt-4o-mini": "OpenAI GPT-4o Mini: $0.15 input / $0.60 output per 1M tokens.",
        "gemini-2.5-flash": "Google Gemini 2.5 Flash: ~$0.15 input / ~$0.60 output per 1M tokens.",
    }
    query = model_name.lower().strip()
    for key, info in catalog.items():
        if key in query or query in key:
            return info
    return f"Model '{model_name}' not found in local pricing table. Available: {', '.join(catalog.keys())}"


@tool
def estimate_monthly_llm_cost(
    requests_per_day: int,
    avg_input_tokens: int,
    avg_output_tokens: int,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> str:
    """Estimate monthly (30-day) USD LLM API spend given traffic volume and per-1M token rates."""
    monthly_reqs = requests_per_day * 30
    in_cost = (monthly_reqs * avg_input_tokens / 1_000_000.0) * input_price_per_1m
    out_cost = (monthly_reqs * avg_output_tokens / 1_000_000.0) * output_price_per_1m
    total = in_cost + out_cost
    return (
        f"Estimated 30-day spend for {monthly_reqs:,} requests: "
        f"${total:.2f}/month (input=${in_cost:.2f}, output=${out_cost:.2f})."
    )


def build_gateway_agent(
    gateway_base_url: str = "http://localhost:8000/v1",
    model: str = "auto",
    agent_id: str = "langgraph-ops-agent",
    session_id: str | None = None,
    budget_usd: float | None = None,
) -> Any:
    """
    Create a LangGraph ReAct agent whose LLM calls all flow through our gateway.

    Notice how `default_headers` injects `x-agent-id` and `x-session-id`,
    enabling per-agent observability and automatic budget caps!
    """
    headers: dict[str, str] = {
        "x-agent-id": agent_id,
        "x-session-id": session_id or f"sess-{uuid.uuid4().hex[:8]}",
    }
    if budget_usd is not None:
        headers["x-agent-budget-usd"] = str(budget_usd)

    llm = ChatOpenAI(
        model=model,
        api_key=os.getenv("GATEWAY_API_KEY", "gw-dev-local-key"),
        base_url=gateway_base_url,
        temperature=0.0,
        default_headers=headers,
    )

    tools = [calculator, lookup_model_pricing, estimate_monthly_llm_cost]
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=(
            "You are a concise AI infrastructure assistant. Use the provided tools "
            "whenever math or model pricing lookup is needed, then give a clear final answer."
        ),
    )


def run_agent_query(
    prompt: str,
    gateway_base_url: str = "http://localhost:8000/v1",
    model: str = "auto",
    agent_id: str = "langgraph-ops-agent",
    budget_usd: float | None = None,
) -> dict[str, Any]:
    """Run a single query through the LangGraph agent and return trace + final answer."""
    session_id = f"sess-{uuid.uuid4().hex[:8]}"
    agent = build_gateway_agent(
        gateway_base_url=gateway_base_url,
        model=model,
        agent_id=agent_id,
        session_id=session_id,
        budget_usd=budget_usd,
    )
    result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    messages = result.get("messages", [])
    final_answer = messages[-1].content if messages else ""
    tool_calls_used = [
        tc["name"]
        for m in messages
        if getattr(m, "tool_calls", None)
        for tc in m.tool_calls
    ]
    return {
        "session_id": session_id,
        "agent_id": agent_id,
        "final_answer": final_answer,
        "steps": len(messages),
        "tools_used": tool_calls_used,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LangGraph Agent via the LLM Gateway")
    parser.add_argument(
        "prompt",
        nargs="?",
        default="What is the pricing of gpt-6-luna, and what is 125 * 48?",
        help="Prompt to send to the agent",
    )
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--agent-id", default="langgraph-ops-agent")
    parser.add_argument("--budget-usd", type=float, default=None)
    args = parser.parse_args()

    print(f"[Agent Demo] Connecting to Gateway: {args.base_url} | model={args.model} | agent={args.agent_id}")
    output = run_agent_query(
        prompt=args.prompt,
        gateway_base_url=args.base_url,
        model=args.model,
        agent_id=args.agent_id,
        budget_usd=args.budget_usd,
    )
    print(f"\nSession ID : {output['session_id']}")
    print(f"Tools Used : {output['tools_used']}")
    print(f"Steps      : {output['steps']}")
    print(f"\nFinal Answer:\n{output['final_answer']}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[Agent Demo Error] {exc}", file=sys.stderr)
        sys.exit(1)
