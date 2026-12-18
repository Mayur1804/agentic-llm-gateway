"""Unit tests for the Smart Router module."""

from app.smart_router import SmartRouter


def _make_router() -> SmartRouter:
    return SmartRouter(
        complexity_threshold=3,
        long_prompt_chars=250,
        complex_keywords=[
            "architect",
            "compare",
            "trade-off",
            "step-by-step",
            "python",
            "algorithm",
            "microservice",
        ],
    )


def test_simple_prompt_routes_to_fast_tier():
    router = _make_router()
    decision = router.resolve(
        requested_model="auto",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
    )
    assert decision.resolved_tier == "fast-tier"
    assert decision.complexity_score < 3


def test_complex_prompt_routes_to_smart_tier():
    router = _make_router()
    decision = router.resolve(
        requested_model="auto",
        messages=[
            {
                "role": "user",
                "content": (
                    "Architect a fault-tolerant Python microservice algorithm and "
                    "compare trade-offs step-by-step."
                ),
            }
        ],
    )
    assert decision.resolved_tier == "smart-tier"
    assert decision.complexity_score >= 3


def test_tool_calling_and_code_block_route_to_smart_tier():
    router = _make_router()
    decision = router.resolve(
        requested_model="auto",
        messages=[{"role": "user", "content": "Fix this:\n```python\ndef f(): return 1/0\n```"}],
        tools=[{"type": "function", "function": {"name": "run_tests"}}],
    )
    assert decision.resolved_tier == "smart-tier"
    assert decision.complexity_score >= 4


def test_explicit_tier_or_model_is_respected():
    router = _make_router()
    decision = router.resolve(
        requested_model="groq-tier",
        messages=[{"role": "user", "content": "Hello"}],
    )
    assert decision.resolved_tier == "groq-tier"
