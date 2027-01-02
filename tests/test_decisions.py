import asyncio

import httpx

from skydive_agent.config import LLMConfig
from skydive_agent.llm.agent_cli import AgentAwareLLM


def test_decisions_routes_and_abstains():
    async def run():
        llm = AgentAwareLLM(LLMConfig(dialect="codex", gemini_decisions=True))
        events = []
        llm.trace = lambda name, **data: events.append(data)
        decisions = iter([("yes", .9), ("HOLD", .91), ("yes", .45), ("help", .99)])

        def serve(request):
            choice, confidence = next(decisions)
            return httpx.Response(200, json={"answers": {"decision": {
                "choice": choice, "confidence": confidence}}})

        llm.decisions.client = httpx.AsyncClient(transport=httpx.MockTransport(serve))

        async def fallback(lane, messages):
            raise AssertionError("Unexpected generative routing call")
            yield

        llm._run = fallback
        try:
            assert await llm.look("ready?", b"x") == "yes"
            assert await llm.voice_intent("wait", "goal", "plan") == ("HOLD", "")
            assert await llm.look("ready?", b"x") == "help"
            assert events[-1]["outcome"] == "uncertain"
            assert await llm.look("ready?", b"x") == "help"
            assert len(events) == 4
        finally:
            await llm.aclose()

    asyncio.run(run())


def test_multi_question_preserves_mapping_and_keeps_other_answers():
    async def run():
        from skydive_agent.llm.decisions import Decisions
        import json
        decisions = Decisions()
        calls = []

        def serve(req):
            body = json.loads(req.content)
            calls.append(body)
            assert len(body["input"]) == 1
            assert set(body["questions"]) == {"q0", "q1"}
            return httpx.Response(200, json={"answers": {
                "q1": {"choice":"yes", "confidence":.4},
                "q0": {"choice":"no", "confidence":.99},
            }})

        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            decisions.client = client
            assert await decisions.look(["A?", "B?"], b"frame", None) == ["no", None]
            assert len(calls) == 1

    asyncio.run(run())
