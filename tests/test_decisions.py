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
