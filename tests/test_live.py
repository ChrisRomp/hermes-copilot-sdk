"""Opt-in SDK smoke test. Both turns may incur Copilot charges."""
import os
from decimal import Decimal

import pytest

from copilot_sdk.profile import profile


@pytest.mark.skipif(os.environ.get("COPILOT_SDK_LIVE") != "1", reason="opt-in billable Copilot calls")
@pytest.mark.parametrize("model", ["gpt-5.6-luna", "fusion"])
def test_live_turn(model):
    client = profile.create_client()
    response = client.chat.completions.create(model=model, messages=[
        {"role": "user", "content": "Reply with only the word hello."},
    ])
    assert response.choices[0].message.content.strip()
    assert response.choices[0].finish_reason == "stop"
    cost = profile.get_usage_cost(model, response.usage)
    assert (cost.status, cost.source) == ("actual", "provider_cost_api")
    assert cost.amount_usd == Decimal(response.usage.copilot_usage["total_nano_aiu"]) / 100_000_000_000


@pytest.mark.skipif(os.environ.get("COPILOT_SDK_LIVE") != "1", reason="opt-in billable Copilot calls")
@pytest.mark.parametrize("model,variant", [("gpt-5.6-luna", False), ("fusion", False), ("fusion-high", False),
                                           ("fusion-max", False), pytest.param("fusion-max", True, id="max-variant")])
def test_live_stream(model, variant):
    client = profile.create_client()
    prompt = ("A team must migrate a queue without losing or duplicating work across retries. "
              "Compare transactional outbox and dual writes, challenge your assumptions as an independent "
              "reviewer, and give a short failure matrix and recommendation. Do not use tools.")
    if variant:
        prompt = ("Review a proposed distributed inventory counter that uses last-writer-wins when replicas "
                  "reconnect after a partition. First derive a minimal counterexample, then independently "
                  "audit two candidate merge rules against the inventory invariant. Give a concise design "
                  "with a falsifiable test and identify which requirement must be relaxed. Do not use tools.")
    stream = client.chat.completions.create(model=model, stream=True, messages=[
        {"role": "user", "content": prompt},
    ], extra_body={"_copilot_sdk": {"session_id": f"live-stream-{model}"}})
    try:
        chunks = list(stream)
    finally:
        stream.close()
    text = [c.choices[0].delta.content for c in chunks if c.choices and getattr(c.choices[0].delta, 'content', None)]
    assert ''.join(text).strip()
    assert chunks[-2].choices[0].finish_reason == "stop"
    usage = chunks[-1].usage
    assert profile.get_usage_cost(model, usage).status == "actual"
    print(f"{model}: pattern={usage.copilot_usage['fusion_pattern']}, text_chunks={len(text)}, "
          f"root_prompt_tokens={usage.copilot_usage['root_prompt_tokens']}, models={usage.copilot_usage['model_uses']}")
