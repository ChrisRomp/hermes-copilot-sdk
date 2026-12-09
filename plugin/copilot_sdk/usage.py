"""Per-request assistant.usage accounting; aggregate RPCs are never charge sources."""
from decimal import Decimal

from openai.types.completion_usage import CompletionUsage, PromptTokensDetails


def _count(value):
    if type(value) is int and value >= 0:
        return value
    if type(value) is float and value >= 0 and value.is_integer():
        return int(value)
    return None


class Usage(CompletionUsage):
    copilot_cost: dict
    copilot_usage: dict


class Meter:
    def __init__(self):
        self.calls = {}
        self.incomplete = False

    def observe(self, data):
        accounting = data.get("accounting") or {}
        key = (accounting.get("sourceSessionId"), accounting.get("usageId"))
        if not all(isinstance(part, str) and part for part in key):
            self.incomplete = True
            return
        nano = _count((data.get("copilotUsage") or {}).get("totalNanoAiu"))
        charge = nano if data.get("aiCreditsStatus") == "complete" else None
        # A later complete record may fill in a partial observation. Conflicting
        # complete amounts are ambiguous, not a second charge.
        previous = self.calls.get(key)
        if previous and previous[0] is not None:
            if charge is not None and charge != previous[0]:
                self.incomplete = True
            return
        self.calls[key] = (charge, data)

    def finish(self, *, root_tokens=None, pattern=None, staged=False, model_uses=()):
        totals = {k: sum(_count(d.get(k)) or 0 for _, d in self.calls.values())
                  for k in ("inputTokens", "outputTokens", "cacheReadTokens", "cacheWriteTokens", "reasoningTokens")}
        complete = bool(self.calls) and not self.incomplete and all(v[0] is not None for v in self.calls.values())
        nano = sum(v[0] for v in self.calls.values()) if complete else None
        prompt = root_tokens if root_tokens is not None else (0 if staged else totals["inputTokens"])
        cache_read, cache_write = totals["cacheReadTokens"], totals["cacheWriteTokens"]
        if staged or root_tokens is not None:
            root_calls = [d for _, d in self.calls.values()
                          if (d.get("fusion") or {}).get("conversationScope") != "review"]
            last_root = root_calls[-1] if root_calls else None
            if staged and last_root is not None:
                cache_read = _count(last_root.get("cacheReadTokens")) or 0
                cache_write = _count(last_root.get("cacheWriteTokens")) or 0
            elif staged:
                cache_read = cache_write = 0
            cache_read = min(cache_read, prompt)
            cache_write = min(cache_write, max(0, prompt - cache_read))
        return Usage(
            prompt_tokens=prompt, completion_tokens=totals["outputTokens"],
            total_tokens=prompt + totals["outputTokens"],
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cache_read,
                                                      cache_write_tokens=cache_write),
            completion_tokens_details={"reasoning_tokens": totals["reasoningTokens"]},
            copilot_usage={"total_nano_aiu": nano, "ai_credits_status": "complete" if complete else "incomplete",
                           "root_prompt_tokens": root_tokens, "inference_input_tokens": totals["inputTokens"],
                           "inference_cache_read_tokens": totals["cacheReadTokens"],
                           "inference_cache_write_tokens": totals["cacheWriteTokens"],
                           "fusion_pattern": pattern, "model_uses": list(model_uses)},
            copilot_cost=dict(amount_usd=Decimal(nano) / 100_000_000_000 if complete else None,
                              status="actual" if complete else "unknown", source="provider_cost_api",
                              label="AI-credit equivalent (retail)" if complete else "Incomplete AI-credit accounting"),
        )
