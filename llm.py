"""Async client for the vLLM OpenAI-compatible server, with JSON parsing."""
import asyncio
import json
import os
import re
import time

import config

_client = None
_sem = None
STATS = {"calls": 0, "failures": 0, "seconds": 0.0}
FAIL_LOG = os.path.join(config.RESULTS_DIR, "llm_failures.jsonl")


def _get():
    global _client, _sem
    if _sem is None:
        _sem = asyncio.Semaphore(config.CONCURRENCY)
    if _client is None:
        from openai import AsyncOpenAI
        _client = AsyncOpenAI(base_url=config.BASE_URL, api_key=config.API_KEY,
                              timeout=config.REQUEST_TIMEOUT, max_retries=2)
    return _client, _sem


async def chat(prompt: str, temperature: float | None = None, max_tokens: int | None = None) -> str:
    client, sem = _get()
    temp = config.TEMPERATURE if temperature is None else temperature
    async with sem:
        t0 = time.time()
        STATS["calls"] += 1
        resp = await client.chat.completions.create(
            model=config.MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temp,
            max_tokens=max_tokens or config.MAX_TOKENS,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        out = resp.choices[0].message.content or ""
        STATS["seconds"] += time.time() - t0
        return out


def parse_json(text: str):
    """Strip thinking blocks and code fences, then parse the outermost JSON object."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


async def chat_json(prompt: str, temperature: float | None = None, retries: int = 1, tag: str = "",
                    max_tokens: int | None = None):
    """Returns (parsed_object_or_None, number_of_failed_attempts)."""
    fails = 0
    for _ in range(retries + 1):
        try:
            raw = await chat(prompt, temperature, max_tokens)
        except Exception as e:  # network / server errors count as failures
            raw = f"<<EXCEPTION {type(e).__name__}: {e}>>"
        obj = parse_json(raw)
        if obj is not None:
            return obj, fails
        fails += 1
        STATS["failures"] += 1
        with open(FAIL_LOG, "a") as f:
            f.write(json.dumps({"tag": tag, "raw": raw[:4000]}) + "\n")
    return None, fails
