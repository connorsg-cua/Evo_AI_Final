"""Check the vLLM server and, once data exists, estimate how long the experiment will take.

    python check_server.py
"""
import asyncio
import os
import time

import config
import llm


async def main():
    print(f"Server: {config.BASE_URL}   model: {config.MODEL}   temperature: {config.TEMPERATURE}")
    from openai import AsyncOpenAI
    served = [m.id for m in (await AsyncOpenAI(base_url=config.BASE_URL, api_key=config.API_KEY).models.list()).data]
    print("Served models:", served)
    if config.MODEL not in served:
        print(f"!! {config.MODEL} is not served. Set VLLM_MODEL to one of the above.")
        return
    t0 = time.time()
    raw = await llm.chat('Return only this JSON: {"theme": "test", "description": "a test"}')
    print(f"Test reply ({time.time() - t0:.1f}s): {raw[:200]!r}")
    if "<think>" in raw:
        print("!! Reply contains a thinking block. It is stripped, but it slows every call.")

    if os.path.exists(config.SYNTH_PATH):
        import gp
        from evaluate import load_groups, label_group
        groups = load_groups("train")
        tree = gp.seeds()["SynodAI"]
        t0 = time.time()
        outs = await asyncio.gather(*(label_group(tree, g) for g in groups))
        dt = time.time() - t0
        ok = sum(o is not None for o in outs)
        print(f"\nSynodAI seed on all {len(groups)} training groups: {dt:.1f}s, {ok}/{len(groups)} parsed")
        ex = next((o for o in outs if o), None)
        if ex:
            print(f"Example: {ex}")
        per_eval = dt
        evals = config.GP_RUNS * 2 * (config.POP_SIZE * (config.GENERATIONS + 1))  # GP + random, upper bound
        print(f"Upper bound: ~{evals} evaluations x {per_eval:.0f}s ≈ {evals * per_eval / 60:.0f} min "
              f"(less in practice: many programs are cached, and evaluations run in parallel).")


if __name__ == "__main__":
    asyncio.run(main())
