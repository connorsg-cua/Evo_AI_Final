"""Build the synthetic dataset.

    python gen_data.py

Each scenario is one imagined CitS dialogue with GROUPS_PER_SCENARIO themes.
Generation is split into two steps: first theme names, then quotes per theme
(one LLM call per theme). Group sizes are drawn from 1-10 (centred on 5-6).
Every group of 4+ quotes contains one planted dissenting quote.
"""
import asyncio
import json
import random

import config
import embed
import llm
from prompts import GEN_THEMES_PROMPT, GEN_QUOTES_PROMPT, DISSENT_INSTRUCTION, SCENARIOS, CITS_ROLE


def draw_sizes(rng, n):
    return rng.choices(range(1, 11), weights=config.SIZE_WEIGHTS, k=n)


async def make_theme_names(setting, question, n_groups):
    prompt = GEN_THEMES_PROMPT.format(setting=setting, question=question, n_groups=n_groups)
    for attempt in range(4):
        obj, _ = await llm.chat_json(prompt, temperature=config.GEN_TEMPERATURE,
                                     retries=0, tag="gen_themes", max_tokens=2000)
        if isinstance(obj, dict) and isinstance(obj.get("themes"), list):
            themes = [t for t in obj["themes"] if t.get("name") and t.get("description")]
            if len(themes) == n_groups:
                return themes
    return None


async def make_quotes(setting, question, theme, n):
    dissent = DISSENT_INSTRUCTION if n >= 4 else ""
    prompt = GEN_QUOTES_PROMPT.format(
        setting=setting, question=question,
        theme_name=theme["name"], theme_description=theme["description"],
        n=n, dissent_instruction=dissent)
    for attempt in range(4):
        obj, _ = await llm.chat_json(prompt, temperature=config.GEN_TEMPERATURE,
                                     retries=0, tag="gen_quotes", max_tokens=4000)
        if not isinstance(obj, dict) or not isinstance(obj.get("quotes"), list):
            continue
        qs = [q for q in obj["quotes"] if isinstance(q, dict) and str(q.get("text", "")).strip()]
        if len(qs) != n:
            continue
        dis = [i for i, q in enumerate(qs) if q.get("dissent") is True]
        if n >= 4 and len(dis) != 1:
            continue
        return qs
    return None


async def make_scenario(idx, rng):
    setting, question = SCENARIOS[idx % len(SCENARIOS)]
    sizes = draw_sizes(rng, config.GROUPS_PER_SCENARIO)

    themes = await make_theme_names(setting, question, len(sizes))
    if themes is None:
        raise RuntimeError(f"could not generate theme names for scenario {idx + 1}")

    quote_jobs = [make_quotes(setting, question, t, n) for t, n in zip(themes, sizes)]
    results = await asyncio.gather(*quote_jobs)

    if any(r is None for r in results):
        failed = [i for i, r in enumerate(results) if r is None]
        raise RuntimeError(f"scenario {idx + 1}: failed to generate quotes for themes {failed}")

    sid = f"S{idx + 1:02d}"
    meta = {"context_role": CITS_ROLE, "guiding_line": f"The guiding question is: {question}"}
    groups = []
    for j, (theme, qs) in enumerate(zip(themes, results)):
        dis = next((i for i, q in enumerate(qs) if q.get("dissent") is True), None)
        groups.append({
            "id": f"{sid}-G{j + 1}",
            "dataset": "synthetic",
            "scenario": sid,
            "setting": setting,
            "meta": meta,
            "gold_name": theme["name"],
            "gold_description": theme["description"],
            "quotes": [q["text"].strip() for q in qs],
            "dissent_index": dis,
            "size": len(qs),
        })
    print(f"  scenario {sid}: ok, sizes {sizes}")
    return groups


async def build_synthetic():
    rng = random.Random(config.SEED)
    print(f"Generating {config.N_SCENARIOS} synthetic scenarios with {config.MODEL} ...")
    specs = [(i, random.Random(rng.random())) for i in range(config.N_SCENARIOS)]
    scen = await asyncio.gather(*(make_scenario(i, r) for i, r in specs))
    order = list(range(len(scen)))
    rng.shuffle(order)
    groups = []
    for k, i in enumerate(order):
        for g in scen[i]:
            g["split"] = "train" if k < config.N_TRAIN_SCENARIOS else "heldout"
            g["spread"] = embed.spread(g["quotes"])
            groups.append(g)
    with open(config.SYNTH_PATH, "w") as f:
        json.dump(groups, f, indent=2, ensure_ascii=False)
    n_tr = sum(g["split"] == "train" for g in groups)
    print(f"Saved {len(groups)} groups ({n_tr} train / {len(groups) - n_tr} held-out) to {config.SYNTH_PATH}")


async def main():
    await build_synthetic()
    print("Read a few groups in data/ before going further: the experiment rests on them.")


if __name__ == "__main__":
    asyncio.run(main())
