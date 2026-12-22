"""Reranker protocol shared by the offline evaluation (src/rerank/reranker.py) and the API (src/serving):
prompt, JSON schema, one call to llama-server, and output validation. No torch or pandas, so the API image
stays small. Moved here unchanged from reranker.py in Phase 5.
"""

import json
import time

import httpx

N_CAND = 20
SYSTEM = "You are a movie recommendation expert. Answer with JSON only."


# ---------------------------------------------------------------- prompt + call
def make_prompt(cat, history, cands: list[int], scores: list[int] | None = None) -> str:
    liked = "\n".join(f"- {cat.label[i]}" for i in history[:5])
    lines = []
    for j, i in enumerate(cands):
        s = f" | score: {scores[j]}" if scores is not None else ""
        lines.append(f"[{cat.movie_id[i]}] {cat.label[i]}, {cat.genres[i]}{s}")
    score_note = (
        "Each candidate has a score from the recommender system (higher = the system thinks it is a better match).\n"
        if scores is not None
        else ""
    )
    return (
        f"A user recently enjoyed these movies (newest first):\n{liked}\n\n"
        f"Candidate movies:\n" + "\n".join(lines) + "\n\n" + score_note + "Rank ALL 20 candidates from most to least "
        "likely to be enjoyed by this user. Return a JSON array of 20 objects, each "
        '{"movie_id": <id in brackets>, "rank": <1-20>, "short_reason": <at most 8 words>}, ordered by rank.'
    )


def schema(cand_ids: list[int]) -> dict:
    return {
        "type": "array",
        "minItems": N_CAND,
        "maxItems": N_CAND,
        "items": {
            "type": "object",
            "properties": {
                "movie_id": {"type": "integer", "enum": [int(x) for x in cand_ids]},
                "rank": {"type": "integer", "minimum": 1, "maximum": N_CAND},
                "short_reason": {"type": "string", "maxLength": 80},
            },
            "required": ["movie_id", "rank", "short_reason"],
        },
    }


def call(client: httpx.Client, llm: dict, prompt: str, cand_ids: list[int]) -> tuple[str, float]:
    body = {
        "model": llm["model_name"],
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": llm["seed"],
        "max_tokens": 1400,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "ranking", "schema": schema(cand_ids)}},
    }
    t0 = time.time()
    r = client.post("/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], time.time() - t0


def parse(raw: str, cand_ids: list[int], strict: bool = False) -> tuple[list[int] | None, str]:
    """Returns (ranked movieIds or None for fallback, status). cand_ids in DISPLAYED order.
    strict=True: the plan's rule (any duplicate or missing ID -> fallback)."""
    try:
        arr = json.loads(raw)
        ids = [int(o["movie_id"]) for o in arr]
        ranks = [int(o["rank"]) for o in arr]
    except (ValueError, KeyError, TypeError):
        return None, "fallback_unparseable"
    if any(i not in set(cand_ids) for i in ids):
        return None, "fallback_unknown_id"
    if len(set(ids)) != len(ids) or set(ids) != set(cand_ids):
        # Tail repair (PREREGISTRATION Amendment 3): keep outputs whose top 10 is distinct; drop later repeats
        # and append missing candidates in their displayed order. Strict mode = the plan's original rule.
        if strict:
            return None, "fallback_duplicate_id" if len(set(ids)) != len(ids) else "fallback_missing_id"
        if len(set(ids[:10])) < 10:
            return None, "fallback_duplicate_in_top10"
        uniq = list(dict.fromkeys(ids))
        return uniq + [c for c in cand_ids if c not in set(uniq)], "ok_tail_repaired"
    if sorted(ranks) == list(range(1, N_CAND + 1)):
        return [i for _, i in sorted(zip(ranks, ids, strict=True))], "ok"
    return ids, "ok_rank_repaired"
