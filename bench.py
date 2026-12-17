import asyncio, json, random, sys, time
import httpx, os
HDR = {"authorization": "Bearer " + open(os.environ["BENCH_KEY_FILE"]).read().strip()} if os.environ.get("BENCH_KEY_FILE") else {}
PORT, N, CONC, EFFORT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
MAXTOK = int(sys.argv[5]) if len(sys.argv) > 5 else 128
rng = random.Random(1217)
SYSTEM = ("You name functions recovered from a decompiled game engine binary. "
          "Given pseudo-C for one function and the names of its callees, reply with a JSON object "
          "with keys name (a snake_case C identifier, 2 to 6 words, describing what the function does) "
          "and summary (one sentence). Prefer names that match the subsystem suggested by callees, "
          "strings and field offsets. Do not explain. Do not wrap the JSON in code fences. ") * 6
WORDS = ["update", "entity", "physics", "streaming", "audio", "vehicle", "ped", "task", "script", "render",
         "matrix", "vector", "pool", "alloc", "free", "hash", "string", "network", "event", "queue"]
OPS = ["+", "-", "*", "^", "&", "|", ">>", "<<"]
def line():
    k = rng.randrange(5)
    v = lambda: f"v{rng.randrange(40)}"
    if k == 0:
        return f"  {v()} = *(int64_t *)({v()} + 0x{rng.randrange(0x400):x});"
    if k == 1:
        return f"  if ( {v()} {rng.choice(['<', '>', '==', '!='])} {rng.randrange(256)} )"
    if k == 2:
        return f"    {v()} = sub_14{rng.randrange(16**7):07x}({v()}, {v()});"
    if k == 3:
        return f"  {v()} = {v()} {rng.choice(OPS)} {v()};"
    return f"  *(float *)({v()} + 0x{rng.randrange(0x200):x}) = {rng.random():.4f};"
def prompt():
    n = rng.randint(20, 220)
    body = "\n".join(line() for _ in range(n))
    callees = "\n".join("_".join(rng.choice(WORDS) for _ in range(3)) for _ in range(rng.randint(2, 12)))
    fn = f"int64_t sub_14{rng.randrange(16**7):07x}(int64_t a1, int64_t a2)\n{{\n{body}\n  return result;\n}}"
    user = f"Function:\n```c\n{fn}\n```\nCallees:\n{callees}\nReply with JSON {{\"name\": ..., \"summary\": ...}}."
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
async def main():
    prompts = [prompt() for _ in range(N)]
    sem = asyncio.Semaphore(CONC)
    stats = {"ok": 0, "err": 0, "prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
    lat = []
    sample = []
    extra = {} if EFFORT == "omit" else {"reasoning_effort": EFFORT}
    async with httpx.AsyncClient(timeout=900, limits=httpx.Limits(max_connections=CONC + 8)) as client:
        async def one(p):
            async with sem:
                t = time.time()
                try:
                    r = await client.post(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                          headers=HDR, json={"model": "qwen4", "messages": p, "max_tokens": MAXTOK,
                                                "temperature": 0, **extra})
                    j = r.json()
                    u = j["usage"]
                except Exception as e:
                    stats["err"] += 1
                    if len(sample) < 2:
                        sample.append(repr(e)[:200])
                    return
                lat.append(time.time() - t)
                stats["ok"] += 1
                stats["prompt"] += u["prompt_tokens"]
                stats["completion"] += u["completion_tokens"]
                stats["cached"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                stats["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                if len(sample) < 2:
                    sample.append(j["choices"][0]["message"]["content"][:160])
        t0 = time.time()
        await asyncio.gather(*(one(p) for p in prompts))
        dt = time.time() - t0
    lat.sort()
    print(json.dumps({"n": N, "conc": CONC, "secs": round(dt, 1), "req_s": round(stats["ok"] / dt, 2),
                      "prompt_tok_s": round(stats["prompt"] / dt), "out_tok_s": round(stats["completion"] / dt),
                      "avg_prompt": round(stats["prompt"] / max(1, stats["ok"])),
                      "avg_out": round(stats["completion"] / max(1, stats["ok"]), 1),
                      "cached_frac": round(stats["cached"] / max(1, stats["prompt"]), 3),
                      "reasoning": stats["reasoning"], "err": stats["err"],
                      "p50": round(lat[len(lat) // 2], 2) if lat else None,
                      "p95": round(lat[int(len(lat) * 0.95)], 2) if lat else None, "sample": sample}))
asyncio.run(main())
