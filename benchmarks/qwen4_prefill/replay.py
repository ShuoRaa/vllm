# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run one policy against a local server and write a new JSONL file."""

import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

base = os.environ.get("VLLM_URL", "http://localhost:8000").rstrip("/")
start = time.monotonic()


def now():
    return round(time.monotonic() - start, 3)


def query(i, c, kind):
    rng = random.Random(i)
    marker = str(rng.randrange(10000000, 99999999))
    n = {"short": 40, "long": 3200, "shared": 2950, "check": 1300}[kind]
    prefix = "ABCD " * n
    if kind == "shared":
        prompt = (
            prefix
            + "\nWrite a numbered list of natural numbers starting at "
            + marker
            + "."
        )
    elif kind == "check":
        prompt = (
            "The access code for this fictional puzzle is "
            + marker
            + ".\n"
            + prefix
            + "\nReturn only the eight digits of the puzzle code from the beginning."
        )
    else:
        prompt = (
            "Document "
            + marker
            + "\n"
            + prefix
            + "\nWrite a long list of consecutive integers from 1, separated by spaces."
        )
    limit = 16 if kind == "check" else (96 if i % 3 else 192)
    data = dict(
        model="qwen4-35b-a3b",
        messages=[dict(role="user", content=prompt)],
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
        max_tokens=limit,
        ignore_eos=kind != "check",
    )
    t = now()
    first = None
    done = False
    body = ""
    usage = {}
    r = dict(i=i, t=t, kind=kind, c=c)
    try:
        with urlopen(
            Request(
                base + "/v1/chat/completions",
                json.dumps(data).encode(),
                {"Content-Type": "application/json"},
            ),
            timeout=240,
        ) as f:
            for s in f:
                if not s.startswith(b"data:"):
                    continue
                row = s[5:].strip()
                if row == b"[DONE]":
                    done = True
                    break
                x = json.loads(row)
                if x.get("usage"):
                    usage = x["usage"]
                for item in x["choices"]:
                    a = item["delta"].get("content") or ""
                    if a and first is None:
                        first = now()
                    body += a
                    if item.get("finish_reason"):
                        r["finish"] = item["finish_reason"]
        end = now()
        out = usage.get("completion_tokens", 0)
        if not done or first is None or not out or (kind != "check" and out != limit):
            raise ValueError("incomplete " + str((done, first, out, limit)))
        r.update(
            ttft=round(first - t, 3),
            lat=round(end - t, 3),
            tpot=round(1000 * (end - first) / max(1, out - 1), 2),
            inp=usage["prompt_tokens"],
            out=out,
            cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        )
        if kind == "check":
            r.update(correct=body.strip() == marker, expected=marker, answer=body[:90])
    except Exception as e:
        r.update(error=str(e)[:180])
    return r


kinds = ["long", "short", "shared", "short", "long", "shared", "short", "check"]


def wave(pool, w, c, n, rate=0):
    t = now()
    jobs = []
    for j in range(n):
        if rate:
            time.sleep(max(0, t + j / rate - now()))
        jobs.append(
            pool.submit(query, 60000 + w * 1000 + j, c, kinds[(j + w // 3) % 8])
        )
    rows = [job.result() for job in jobs]
    for x in rows:
        x["wave"] = w
        print(json.dumps(x), file=output)
    assert not any("error" in x for x in rows), [x for x in rows if "error" in x][:3]
    print(
        w,
        c,
        len(rows),
        round(now() - t, 2),
        *[
            round(statistics.mean(x["ttft"] for x in rows if x["kind"] == k), 3)
            for k in ("short", "long")
        ],
        flush=True,
    )


if __name__ == "__main__":
    with open(sys.argv[1], "x") as output, ThreadPoolExecutor(64) as pool:
        for w, c in enumerate([8, 16, 32, 64, 64, 32, 16, 16, 32, 64]):
            wave(pool, w, c, c)
        wave(pool, 10, 0, 192, 4)
