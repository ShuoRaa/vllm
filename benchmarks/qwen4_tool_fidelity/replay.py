# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reproduce the 64-request Qwen4 tool argument probe on a local server."""

import argparse
import concurrent.futures
import json
import urllib.request
from pathlib import Path


def requests_for_wave():
    values = {"text": "x<parameter=lang>z", "lang": "en"}
    for explicit in (False, True):
        for keys in (["text", "lang"], ["lang", "text"]):
            if explicit:
                prompt = (
                    "Call lookup exactly once using these exact arguments "
                    "in the order shown. "
                    "Preserve every character, including the final z in text. "
                    + json.dumps({k: values[k] for k in keys})
                )
            else:
                prompt = (
                    "Call lookup once. Provide arguments in this exact order: "
                    + ", then ".join(keys)
                    + ". Copy each value between BEGIN and END verbatim, "
                    "preserving all punctuation.\n"
                    + "\n".join(k + ": BEGIN" + values[k] + "END" for k in keys)
                )
            for stream in (False, True):
                yield dict(
                    model="qwen4-35b-a3b",
                    messages=[dict(role="user", content=prompt)],
                    temperature=0,
                    max_tokens=160,
                    stream=stream,
                    chat_template_kwargs=dict(enable_thinking=False),
                    tools=[
                        dict(
                            type="function",
                            function=dict(
                                name="lookup",
                                description=(
                                    "Look up the exact text in the specified language."
                                ),
                                parameters=dict(
                                    type="object",
                                    properties={k: dict(type="string") for k in keys},
                                    required=keys,
                                ),
                            ),
                        )
                    ],
                    tool_choice="auto",
                    return_token_ids=True,
                )


def capture(payload, endpoint):
    request = urllib.request.Request(
        endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        if not payload["stream"]:
            return [json.load(response)]
        rows = []
        for line in response:
            if line.startswith(b"data:"):
                data = line[5:].strip()
                if data == b"[DONE]":
                    return rows
                rows.append(json.loads(data))
    raise ValueError("incomplete SSE response")


def extract(rows):
    calls = {}
    ids = []
    for row in rows:
        for choice in row["choices"]:
            ids.extend(choice.get("token_ids") or [])
            message = choice.get("delta") or choice.get("message") or {}
            for i, call in enumerate(message.get("tool_calls") or []):
                index = call.get("index", i)
                fn = call.get("function") or {}
                calls[index] = calls.get(index, "") + (fn.get("arguments") or "")
    if not ids:
        raise ValueError("return_token_ids was requested but no tokens were returned")
    return ids, list(calls.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    endpoint = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    requests = list(requests_for_wave())
    with args.output.open("x") as log:
        for workers, repeats in [(1, 3), (8, 5)]:
            with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                for wave in range(repeats):
                    jobs = [pool.submit(capture, req, endpoint) for req in requests]
                    for req, job in zip(requests, jobs):
                        rows = job.result()
                        ids, calls = extract(rows)
                        record = dict(
                            workers=workers,
                            wave=wave,
                            request=req,
                            ids=ids,
                            calls=calls,
                            raw=rows,
                        )
                        print(json.dumps(record), file=log, flush=True)


if __name__ == "__main__":
    main()
