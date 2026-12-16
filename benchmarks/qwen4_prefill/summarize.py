# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recompute the tables from requests.csv or a single replay JSONL file."""

import csv
import json
import math
import sys
from itertools import groupby
from pathlib import Path


def read_rows():
    if len(sys.argv) == 1:
        with Path(__file__).with_name("requests.csv").open() as f:
            yield from csv.DictReader(f)
        return
    with Path(sys.argv[1]).open() as f:
        for line in f:
            r = json.loads(line)
            if r["wave"]:
                yield dict(
                    policy="replay",
                    wave=r["wave"],
                    concurrency=r["c"],
                    kind=r["kind"],
                    start_s=r["t"],
                    ttft_s=r["ttft"],
                    completion_s=r["lat"],
                    output_tokens=r["out"],
                )


def summarize(rows, planned=False):
    elapsed = 0.0
    times = {"short": [], "long": [], "shared": [], "check": []}
    for _, group in groupby(rows, key=lambda x: x["wave"]):
        batch = list(group)
        start = min(float(x["start_s"]) for x in batch)
        elapsed += (
            max(float(x["start_s"]) + float(x["completion_s"]) for x in batch) - start
        )
        for i, x in enumerate(batch):
            lag = max(0, float(x["start_s"]) - start - i / 4) if planned else 0
            times[x["kind"]].append(
                (float(x["ttft_s"]) + lag, float(x["completion_s"]) + lag)
            )

    def p95(kind, index):
        values = sorted(pair[index] for pair in times[kind])
        return values[math.ceil(len(values) * 0.95) - 1]

    return (
        p95("short", 0),
        p95("long", 0),
        p95("long", 1),
        p95("short", 1),
        sum(int(x["output_tokens"]) for x in rows) / elapsed,
    )


if __name__ == "__main__":
    print("load policy short_ttft long_ttft long_e2e short_e2e output_tok_s")
    data = list(read_rows())
    for c in (16, 32, 64, 0):
        for policy in sorted({r["policy"] for r in data}):
            subset = [
                r for r in data if int(r["concurrency"]) == c and r["policy"] == policy
            ]
            assert len(subset) == (3 * c or 192)
            for planned in [False, True] if not c else [False]:
                label = c or ("planned" if planned else "sent")
                print(label, policy, *(f"{v:.3f}" for v in summarize(subset, planned)))
