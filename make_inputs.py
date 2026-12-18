"""Generate the JSONL files for the Qwen4 GDN serving measurements."""
import json
from pathlib import Path

root = Path("/out")
root.mkdir(exist_ok=True)
for r in (1, 2, 3):
    with (root / f"data{r}.jsonl").open("w") as f:
        for g in range(4):
            shared = f"<|im_start|>user\nBatch {r}. Archive {g}. Verification code LEMON-{410+g}.\n"
            shared += "".join(
                f"Record {i}: the green team processed {i%83} items in the morning.\n"
                for i in range(150)
            )
            for j in range(8):
                prompt = (shared + f"Question {j}. What is the verification code? "
                          + "Only use the archive above. Preserve spelling, punctuation and digits. " * 7
                          + "Reply with the code only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
                print(json.dumps({"prompt": prompt}), file=f)

words = "the quick brown fox jumps over lazy dogs".split()
tags = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
for n, c in [(2500, 1), (2500, 16), (4096, 1), (20480, 1), (32640, 1), (65408, 1), (118336, 1), (130944, 1), (262016, 1)]:
    shared = "".join(" " + words[i % 8] for i in range(n))
    for k in (0, 1):
        with (root / f"n{n}-c{c}-{k}.jsonl").open("w") as f:
            for j in range(c):
                prompt = shared + (" " + tags[j + 16*k]) * 128
                print(json.dumps({"prompt": prompt}), file=f)
