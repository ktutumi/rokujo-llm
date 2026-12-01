#!/usr/bin/env python3
"""Measure one model on one OpenAI-compatible server and write one run record.

Start and configure the server first. Then, from the repository root:

	uv run --project harness python harness/measure.py \\
		--base-url http://127.0.0.1:8000/v1 --model MODEL \\
		--hardware m5max-128gb --runtime omlx --execution-mode plain \\
		--prompts harness/prompts/smoke.jsonl \\
		--record-dir data/runs --log-dir logs

Exit codes:
  0  every measured trial succeeded
  2  usage error, nothing was sent
  3  the record was written, but at least one measured trial failed
  4  the server response held a private string, nothing was kept
"""

import argparse
import hashlib
import json
import platform
import re
import secrets
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from rokujo_harness import privacy, record
from rokujo_harness.analyze import METRIC_FIELDS, analyze
from rokujo_harness.capture import capture

LABEL = re.compile(r"[a-z0-9][a-z0-9.-]*")
HARNESS_DIR = Path(__file__).resolve().parent
# The request fields that run_trial sets. The record and the measurement depend on them, so --extra-body
# cannot set them.
HARNESS_FIELDS = ("model", "messages", "max_tokens", "temperature", "top_p", "stream", "stream_options")


class PrivateStringInResponse(Exception):
    pass


def label(value: str) -> str:
    if not LABEL.fullmatch(value):
        raise argparse.ArgumentTypeError(f"{value!r} must match {LABEL.pattern}")
    return value


def extra_body(value: str) -> dict:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    taken = [name for name in HARNESS_FIELDS if name in parsed]
    if taken:
        raise argparse.ArgumentTypeError(f"cannot set {', '.join(map(repr, taken))}, which the harness sets itself")
    if "n" in parsed:
        raise argparse.ArgumentTypeError("cannot set 'n': the harness measures one completion per request")
    return parsed


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="for example http://127.0.0.1:8000/v1. Not written to the record.")
    ap.add_argument("--model", required=True, help="model name to send in the request")
    ap.add_argument("--model-label", help="model name to write in the record, when --model is a local path")
    ap.add_argument("--quantization")
    ap.add_argument("--hardware", required=True, type=label, help="label of the machine, for example m5max-128gb")
    ap.add_argument("--runtime", required=True, type=label, help="label of the server software, for example omlx")
    ap.add_argument("--runtime-version")
    ap.add_argument("--execution-mode", required=True, choices=["plain", "speculative"])
    ap.add_argument("--config-label", type=label, default="default")
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--trials", type=int, default=3, help="measured trials per prompt")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument("--top-p", type=float, default=1)
    ap.add_argument(
        "--extra-body", type=extra_body, default={},
        help="JSON object of extra fields for every request. It cannot set n or a field that the harness sets,"
        " for example messages or max_tokens.",
    )
    ap.add_argument("--timeout", type=float, default=600, help="longest wait in seconds for the next bytes")
    ap.add_argument("--record-dir", required=True, type=Path)
    ap.add_argument("--log-dir", required=True, type=Path)
    return ap.parse_args()


def git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(HARNESS_DIR), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def with_unique_first_line(messages: list[dict]) -> list[dict]:
    """Start the prompt with a line no earlier request used, so no cached prefix matches."""
    first, *rest = messages
    return [{**first, "content": f"[run {uuid.uuid4().hex}]\n{first['content']}"}, *rest]


def run_trial(args, index: int, prompt: dict, warmup: bool, run_id: str, private: dict) -> tuple[dict, bool]:
    body = {
        "model": args.model,
        "messages": with_unique_first_line(prompt["messages"]),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        **args.extra_body,
    }
    result = capture(args.base_url, body, args.timeout)

    found = privacy.leaks(privacy.text_outside_deltas(result.lines), private)
    if found:
        raise PrivateStringInResponse(" and ".join(found))

    log = Path(run_id) / f"trial-{index:02d}.jsonl"
    log_path = args.log_dir / log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        for arrived, line in result.lines:
            f.write(json.dumps({"t": round(arrived, 6), "line": line}, ensure_ascii=False) + "\n")

    metrics = {"error": result.error} if result.error else analyze(result.lines)
    trial = {
        "index": index,
        "prompt_id": prompt["id"],
        "kind": prompt["kind"],
        "warmup": warmup,
        "ok": metrics["error"] is None,
        "error": metrics["error"],
        "http_status": result.http_status,
        **{name: metrics.get(name) for name in METRIC_FIELDS},
        "total_s": round(result.total_s, 6) if result.total_s is not None and metrics["error"] is None else None,
        "log": log.as_posix(),
    }
    status = "ok" if trial["ok"] else f"FAILED ({trial['error']})"
    print(
        f"[{index:02d}] {prompt['id']}{' warm-up' if warmup else ''}: {status}"
        f" ttft={trial['ttft_s']} ttfa={trial['ttfa_s']}"
        f" chars/s={trial['answer_chars_per_s']} tok/s={trial['decode_tokens_per_s']}",
        flush=True,
    )
    return trial, result.from_stub


def main() -> int:
    args = parse_args()
    prompt_bytes = args.prompts.read_bytes()
    prompts = [json.loads(line) for line in prompt_bytes.decode("utf-8").splitlines() if line.strip()]
    run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{args.hardware}-{args.runtime}-{secrets.token_hex(2)}"

    # Only the files that produce the numbers count. The run itself adds files to logs/ and data/runs/.
    dirty = git("status", "--porcelain", "--", ".", "../data/schema")
    header = {
        "run_id": run_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "synthetic": False,
        "hardware": {"id": args.hardware},
        "runtime": {"name": args.runtime, "version": args.runtime_version},
        "model": {"id": args.model_label or args.model, "quantization": args.quantization},
        "config": {
            "label": args.config_label,
            "execution_mode": args.execution_mode,
            "cache_mode": "cold",
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "extra_body": args.extra_body,
        },
        "prompt_set": {"id": args.prompts.stem, "sha256": hashlib.sha256(prompt_bytes).hexdigest()},
        "harness": {
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": None if dirty is None else bool(dirty),
            "python": platform.python_version(),
        },
    }
    private = privacy.needles(args.base_url)
    found = privacy.leaks(json.dumps(header, ensure_ascii=False), private)
    if found:
        print(
            f"error: the record would hold your {' and '.join(found)}. Nothing was sent."
            " If --model is a local path, pass --model-label with a public name.",
            file=sys.stderr,
        )
        return 2

    plan = [(prompts[0], True)] + [(p, False) for p in prompts for _ in range(args.trials)]
    trials = []
    try:
        for index, (prompt, warmup) in enumerate(plan):
            trial, from_stub = run_trial(args, index, prompt, warmup, run_id, private)
            trials.append(trial)
            header["synthetic"] = header["synthetic"] or from_stub
    except PrivateStringInResponse as found_kinds:
        shutil.rmtree(args.log_dir / run_id, ignore_errors=True)
        print(
            f"error: the server response holds your {found_kinds}. The run stopped and its logs were removed."
            " Serve the model under a name that is not a local path or address, then run again.",
            file=sys.stderr,
        )
        return 4

    kinds = list(dict.fromkeys(p["kind"] for p in prompts))
    run_record = record.build(header, trials, kinds)

    args.record_dir.mkdir(parents=True, exist_ok=True)
    path = args.record_dir / f"{run_id}.json"
    path.write_text(json.dumps(run_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"record: {path}")
    if run_record["synthetic"]:
        print("This record is synthetic. Do not publish it.")
    return 0 if all(t["ok"] for t in trials if not t["warmup"]) else 3


if __name__ == "__main__":
    sys.exit(main())
