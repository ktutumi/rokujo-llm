"""E2E test: run measure.py as a subprocess against the stub and check the records it writes.

Run from the repository root:

	uv run --project harness python harness/e2e/run_e2e.py

The test writes harness/e2e-result.json and exits 0 only when every check passes.
"""

import getpass
import json
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import jsonschema

sys.path.insert(0, str(Path(__file__).parent))
from scenarios import SCENARIOS  # noqa: E402
from stub_server import StubServer  # noqa: E402

HARNESS = Path(__file__).resolve().parent.parent
REPO = HARNESS.parent
OUT = HARNESS / "e2e" / "out"
RESULT = HARNESS / "e2e-result.json"
SCHEMA = json.loads((REPO / "data" / "schema" / "run.schema.json").read_text(encoding="utf-8"))

TIME_TOLERANCE_S = 0.04
RATE_TOLERANCE = 0.30

checks = []


def check(name, passed, expected, actual):
    checks.append({"name": name, "pass": bool(passed), "expected": expected, "actual": actual})


def equal(name, actual, expected):
    check(name, actual == expected, expected, actual)


def near(name, actual, expected, tolerance):
    passed = isinstance(actual, (int, float)) and abs(actual - expected) <= tolerance
    check(name, passed, f"{expected} +/- {tolerance:.3g}", actual)


def near_time(name, actual, expected):
    near(name, actual, expected, TIME_TOLERANCE_S)


def near_rate(name, actual, expected):
    near(name, actual, expected, expected * RATE_TOLERANCE)


def run_case(case, base_url, model, extra_args=(), expect_records=1, harness=HARNESS, out=None):
    """Run measure.py once. Return (exit code, record or None, log directory)."""
    out = out or OUT / case
    record_dir = out / "records"
    log_dir = out / "logs"
    before = set(record_dir.glob("*.json")) if record_dir.exists() else set()
    command = [
        sys.executable, str(harness / "measure.py"),
        "--base-url", base_url,
        "--model", model,
        "--hardware", "e2e-stub",
        "--runtime", "stub",
        "--execution-mode", "plain",
        "--config-label", "e2e",
        "--prompts", str(harness / "prompts" / "smoke.jsonl"),
        "--trials", "1",
        "--record-dir", str(record_dir),
        "--log-dir", str(log_dir),
        *extra_args,
    ]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=120)
    (OUT / case).mkdir(parents=True, exist_ok=True)
    (OUT / case / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (OUT / case / "stderr.txt").write_text(proc.stderr, encoding="utf-8")
    records = sorted(set(record_dir.glob("*.json")) - before) if record_dir.exists() else []
    equal(f"{case}: number of records written", len(records), expect_records)
    if len(records) != 1:
        return proc.returncode, None, log_dir
    record = json.loads(records[0].read_text(encoding="utf-8"))
    errors = [e.message for e in jsonschema.Draft202012Validator(SCHEMA).iter_errors(record)]
    equal(f"{case}: record matches the schema", errors, [])
    equal(f"{case}: record file is named after run_id", records[0].stem, record.get("run_id"))
    return proc.returncode, record, log_dir


def last_log_lines(log_dir):
    """The last line of the response that each stream log holds, or None for a log without lines."""
    logs = [log.read_text(encoding="utf-8").splitlines() for log in sorted(log_dir.rglob("*.jsonl"))]
    return [json.loads(lines[-1])["line"] if lines else None for lines in logs]


def measured(record):
    return [t for t in record["trials"] if not t["warmup"]]


def check_trials(case, record, expected, times=(), rates=()):
    """Check every measured trial: exact fields in expected, timed fields in times and rates."""
    for trial in measured(record):
        label = f"{case}: trial {trial['index']}"
        for field, value in expected.items():
            equal(f"{label} {field}", trial[field], value)
        for field, value in times:
            near_time(f"{label} {field}", trial[field], value)
        for field, value in rates:
            near_rate(f"{label} {field}", trial[field], value)


FAILED_TRIAL = {
    "ok": False, "ttft_s": None, "ttfa_s": None, "thinking_s": None, "answer_s": None,
    "thinking_chars": None, "answer_chars": None, "answer_chars_per_s": None,
    "prompt_tokens": None, "completion_tokens": None, "reasoning_tokens": None,
    "decode_tokens_per_s": None, "reasoning_format": None, "finish_reason": None, "total_s": None,
}

PLAIN_EXACT = {
    "ok": True, "error": None, "http_status": 200, "finish_reason": "stop",
    "reasoning_format": "none", "thinking_s": None, "thinking_chars": 0, "answer_chars": 6,
}
PLAIN_TIMES = (("ttft_s", 0.15), ("ttfa_s", 0.15), ("answer_s", 0.10))

# Every request field that the harness sets, with a value that the stub accepts. The list is
# written by hand, so a field that measure.py starts to set must be added here as well.
HARNESS_FIELD_OVERRIDES = {
    "model": "stub/plain",
    "messages": [{"role": "user", "content": "same every time"}],
    "max_tokens": 1,
    "temperature": 1,
    "top_p": 0.5,
    "stream": False,
    "stream_options": {"include_usage": False},
}


def check_no_private_data(case, record, log_dir, port):
    text = json.dumps(record, ensure_ascii=False)
    for log in log_dir.rglob("*"):
        if log.is_file():
            text += log.read_text(encoding="utf-8")
    forbidden = {
        "loopback address": "127.0.0.1",
        "localhost": "localhost",
        "port": f":{port}",
        "user name": getpass.getuser(),
        "host name": socket.gethostname().split(".")[0],
        "home directory": str(Path.home()),
    }
    found = [what for what, needle in forbidden.items() if needle and needle in text]
    equal(f"{case}: record and logs hold no address, host, user, or home path", found, [])


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    server = StubServer(SCENARIOS).start()
    base_url = f"http://127.0.0.1:{server.port}/v1"

    # --- plain: the baseline, with two trials per prompt and an extra request field.
    code, record, log_dir = run_case(
        "plain", base_url, "stub/plain",
        ["--trials", "2", "--extra-body", '{"enable_thinking": false}'],
    )
    equal("plain: exit code", code, 0)
    if record:
        equal("plain: synthetic", record["synthetic"], True)
        equal("plain: token_count_source", record["token_count_source"], "server_usage")
        equal("plain: trial count", len(record["trials"]), 5)
        equal("plain: only trial 0 is a warm-up", [t["warmup"] for t in record["trials"]],
              [True, False, False, False, False])
        equal("plain: prompt order", [t["prompt_id"] for t in record["trials"]],
              ["prose-ja-1", "prose-ja-1", "prose-ja-1", "code-py-1", "code-py-1"])
        check_trials("plain", record,
                     {**PLAIN_EXACT, "prompt_tokens": 12, "completion_tokens": 4, "reasoning_tokens": None},
                     PLAIN_TIMES,
                     (("answer_chars_per_s", 40.0), ("decode_tokens_per_s", 30.0)))
        equal("plain: aggregate n", {k: v["n"] for k, v in record["aggregates"].items()},
              {"prose": 2, "code": 2})
        near_time("plain: aggregate prose ttft median", record["aggregates"]["prose"]["ttft_s"]["median"], 0.15)
        near_rate("plain: aggregate code chars/s median",
                  record["aggregates"]["code"]["answer_chars_per_s"]["median"], 40.0)
        equal("plain: config", {k: record["config"][k] for k in ("label", "execution_mode", "cache_mode", "extra_body")},
              {"label": "e2e", "execution_mode": "plain", "cache_mode": "cold",
               "extra_body": {"enable_thinking": False}})
        check_no_private_data("plain", record, log_dir, server.port)

        logs = sorted(log_dir.rglob("*.jsonl"))
        equal("plain: one stream log per trial", len(logs), 5)
        equal("plain: trial log paths exist",
              [(log_dir / t["log"]).is_file() for t in record["trials"]], [True] * 5)
        first_log = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
        sent = [line for _, line in SCENARIOS["plain"]["events"]]
        equal("plain: stream log keeps every line of the scenario up to [DONE], in order",
              [entry["line"] for entry in first_log], sent[:sent.index("data: [DONE]") + 1])

        requests = server.requests_for("plain")
        equal("plain: request count", len(requests), 5)
        first_lines = [r["messages"][0]["content"].split("\n", 1)[0] for r in requests]
        equal("plain: every request starts with a different line", len(set(first_lines)), 5)
        equal("plain: the original prompt follows the unique line",
              all("\n" in r["messages"][0]["content"] and
                  r["messages"][0]["content"].split("\n", 1)[1].startswith(("自宅", "Return"))
                  for r in requests), True)
        equal("plain: request asks for a stream with usage",
              [(r.get("stream"), r.get("stream_options")) for r in requests],
              [(True, {"include_usage": True})] * 5)
        equal("plain: extra body reaches the server", [r.get("enable_thinking") for r in requests], [False] * 5)
        equal("plain: request holds only the harness fields and the extra body",
              [sorted(r) for r in requests], [sorted([*HARNESS_FIELD_OVERRIDES, "enable_thinking"])] * 5)
        equal("plain: sampling parameters", [(r["max_tokens"], r["temperature"], r["top_p"]) for r in requests],
              [(256, 0, 1)] * 5)

    # --- three ways to send thinking text.
    thinking_times = (("ttft_s", 0.10), ("ttfa_s", 0.25), ("thinking_s", 0.15), ("answer_s", 0.10))
    for case, reasoning_tokens in (("reasoning_content", 3), ("reasoning", None)):
        code, record, _ = run_case(case, base_url, f"stub/{case}")
        equal(f"{case}: exit code", code, 0)
        if record:
            check_trials(case, record,
                         {"ok": True, "reasoning_format": case, "thinking_chars": 3, "answer_chars": 4,
                          "completion_tokens": 6, "reasoning_tokens": reasoning_tokens},
                         thinking_times,
                         (("answer_chars_per_s", 20.0), ("decode_tokens_per_s", 20.0)))

    code, record, _ = run_case("think_tag_split", base_url, "stub/think_tag_split")
    equal("think_tag_split: exit code", code, 0)
    if record:
        check_trials("think_tag_split", record,
                     {"ok": True, "reasoning_format": "think_tag", "thinking_chars": 3, "answer_chars": 4,
                      "completion_tokens": 8},
                     (("ttft_s", 0.10), ("ttfa_s", 0.30), ("thinking_s", 0.20), ("answer_s", 0.10)),
                     (("answer_chars_per_s", 20.0), ("decode_tokens_per_s", 7 / 0.30)))

    # --- no usage from the server: token fields stay null, character rate still works.
    code, record, _ = run_case("no_usage", base_url, "stub/no_usage")
    equal("no_usage: exit code", code, 0)
    if record:
        equal("no_usage: token_count_source", record["token_count_source"], None)
        check_trials("no_usage", record,
                     {**PLAIN_EXACT, "prompt_tokens": None, "completion_tokens": None, "decode_tokens_per_s": None},
                     PLAIN_TIMES, (("answer_chars_per_s", 40.0),))
        equal("no_usage: aggregate decode rate is null",
              record["aggregates"]["prose"]["decode_tokens_per_s"], None)

    # --- SSE details that differ between servers.
    code, record, _ = run_case("sse_quirks", base_url, "stub/sse_quirks")
    equal("sse_quirks: exit code", code, 0)
    if record:
        check_trials("sse_quirks", record, {**PLAIN_EXACT, "completion_tokens": 4}, PLAIN_TIMES,
                     (("answer_chars_per_s", 40.0), ("decode_tokens_per_s", 30.0)))

    # --- the whole answer in one delta: no rate, and no division by zero.
    code, record, _ = run_case("single_delta", base_url, "stub/single_delta")
    equal("single_delta: exit code", code, 0)
    if record:
        check_trials("single_delta", record,
                     {"ok": True, "answer_chars": 2, "answer_s": 0, "answer_chars_per_s": None,
                      "completion_tokens": 1, "decode_tokens_per_s": None},
                     (("ttft_s", 0.15),))

    # --- failures: the record is still written, the trial has no numbers, and the exit code is 3.
    failures = (
        ("http_500", "stub/http_500", base_url, [], "http_error", 500),
        ("abort_mid_stream", "stub/abort_mid_stream", base_url, [], "stream_interrupted", 200),
        ("no_finish_reason", "stub/no_finish_reason", base_url, [], "stream_interrupted", 200),
        ("empty", "stub/empty", base_url, [], "empty_response", 200),
        ("two_choices", "stub/two_choices", base_url, [], "multiple_choices", 200),
        ("two_choices_in_one_chunk", "stub/two_choices_in_one_chunk", base_url, [], "multiple_choices", 200),
        ("stall", "stub/stall", base_url, ["--timeout", "0.4"], "timeout", 200),
        ("connection_refused", "stub/plain", f"http://127.0.0.1:{closed_port()}/v1", [], "connection_error", None),
    )
    for case, model, url, extra, error, status in failures:
        started = time.perf_counter()
        code, record, log_dir = run_case(case, url, model, extra)
        elapsed = time.perf_counter() - started
        equal(f"{case}: exit code", code, 3)
        if record:
            equal(f"{case}: measured trial count", len(measured(record)), 2)
            equal(f"{case}: token_count_source", record["token_count_source"], None)
            check_trials(case, record, {**FAILED_TRIAL, "error": error, "http_status": status})
            equal(f"{case}: aggregates count no trial", [v["n"] for v in record["aggregates"].values()], [0, 0])
            equal(f"{case}: aggregates hold no statistics",
                  [v["ttft_s"] for v in record["aggregates"].values()], [None, None])
            check_no_private_data(case, record, log_dir, server.port)
        if case == "stall":
            check("stall: three requests give up within 4 seconds", elapsed < 4.0, "< 4.0", round(elapsed, 2))

    # --- private strings: a local path or the server address never reaches a record or a log.
    code, _, log_dir = run_case("echo_model_path", base_url, "stub/echo_model_path", expect_records=0)
    equal("echo_model_path: exit code", code, 4)
    equal("echo_model_path: no log is kept", [p.name for p in log_dir.rglob("*") if p.is_file()], [])

    requests_before = len(server.requests)
    code, _, _ = run_case("model_is_local_path", base_url, f"{Path.home()}/models/example.gguf", expect_records=0)
    equal("model_is_local_path: exit code", code, 2)
    equal("model_is_local_path: no request is sent", len(server.requests) - requests_before, 0)

    # --- --extra-body cannot set a field that the harness sets: the record would describe another request.
    # It cannot set n either, not even to 1: the harness measures one completion per request.
    rejected = [(f"extra_body_sets_{field}", field, value) for field, value in HARNESS_FIELD_OVERRIDES.items()]
    rejected += [("extra_body_sets_n", "n", 2), ("extra_body_sets_n_to_one", "n", 1)]
    for case, field, value in rejected:
        requests_before = len(server.requests)
        code, _, _ = run_case(case, base_url, "stub/plain", ["--extra-body", json.dumps({field: value})],
                              expect_records=0)
        equal(f"{case}: exit code", code, 2)
        equal(f"{case}: no request is sent", len(server.requests) - requests_before, 0)
        # argparse prints the usage text first, and that text names other options. The error is the last line.
        error_line = (OUT / case / "stderr.txt").read_text(encoding="utf-8").splitlines()[-1:]
        equal(f"{case}: the error names this field and no other",
              [re.findall(r"'(\w+)'", line) for line in error_line if "argument --extra-body:" in line], [[field]])

    code, record, log_dir = run_case("model_label", base_url, "stub/plain", ["--model-label", "example-model"])
    equal("model_label: exit code", code, 0)
    if record:
        equal("model_label: record names the model by its label", record["model"]["id"], "example-model")

    code, record, log_dir = run_case("answer_mentions_localhost", base_url, "stub/answer_mentions_localhost")
    equal("answer_mentions_localhost: exit code", code, 0)
    if record:
        check_trials("answer_mentions_localhost", record, {"ok": True, "answer_chars": 29})

    # --- an answer that starts like a <think> tag: text that the harness held back keeps its arrival time.
    code, record, _ = run_case("answer_starts_like_think_tag", base_url, "stub/answer_starts_like_think_tag")
    equal("answer_starts_like_think_tag: exit code", code, 0)
    if record:
        equal("answer_starts_like_think_tag: measured trial count", len(measured(record)), 2)
        check_trials("answer_starts_like_think_tag", record,
                     {**PLAIN_EXACT, "answer_chars": 11, "completion_tokens": None, "decode_tokens_per_s": None},
                     (("ttft_s", 0.10), ("ttfa_s", 0.10), ("answer_s", 0.30)),
                     (("answer_chars_per_s", 10 / 0.30),))

    # --- a response that ends while the harness still holds text back: the held text is counted.
    code, record, _ = run_case("cut_off_before_think_tag", base_url, "stub/cut_off_before_think_tag")
    equal("cut_off_before_think_tag: exit code", code, 0)
    if record:
        equal("cut_off_before_think_tag: measured trial count", len(measured(record)), 2)
        check_trials("cut_off_before_think_tag", record,
                     {**PLAIN_EXACT, "finish_reason": "length", "answer_chars": 4},
                     (("ttft_s", 0.10), ("ttfa_s", 0.20), ("answer_s", 0.10)),
                     (("answer_chars_per_s", 3 / 0.10),))

    code, record, _ = run_case("cut_off_in_close_tag", base_url, "stub/cut_off_in_close_tag")
    equal("cut_off_in_close_tag: exit code", code, 0)
    if record:
        equal("cut_off_in_close_tag: measured trial count", len(measured(record)), 2)
        check_trials("cut_off_in_close_tag", record,
                     {"ok": True, "error": None, "http_status": 200, "finish_reason": "length",
                      "reasoning_format": "think_tag", "thinking_chars": 8, "answer_chars": 0,
                      "ttfa_s": None, "thinking_s": None, "answer_s": None, "answer_chars_per_s": None},
                     (("ttft_s", 0.10),))

    # --- the stream ends at [DONE]: the harness does not wait for the end of the response body.
    for case, extra in (("body_open_after_done", []), ("body_open_after_done_short_timeout", ["--timeout", "0.4"])):
        code, record, log_dir = run_case(case, base_url, "stub/body_open_after_done", extra)
        equal(f"{case}: exit code", code, 0)
        if record:
            equal(f"{case}: measured trial count", len(measured(record)), 2)
            check_trials(case, record, {**PLAIN_EXACT, "completion_tokens": 4},
                         (*PLAIN_TIMES, ("total_s", 0.29)))
            equal(f"{case}: every stream log ends at [DONE]", last_log_lines(log_dir), ["data: [DONE]"] * 3)

    code, record, log_dir = run_case("answer_holds_done_marker", base_url, "stub/answer_holds_done_marker")
    equal("answer_holds_done_marker: exit code", code, 0)
    if record:
        equal("answer_holds_done_marker: measured trial count", len(measured(record)), 2)
        check_trials("answer_holds_done_marker", record,
                     {**PLAIN_EXACT, "answer_chars": 18, "completion_tokens": 4},
                     (("ttft_s", 0.15), ("ttfa_s", 0.15), ("answer_s", 0.05), ("total_s", 0.29)))
        equal("answer_holds_done_marker: every stream log ends at [DONE]",
              last_log_lines(log_dir), ["data:[DONE]"] * 3)

    # --- git state: a run adds files to logs/ and data/runs/, and that must not mark the harness as changed.
    check_git_state(base_url)

    # --- a slow first request stays out of the aggregates.
    code, record, _ = run_case("slow_first", base_url, "stub/slow_first")
    equal("slow_first: exit code", code, 0)
    if record:
        near_time("slow_first: warm-up trial sees the slow start", record["trials"][0]["ttft_s"], 0.65)
        near_time("slow_first: aggregate ttft max excludes the warm-up",
                  record["aggregates"]["prose"]["ttft_s"]["max"], 0.15)

    server.shutdown()
    server.server_close()
    equal("stub: no request handler raised", server.errors, [])
    passed = all(c["pass"] for c in checks)
    cases = {}
    for c in checks:
        case = cases.setdefault(c["name"].split(":", 1)[0], {"checks": 0, "failed": 0})
        case["checks"] += 1
        case["failed"] += not c["pass"]
    result = {
        "pass": passed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "checks_total": len(checks),
        "checks_failed": sum(not c["pass"] for c in checks),
        "time_tolerance_s": TIME_TOLERANCE_S,
        "rate_tolerance": RATE_TOLERANCE,
        "cases": cases,
        "failed_checks": [c for c in checks if not c["pass"]],
    }
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for c in checks:
        if not c["pass"]:
            print(f"FAIL {c['name']}: expected {c['expected']!r}, got {c['actual']!r}")
    print(f"{len(checks) - result['checks_failed']}/{len(checks)} checks passed -> {RESULT.relative_to(REPO)}")
    return 0 if passed else 1


def check_git_state(base_url):
    """Commit a copy of the repository, then run measure.py there as the README says."""
    copy = OUT / "git_state" / "repo"
    shutil.copytree(REPO, copy, ignore=shutil.ignore_patterns(".git", ".venv", "out", "__pycache__"))

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(copy), "-c", "user.name=e2e", "-c", "user.email=e2e@example.invalid", *args],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "snapshot")
    head = git("rev-parse", "HEAD")

    def run(case):
        _, record, _ = run_case(case, base_url, "stub/plain", harness=copy / "harness", out=copy / "published")
        return record["harness"] if record else None

    for case in ("git_state first run", "git_state second run"):
        equal(f"{case}: harness is unchanged", run(case), {
            "git_commit": head, "git_dirty": False, "python": platform.python_version()})
    with (copy / "harness" / "rokujo_harness" / "analyze.py").open("a", encoding="utf-8") as f:
        f.write("# edited\n")
    state = run("git_state edited harness")
    equal("git_state edited harness: harness is marked as changed", state and state["git_dirty"], True)


def closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


if __name__ == "__main__":
    sys.exit(main())
