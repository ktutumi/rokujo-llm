"""Build the run record from trial rows and validate it against the schema. No network."""

import json
import statistics
from pathlib import Path

import jsonschema

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "data" / "schema" / "run.schema.json"
AGGREGATED_FIELDS = ("ttft_s", "ttfa_s", "answer_chars_per_s", "decode_tokens_per_s")


def aggregate(trials: list[dict], kinds: list[str]) -> dict:
    out = {}
    for kind in kinds:
        counted = [t for t in trials if t["kind"] == kind and t["ok"] and not t["warmup"]]
        out[kind] = {"n": len(counted)}
        for name in AGGREGATED_FIELDS:
            values = [t[name] for t in counted if t[name] is not None]
            out[kind][name] = {
                "median": round(statistics.median(values), 6),
                "min": min(values),
                "max": max(values),
            } if values else None
    return out


def build(header: dict, trials: list[dict], kinds: list[str]) -> dict:
    record = {
        "schema_version": 1,
        **header,
        "token_count_source": (
            "server_usage" if any(t["completion_tokens"] is not None for t in trials) else None
        ),
        "trials": trials,
        "aggregates": aggregate(trials, kinds),
    }
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(record)
    return record
