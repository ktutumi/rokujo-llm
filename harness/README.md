# Harness

`measure.py` sends fixed prompts to one OpenAI-compatible server and writes one run record.

The harness needs [uv](https://docs.astral.sh/uv/). Run every command from the repository root.

## Measure a model

Start the server and load the model first. The harness does not start a server.

```bash
uv run --project harness python harness/measure.py \
	--base-url http://127.0.0.1:8000/v1 --model MODEL \
	--hardware m5max-128gb --runtime omlx --execution-mode plain \
	--prompts harness/prompts/smoke.jsonl \
	--record-dir data/runs --log-dir logs
```

Run `uv run --project harness python harness/measure.py --help` for every option.

`--extra-body` adds fields to every request, for example a switch that turns thinking off. It cannot set `model`, `messages`, `max_tokens`, `temperature`, `top_p`, `stream`, or `stream_options`. The harness sets those fields itself, and the record and the measurement depend on them. It cannot set `n` either, not even to 1, because the harness measures one completion per request. If `--extra-body` holds one of these fields, the harness exits with code 2 before it sends a request.

The harness does not know other names that a server accepts for those fields, for example `max_completion_tokens`. Such a field reaches the server, and `config.extra_body` in the record shows it.

The command writes two things:

- `data/runs/<run_id>.json` is the run record. `data/schema/run.schema.json` defines every field.
- `logs/<run_id>/trial-NN.jsonl` is the raw response of each trial. Each line holds the arrival time in seconds and one line of the response body. The harness stops reading at the `data: [DONE]` line, so the log ends there.

The record holds the labels that you pass on the command line. It does not hold the base URL, the host name, or the user name.

## Private strings

This repository is public, and a stream log stores the server response verbatim. The harness therefore refuses to keep your home directory path or the server address:

- If `--model` is a local path, pass `--model-label` with a public name. Without the label, the harness exits with code 2 before it sends a request.
- If the server response holds one of those strings outside the generated text, the harness stops, removes the logs of that run, and exits with code 4. Serve the model under a name that is not a local path, then run again.

The harness does not check the generated text, because a model can write an address in an answer.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Every measured trial succeeded. |
| 2 | Usage error. The harness sent nothing. |
| 3 | The harness wrote the record, but at least one measured trial failed. |
| 4 | The server response held a private string. The harness kept nothing. |

## What one run does

1. The harness sends the first prompt once as a warm-up. The record keeps that trial with `warmup` set to true and leaves it out of the aggregates.
2. The harness sends each prompt `--trials` times. The default is 3.
3. Every request starts with a unique line. The server cannot reuse a cached prefix, so `cache_mode` is `cold`.
4. Token counts come only from the `usage` object that the server sends. When the server sends none, the token fields are null.
5. Every trial measures one completion. If a chunk of the response holds more than one choice, or a choice with an index other than 0, the trial fails with the error `multiple_choices`.

## Test the harness

```bash
uv run --project harness python harness/e2e/run_e2e.py
```

The test runs `measure.py` against a stub server that replays scripted streams. `harness/e2e/scenarios.py` lists the streams and the failure that each one guards against. The test writes the result to `harness/e2e-result.json`.

A record made against the stub has `synthetic` set to true. Do not copy such a record into `data/runs/`.

## Limits

- No real server has been measured with this harness yet. The three thinking formats in the scenarios follow public descriptions, not captured streams.
- The harness finds a second completion by its choice index, or by two choices in one chunk. It cannot find one that a server sends in later chunks without an index.
- The harness reads lines that end with LF or CRLF, and it stops at a complete `data: [DONE]` line. If a server sends no such line and also leaves the response body open, the trial fails with the error `timeout` once no bytes arrive for `--timeout` seconds.
- The harness measures one request at a time. It does not measure power, concurrency, or long contexts.
