"""Scripted streams for the E2E test.

Each scenario is one way that a real server can make the harness report a
wrong number. The expected values in run_e2e.py are written by hand from the
times and texts below.
"""

import json
from pathlib import Path


def data(t, delta=None, finish=None, usage=None, prefix="data: ", model=None, index: int | None = 0):
    """One SSE data event at time t, followed by the blank line that ends it.

    With index None, the choice has no index.
    """
    chunk = {"id": "stub", "object": "chat.completion.chunk", "choices": []}
    if delta is not None or finish is not None:
        choice = {"delta": delta or {}, "finish_reason": finish}
        chunk["choices"] = [choice if index is None else {"index": index, **choice}]
    if usage is not None:
        chunk["usage"] = usage
    if model is not None:
        chunk["model"] = model
    return [[t, prefix + json.dumps(chunk, ensure_ascii=False)], [t, ""]]


def two_choices(t, first, second, finish=None):
    """One SSE data event at time t that holds two choices without an index."""
    choices = [{"delta": delta, "finish_reason": finish} for delta in (first, second)]
    chunk = {"id": "stub", "object": "chat.completion.chunk", "choices": choices}
    return [[t, "data: " + json.dumps(chunk, ensure_ascii=False)], [t, ""]]


def done(t):
    return [[t, "data: [DONE]"], [t, ""]]


def stream(*parts, **options):
    return {"status": 200, "events": [line for part in parts for line in part], **options}


ROLE = {"role": "assistant", "content": ""}
LOCAL_MODEL_PATH = f"{Path.home()}/models/example.gguf"
USAGE_4 = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}

PLAIN_EVENTS = (
    data(0.05, ROLE),
    data(0.15, {"content": "こん"}),
    data(0.20, {"content": "にちは"}),
    data(0.25, {"content": "。"}),
    data(0.27, finish="stop"),
)

SCENARIOS = {
    # Baseline. The first delta carries only the role and must not count as the first token.
    # The usage chunk has an empty choices list.
    "plain": stream(*PLAIN_EVENTS, data(0.28, usage=USAGE_4), done(0.29)),

    # Thinking in delta.reasoning_content. Time to first token and time to first answer differ.
    "reasoning_content": stream(
        data(0.05, ROLE),
        data(0.10, {"reasoning_content": "考え"}),
        data(0.15, {"reasoning_content": "中"}),
        data(0.25, {"content": "答え"}),
        data(0.35, {"content": "です"}),
        data(0.36, finish="stop"),
        data(0.37, usage={
            "prompt_tokens": 10, "completion_tokens": 6,
            "completion_tokens_details": {"reasoning_tokens": 3},
        }),
        done(0.38),
    ),

    # Thinking in delta.reasoning, the other field name in use.
    "reasoning": stream(
        data(0.05, ROLE),
        data(0.10, {"reasoning": "考え"}),
        data(0.15, {"reasoning": "中"}),
        data(0.25, {"content": "答え"}),
        data(0.35, {"content": "です"}),
        data(0.36, finish="stop"),
        data(0.37, usage={"prompt_tokens": 10, "completion_tokens": 6}),
        done(0.38),
    ),

    # Thinking inside <think> tags in the content, with both tags split across deltas.
    "think_tag_split": stream(
        data(0.05, ROLE),
        data(0.10, {"content": "<thi"}),
        data(0.12, {"content": "nk>考え"}),
        data(0.18, {"content": "中</th"}),
        data(0.22, {"content": "ink>\n\n"}),
        data(0.30, {"content": "答え"}),
        data(0.40, {"content": "です"}),
        data(0.41, finish="stop"),
        data(0.42, usage={"prompt_tokens": 10, "completion_tokens": 8}),
        done(0.43),
    ),

    # The answer starts with "<", which can still turn into <think>, so the harness holds it back.
    # The held text must keep the time when it arrived. With the time of the next delta, the
    # first answer comes out 0.2 s late and the character rate nearly doubles.
    "answer_starts_like_think_tag": stream(
        data(0.05, ROLE),
        data(0.10, {"content": "<"}),
        data(0.30, {"content": "div>"}),
        data(0.40, {"content": "</div>"}),
        data(0.41, finish="stop"),
        done(0.42),
    ),

    # The response is cut off while the content can still turn into <think>. A tag that never
    # completed is answer text. If the harness drops the held text, the trial reports no answer.
    # If it gives the last held delta the time of the finish chunk, the character rate falls to
    # a third. If it counts the held newline as answer text, the first answer comes out 0.1 s early.
    "cut_off_before_think_tag": stream(
        data(0.05, ROLE),
        data(0.10, {"content": "\n"}),
        data(0.20, {"content": "<"}),
        data(0.30, {"content": "thi"}),
        data(0.50, finish="length"),
        done(0.51),
    ),

    # The response is cut off inside the thinking, in the middle of </think>. The held "</thi"
    # is thinking text. If the harness drops it, thinking_chars comes out 5 too low.
    "cut_off_in_close_tag": stream(
        data(0.05, ROLE),
        data(0.10, {"content": "<think>考え"}),
        data(0.20, {"content": "中</thi"}),
        data(0.21, finish="length"),
        done(0.22),
    ),

    # The server sends [DONE] and leaves the response body open. It sends no blank line after
    # [DONE]. The harness must stop at [DONE]. If it waits for the end of the body, total_s comes
    # out 1.2 s too long, and a short timeout turns the finished trial into a failure.
    "body_open_after_done": stream(
        *PLAIN_EVENTS, data(0.28, usage=USAGE_4), [[0.29, "data: [DONE]"]], end_t=1.5
    ),

    # Only a whole line "data:" plus "[DONE]" ends the stream. An answer that holds the marker
    # and a comment that holds it do not. The marker has no space after "data:" here. If the
    # harness stops at the answer, the trial has no finish reason. If it misses the marker,
    # total_s comes out 1.2 s too long.
    "answer_holds_done_marker": stream(
        data(0.05, ROLE),
        [[0.10, ": [DONE]"], [0.10, ""]],
        data(0.15, {"content": "data: [DONE]"}),
        data(0.20, {"content": " は終端です"}),
        data(0.27, finish="stop"),
        data(0.28, usage=USAGE_4),
        [[0.29, "data:[DONE]"]],
        end_t=1.5,
    ),

    # The server sends no usage. Token counts must be null, not a count of SSE events.
    "no_usage": stream(*PLAIN_EVENTS, done(0.29)),

    # Keep-alive comments, an event field, "data:" without a space, choices without an index,
    # and no [DONE] line. A choice without an index is still the one completion of the response.
    "sse_quirks": stream(
        [[0.01, ": keep-alive"], [0.01, ""]],
        [[0.05, "event: message"]],
        data(0.05, ROLE, prefix="data:"),
        data(0.15, {"content": "こん"}, prefix="data:"),
        [[0.17, ": keep-alive"], [0.17, ""]],
        data(0.20, {"content": "にちは"}, index=None),
        data(0.25, {"content": "。"}, index=None),
        data(0.27, finish="stop", index=None),
        data(0.28, usage=USAGE_4),
    ),

    # The server rejects the request.
    "http_500": {"status": 500, "events": []},

    # The connection drops in the middle of the answer.
    "abort_mid_stream": stream(
        data(0.05, ROLE),
        data(0.15, {"content": "こん"}),
        end="abort",
    ),

    # The stream ends cleanly but no finish_reason arrives.
    "no_finish_reason": stream(
        data(0.05, ROLE),
        data(0.15, {"content": "こん"}),
        data(0.20, {"content": "にちは"}),
    ),

    # The whole answer arrives in one delta. No rate can be computed.
    "single_delta": stream(
        data(0.05, ROLE),
        data(0.15, {"content": "はい"}),
        data(0.16, finish="stop"),
        data(0.17, usage={"prompt_tokens": 12, "completion_tokens": 1}),
        done(0.18),
    ),

    # The server stops sending in the middle of the answer.
    "stall": stream(
        data(0.05, ROLE),
        data(0.10, {"content": "こん"}),
        data(3.00, {"content": "にちは"}),
        data(3.01, finish="stop"),
        done(3.02),
    ),

    # The server finishes without any text.
    "empty": stream(data(0.05, ROLE), data(0.10, finish="stop"), done(0.11)),

    # The server sends two completions, as it does for "n": 2. If the harness mixes the choices,
    # "Hello" of choice 1 counts as thinking of choice 0, and the usage covers both completions.
    "two_choices": stream(
        data(0.05, ROLE),
        data(0.10, {"content": "<think>考え"}),
        data(0.12, {"content": "Hello"}, index=1),
        data(0.20, {"content": "</think>答え"}),
        data(0.22, {"content": " world"}, index=1),
        data(0.25, finish="stop"),
        data(0.26, finish="stop", index=1),
        data(0.27, usage={"prompt_tokens": 12, "completion_tokens": 9}),
        done(0.28),
    ),

    # The server sends two completions in every chunk and gives the choices no index.
    "two_choices_in_one_chunk": stream(
        two_choices(0.05, ROLE, ROLE),
        two_choices(0.10, {"content": "こん"}, {"content": "Hel"}),
        two_choices(0.20, {"content": "にちは"}, {"content": "lo"}),
        two_choices(0.21, {}, {}, finish="stop"),
        done(0.22),
    ),

    # The server names the model by its local path in every chunk. The log must not keep that path.
    "echo_model_path": stream(
        data(0.05, ROLE, model=LOCAL_MODEL_PATH),
        data(0.15, {"content": "こん"}, model=LOCAL_MODEL_PATH),
        data(0.20, {"content": "にちは"}, model=LOCAL_MODEL_PATH),
        data(0.22, finish="stop", model=LOCAL_MODEL_PATH),
        done(0.23),
    ),

    # The model writes an address in its answer. Generated text is not a leak.
    "answer_mentions_localhost": stream(
        data(0.05, ROLE),
        data(0.15, {"content": "http://127.0.0.1"}),
        data(0.20, {"content": ":8000 で待ち受けます"}),
        data(0.22, finish="stop"),
        done(0.23),
    ),

    # The first request is slow, as when a model loads. It must stay out of the aggregates.
    "slow_first": stream(
        *PLAIN_EVENTS, data(0.28, usage=USAGE_4), done(0.29), first_request_extra_t=0.5
    ),
}
