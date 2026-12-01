"""Turn the timed lines of one response into the metrics of one trial. No I/O."""

import json

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
REASONING_FIELDS = ("reasoning_content", "reasoning")

METRIC_FIELDS = (
    "finish_reason", "reasoning_format", "ttft_s", "ttfa_s", "thinking_s", "answer_s",
    "thinking_chars", "answer_chars", "answer_chars_per_s",
    "prompt_tokens", "completion_tokens", "reasoning_tokens", "decode_tokens_per_s",
)


class ThinkTagSplitter:
    """Split a content stream into thinking and answer text.

    A <think> block counts only at the very start of the content. Either tag
    can be split across deltas, so the splitter holds back text that can still
    turn into a tag. A tag that never completes is text: an unfinished <think>
    is answer text, and an unfinished </think> is thinking text.

    feed and finish return the answer text as (arrival time, text). Held text
    comes out with the time when it arrived, not the time of the delta that
    released it. The splitter only counts the thinking text.
    """

    def __init__(self):
        self.state = "start"
        self.undecided: list[tuple[float, str]] = []
        """In state "start": the deltas so far, each with its arrival time."""
        self.held = ""
        """In state "thinking": the end of the text, when it can still turn into </think>."""
        self.saw_think_tag = False
        self.thinking_chars = 0

    def feed(self, arrived: float, text: str) -> list[tuple[float, str]]:
        """Take one content delta. Return the answer text that is now decided."""
        if self.state == "start":
            self.undecided.append((arrived, text))
            stripped = "".join(part for _, part in self.undecided).lstrip()
            if stripped.startswith(THINK_OPEN):
                self.state = "thinking"
                self.saw_think_tag = True
                self.undecided = []
                text = stripped[len(THINK_OPEN):]
            elif THINK_OPEN.startswith(stripped):
                return []
            else:
                self.state = "answer"
                return self._release_undecided()
        if self.state == "thinking":
            thinking, close, text = (self.held + text).partition(THINK_CLOSE)
            if close:
                self.state = "answer"
                self.held = ""
            else:
                keep = _longest_suffix_that_starts(thinking, THINK_CLOSE)
                self.held = thinking[len(thinking) - keep:]
                thinking = thinking[:len(thinking) - keep]
            self.thinking_chars += len(thinking)
        return [(arrived, text)] if text else []

    def finish(self) -> list[tuple[float, str]]:
        """Take the end of the stream. Return the answer text that was still undecided."""
        self.thinking_chars += len(self.held)
        self.held = ""
        return self._release_undecided()

    def _release_undecided(self) -> list[tuple[float, str]]:
        released, self.undecided = self.undecided, []
        return released


def _longest_suffix_that_starts(text: str, tag: str) -> int:
    for size in range(min(len(text), len(tag) - 1), 0, -1):
        if tag.startswith(text[-size:]):
            return size
    return 0


def parse_chunk(line: str) -> dict | None:
    """Return the JSON object of an SSE data line, or None for any other line."""
    if not line.startswith("data:"):
        return None
    try:
        chunk = json.loads(line[len("data:"):].strip())
    except json.JSONDecodeError:
        return None
    return chunk if isinstance(chunk, dict) else None


def analyze(lines: list[tuple[float, str]]) -> dict:
    """Return {"error": None, <metrics>} or {"error": <reason>} for a stream that ended.

    The metrics describe one completion, so a stream that holds more than one choice is an error.
    """
    splitter = ThinkTagSplitter()
    text_times = []
    thinking_chars = 0
    answer = []
    reasoning_field = None
    finish_reason = None
    usage = None

    for arrived, line in lines:
        chunk = parse_chunk(line)
        if chunk is None:
            continue
        usage = chunk.get("usage") or usage
        choices = chunk.get("choices") or []
        # Timings and usage of a response with several completions describe no single completion.
        if len(choices) > 1 or any(choice.get("index") not in (None, 0) for choice in choices):
            return {"error": "multiple_choices"}
        for choice in choices:
            delta = choice.get("delta") or {}
            finish_reason = choice.get("finish_reason") or finish_reason
            for name in REASONING_FIELDS:
                if delta.get(name):
                    reasoning_field = reasoning_field or name
                    text_times.append(arrived)
                    thinking_chars += len(delta[name])
                    break
            if delta.get("content"):
                text_times.append(arrived)
                answer += splitter.feed(arrived, delta["content"])

    if finish_reason is None:
        return {"error": "stream_interrupted"}
    if not text_times:
        return {"error": "empty_response"}

    answer += splitter.finish()
    thinking_chars += splitter.thinking_chars
    while answer and not answer[0][1].strip():
        answer.pop(0)
    if answer:
        answer[0] = (answer[0][0], answer[0][1].lstrip())

    ttft = text_times[0]
    ttfa = answer[0][0] if answer else None
    answer_s = answer[-1][0] - ttfa if answer else None
    answer_chars = sum(len(text) for _, text in answer)
    later_chars = answer_chars - len(answer[0][1]) if answer else 0
    reasoning_format = reasoning_field or ("think_tag" if splitter.saw_think_tag else "none")
    completion_tokens = _count(usage, "completion_tokens")
    text_s = text_times[-1] - ttft

    return {
        "error": None,
        "finish_reason": finish_reason,
        "reasoning_format": reasoning_format,
        "ttft_s": _seconds(ttft),
        "ttfa_s": _seconds(ttfa),
        "thinking_s": _seconds(ttfa - ttft) if reasoning_format != "none" and ttfa is not None else None,
        "answer_s": _seconds(answer_s),
        "thinking_chars": thinking_chars,
        "answer_chars": answer_chars,
        "answer_chars_per_s": _rate(later_chars, answer_s),
        "prompt_tokens": _count(usage, "prompt_tokens"),
        "completion_tokens": completion_tokens,
        "reasoning_tokens": _count((usage or {}).get("completion_tokens_details"), "reasoning_tokens"),
        "decode_tokens_per_s": _rate(completion_tokens - 1, text_s) if completion_tokens else None,
    }


def _count(container, key) -> int | None:
    value = container.get(key) if isinstance(container, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _seconds(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _rate(amount: int, seconds: float | None) -> float | None:
    if not seconds or seconds <= 0 or amount <= 0:
        return None
    return round(amount / seconds, 3)
