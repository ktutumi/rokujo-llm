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
    turn into a tag.
    """

    def __init__(self):
        self.state = "start"
        self.held = ""
        self.saw_think_tag = False

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.held += text
        out = []
        if self.state == "start":
            stripped = self.held.lstrip()
            if stripped.startswith(THINK_OPEN):
                self.state = "thinking"
                self.saw_think_tag = True
                self.held = stripped[len(THINK_OPEN):]
            elif THINK_OPEN.startswith(stripped):
                return out
            else:
                self.state = "answer"
        if self.state == "thinking":
            before, close, after = self.held.partition(THINK_CLOSE)
            if close:
                self.state = "answer"
                self.held = after
                if before:
                    out.append(("thinking", before))
            else:
                keep = _longest_suffix_that_starts(self.held, THINK_CLOSE)
                emit = self.held[:len(self.held) - keep]
                self.held = self.held[len(self.held) - keep:]
                if emit:
                    out.append(("thinking", emit))
                return out
        if self.held:
            out.append(("answer", self.held))
            self.held = ""
        return out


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
    """Return {"error": None, <metrics>} or {"error": <reason>} for a stream that ended."""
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
        for choice in chunk.get("choices") or []:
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
                for channel, text in splitter.feed(delta["content"]):
                    if channel == "thinking":
                        thinking_chars += len(text)
                    else:
                        answer.append((arrived, text))

    if finish_reason is None:
        return {"error": "stream_interrupted"}
    if not text_times:
        return {"error": "empty_response"}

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
