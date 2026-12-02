"""Send one streamed chat request and record when each line of the response arrives."""

import http.client
import json
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

STUB_HEADER = "X-Rokujo-Stub"


@dataclass
class Capture:
    lines: list[tuple[float, str]] = field(default_factory=list)
    """(seconds since the request was sent, one line of the body)."""
    http_status: int | None = None
    error: str | None = None
    total_s: float | None = None
    from_stub: bool = False


def ends_stream(line: str) -> bool:
    """True for the SSE data line that holds only [DONE]."""
    return line.startswith("data:") and line[len("data:"):].strip() == "[DONE]"


def capture(base_url: str, body: dict, timeout: float) -> Capture:
    """timeout is the longest wait, in seconds, for the connection or for the next bytes.

    Reading stops at the [DONE] line, or at the end of the response body when the server
    sends no [DONE] line. A server can leave the body open after [DONE].
    """
    url = urlsplit(base_url)
    connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = connection_type(url.netloc, timeout=timeout)
    result = Capture()
    started = time.perf_counter()
    try:
        conn.request(
            "POST",
            url.path.rstrip("/") + "/chat/completions",
            body=json.dumps(body, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        response = conn.getresponse()
    except TimeoutError:
        result.error = "timeout"
        return result
    except (OSError, http.client.HTTPException):
        result.error = "connection_error"
        return result

    result.http_status = response.status
    result.from_stub = response.getheader(STUB_HEADER) is not None
    try:
        if response.status != 200:
            response.read()
            result.error = "http_error"
            return result
        while raw := response.readline():
            arrived = time.perf_counter() - started
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            result.lines.append((arrived, line))
            if ends_stream(line):
                break
        result.total_s = time.perf_counter() - started
    except TimeoutError:
        result.error = "timeout"
    except (OSError, http.client.HTTPException):
        result.error = "stream_interrupted"
    finally:
        conn.close()
    return result
