"""OpenAI-compatible stub that replays scripted SSE streams on a schedule.

A scenario uses the same shape as a harness stream log: a list of [t, line],
where t is seconds from the request and line is one line of the response body.
A stream log captured from a real server can therefore replace a scenario.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STUB_HEADER = "X-Rokujo-Stub"


class StubServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, scenarios):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.scenarios = scenarios
        self.requests = []
        self.lock = threading.Lock()

    @property
    def port(self):
        return self.server_address[1]

    def start(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def requests_for(self, scenario_name):
        with self.lock:
            return [body for name, body in self.requests if name == scenario_name]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        del format, args

    def do_POST(self):
        server = self.server
        assert isinstance(server, StubServer)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        started = time.perf_counter()
        name = body["model"].removeprefix("stub/")
        scenario = server.scenarios[name]
        with server.lock:
            is_first = not any(n == name for n, _ in server.requests)
            server.requests.append((name, body))
        if is_first:
            started += scenario.get("first_request_extra_t", 0)

        try:
            if scenario["status"] != 200:
                payload = json.dumps({"error": {"message": "stub error"}}).encode()
                self.send_response(scenario["status"])
                self.send_header(STUB_HEADER, "1")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self.send_response(200)
            self.send_header(STUB_HEADER, "1")
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for t, line in scenario["events"]:
                delay = started + t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                data = (line + "\n").encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
            if scenario.get("end", "done") == "abort":
                self.close_connection = True
                return
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
