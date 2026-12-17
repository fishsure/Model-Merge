"""Exercise the CLI with real tasks and a local stub. No model scores are reported."""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

import evaluate


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == "/v1/completions"
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert d["model"] == "stub" and isinstance(d["prompt"][0], int)
        text = {8192: "<answer>B</answer>", 64: "look around", 96: "look"}.get(
            d["max_tokens"], "look"
        )
        self.send_response(200)
        self.end_headers()
        self.wfile.write(
            json.dumps({"choices": [dict(text=text, finish_reason="stop")]}).encode()
        )

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    with TemporaryDirectory() as folder, HTTPServer(("127.0.0.1", 0), Handler) as http:
        Thread(target=http.serve_forever, daemon=True).start()
        os.environ.pop("VLLM_API_KEY", None)
        with patch.object(
            sys,
            "argv",
            [
                "evaluate.py",
                "--model",
                "stub",
                "--url",
                f"http://127.0.0.1:{http.server_port}/v1",
                "--out",
                folder,
                "--limit",
                "1",
                "--tokenizer",
                sys.argv[1],
            ],
        ):
            evaluate.main()
        http.shutdown()
        print("Smoke passed. Stub responses are not benchmark results.")
