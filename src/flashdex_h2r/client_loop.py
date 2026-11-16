"""The h2r-evaluation-v2 socket loop shared by the closed-loop and replay clients."""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path

from .h2r_io import client


def run(controller, socket_path: str, timeout_s: float, output: Path | None) -> dict:
    started = time.monotonic()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.settimeout(timeout_s)
        while True:
            try:
                stream.connect(socket_path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() - started >= timeout_s:
                    raise TimeoutError("Evaluation server did not start")
                time.sleep(0.2)
        hello = client.receive(stream)
        start = controller.start_request(hello)
        client.send(stream, start)
        while True:
            frames = client.receive(stream)
            if frames.get("type") == "error":
                raise RuntimeError(f"server error: {frames.get('message')}")
            command = controller.step(frames)
            if command is None:
                break
            client.send(stream, command)
    summary = {"elapsed_s": time.monotonic() - started, "start": start,
               "episodes": [{k: e.get(k) for k in ("episode_id", "seed", "reason", "tick", "detail")}
                            for e in frames["episodes"]]}
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "hello.json").write_text(json.dumps(hello, indent=1))
        (output / "summary.json").write_text(json.dumps(summary, indent=1))
        with open(output / "trace.jsonl", "w") as fh:
            for row in getattr(controller, "trace", []):
                fh.write(json.dumps(row) + "\n")
    for e in summary["episodes"]:
        print(f"episode {e['episode_id']} (seed {e['seed']}): {e['reason']} at tick {e['tick']}", flush=True)
    return summary
