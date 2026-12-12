"""Stdio JSON worker. Started only by LocalProcessTransport."""

from __future__ import annotations

import json
import sys

from ultra_manager.distributed.agent import NodeAgent
from ultra_manager.distributed.protocol import DistributedProtocolError, decode_message, encode_message


def main() -> int:
    agent = NodeAgent("process-worker")
    agent.ready()
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            message = decode_message(text.encode("utf-8"))
        except DistributedProtocolError as exc:
            sys.stdout.write(json.dumps({"version": 1, "error": str(exc)}) + "\n")
            sys.stdout.flush()
            continue
        if message["kind"] == "stop":
            agent.stop()
            reply = encode_message("result", agent.node_id, message["sender"], {"stopped": True})
            sys.stdout.write(reply.decode("utf-8") + "\n")
            sys.stdout.flush()
            return 0
        try:
            body = agent.handle(message)
            reply = encode_message("result", agent.node_id, message["sender"], body)
        except (RuntimeError, DistributedProtocolError) as exc:
            reply = encode_message(
                "error",
                agent.node_id,
                message["sender"],
                {"error": str(exc), "task_id": message["payload"].get("task_id"), "started": False},
            )
        sys.stdout.write(reply.decode("utf-8") + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
