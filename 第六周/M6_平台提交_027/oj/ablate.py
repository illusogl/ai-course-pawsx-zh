"""本地对照实验：固定模型和最终提示词，把检索案例置空。"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run import AgentStop, ITEM_SECONDS, JUDGE, Model, json_text, read_pair


def without_cases(row, model):
    started = time.monotonic()
    usage = {"tokens_in": 0, "tokens_out": 0, "cost": 0.0, "tool_calls": 0}
    events = []
    try:
        output = model.decide("answer", JUDGE, {"examples": [], "current_text_pair": read_pair(row)},
                              started + ITEM_SECONDS, events, usage)
        status, reason = "ok", "final_label"
    except AgentStop as exc:
        output, status, reason = None, exc.status, str(exc)
    events.append({"event": "stop", "status": status, "reason": reason, "output": output})
    result = {"item_id": row["item_id"], "output": output, "status": status,
              "latency_ms": int((time.monotonic() - started) * 1000), "usage": usage}
    return result, {"item_id": row["item_id"], "events": events}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-url", default="http://127.0.0.1:8096/v1")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit 必须为正整数")
    model = Model(args.local_url, "qwen2.5-0.5b-instruct-q4_0", None, True, 0)
    rows = [json.loads(line) for line in args.input.read_bytes().splitlines() if line.strip()][:args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (args.out.open("w", encoding="utf-8") as results,
          args.out.with_suffix(".trace.jsonl").open("w", encoding="utf-8") as traces,
          ThreadPoolExecutor(max_workers=8) as pool):
        for result, trace in pool.map(lambda row: without_cases(row, model), rows):
            results.write(json_text(result) + "\n")
            results.flush()
            traces.write(json_text(trace) + "\n")
            traces.flush()


if __name__ == "__main__":
    main()
