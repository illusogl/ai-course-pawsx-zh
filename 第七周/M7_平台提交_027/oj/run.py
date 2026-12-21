"""M7 程序轨。默认启用提前作答，--ablation 关闭这一项改进。"""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from model import decision_score, features
from retrieval import CaseLibrary


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/cases.jsonl"
WEIGHTS = ROOT / "models/trad.json"
MARGIN = 0.50
ITEM_SECONDS = 24
REQUEST_SECONDS = 10
ATTEMPTS_PER_STEP = 2
TOKEN_LIMITS = {"plan": 32, "answer": 24}
RESPONSE_BYTES = 32768
ROUTER = (
    '为中文句对选择案例检索方式。句中人名、地点或术语集中时选 topic，'
    '两句词语高度重合且疑似语序或关系变化时选 structure。'
    '只输出 JSON，例如 {"tool":"retrieve_similar","mode":"topic"}。'
)
JUDGE = (
    '判断当前两句中文陈述是否表达同一事实。主体、对象、方向、时间地点、'
    '数量或肯否任一关键事实变化，判 0。仅语序调整或换词且事实保持，判 1。'
    '检索案例展示判断方式，判定仍以当前句对的事实为准。'
    '只输出 JSON，例如 {"label":1}。'
)
SCHEMAS = {
    "plan": {"tool": {"type": "string", "enum": ["retrieve_similar"]},
             "mode": {"type": "string", "enum": ["topic", "structure"]}},
    "answer": {"label": {"type": "integer", "enum": [0, 1]}},
}


class AgentStop(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def seconds_left(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise AgentStop("timeout", "item_deadline")
    return remaining


def read_pair(row):
    pair = row.get("text_pair")
    if pair is None and isinstance(row.get("input"), dict):
        pair = row["input"].get("text_pair")
    if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(s, str) and s.strip() for s in pair):
        raise AgentStop("error", "invalid_text_pair")
    return pair


def valid_decision(value, step):
    if not isinstance(value, dict) or set(value) != set(SCHEMAS[step]):
        return False
    if step == "plan":
        return value["tool"] == "retrieve_similar" and value["mode"] in ("topic", "structure")
    return type(value["label"]) is int and value["label"] in (0, 1)


class Model:
    def __init__(self, base_url, name, key, local, seed):
        base_url = base_url.rstrip("/")
        self.url = base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"
        self.name = name
        self.local = local
        self.seed = seed
        self.headers = {"Content-Type": "application/json"}
        if key:
            self.headers["Authorization"] = "Bearer " + key

    def request(self, messages, step, timeout):
        payload = {
            "model": self.name, "messages": messages, "temperature": 0,
            "max_tokens": TOKEN_LIMITS[step], "stream": False,
            "response_format": {"type": "json_object"},
        }
        if self.local:
            properties = SCHEMAS[step]
            payload["response_format"] = {
                "type": "json_schema", "json_schema": {
                    "name": step, "schema": {"type": "object", "properties": properties,
                                             "required": list(properties), "additionalProperties": False},
                },
            }
            payload["seed"] = self.seed
        elif self.name.startswith("deepseek-"):
            payload["thinking"] = {"type": "disabled"}
        request = Request(self.url, data=json_text(payload).encode("utf-8"), headers=self.headers)
        with urlopen(request, timeout=timeout) as response:
            body = response.read(RESPONSE_BYTES + 1)
        if len(body) > RESPONSE_BYTES:
            raise ValueError("model_response_too_large")
        return json.loads(body)

    def decide(self, step, prompt, data, deadline, events, usage):
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": json_text(data)}]
        for attempt in range(1, ATTEMPTS_PER_STEP + 1):
            timeout = min(REQUEST_SECONDS, seconds_left(deadline))
            started = time.monotonic()
            event = {"event": "model", "step": step, "attempt": attempt, "messages": messages}
            events.append(event)
            try:
                response = self.request(messages, step, timeout)
                raw_usage = response.get("usage") or {}
                event.update(model=response.get("model"), usage=raw_usage)
                usage["tokens_in"] += raw_usage.get("prompt_tokens") or 0
                usage["tokens_out"] += raw_usage.get("completion_tokens") or 0
                if raw_usage.get("cost") is None and not self.local:
                    usage["cost"] = None
                elif usage["cost"] is not None:
                    usage["cost"] += raw_usage.get("cost") or 0
                choice = response["choices"][0]
                content = choice["message"]["content"]
                event.update(content=content, finish_reason=choice.get("finish_reason"))
                value = json.loads(content)
                if not valid_decision(value, step):
                    raise ValueError("invalid_model_decision")
                seconds_left(deadline)
                event.update(status="ok", decision=value)
                return value
            except HTTPError as exc:
                event["http_status"] = exc.code
                exc.close()
                if exc.code not in (429, 500, 502, 503, 504):
                    event["status"] = "error"
                    raise AgentStop("error", f"{step}_http_{exc.code}") from exc
                status, reason = "error", f"http_{exc.code}"
            except (OSError, HTTPException) as exc:
                is_timeout = isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)
                status, reason = ("timeout", "request_timeout") if is_timeout else ("error", "connection_error")
            except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                status, reason = "fail", "invalid_model_response"
            except AgentStop as exc:
                event.update(status=exc.status, reason=str(exc))
                raise
            finally:
                event["latency_ms"] = int((time.monotonic() - started) * 1000)
            event.update(status=status, reason=reason)
        raise AgentStop(status, f"{step}_{reason}")


def run_item(row, model, library, weights):
    started = time.monotonic()
    deadline = started + ITEM_SECONDS
    item_id = row.get("id", row.get("item_id"))
    events = []
    usage = {"tokens_in": 0, "tokens_out": 0, "cost": 0.0, "tool_calls": 0}
    output = None
    try:
        pair = read_pair(row)
        if weights is not None:
            score = decision_score(weights, features(pair))
            distance = score - weights["threshold"]
            direct = abs(distance) >= MARGIN
            events.append({"event": "gate", "score": score, "threshold": weights["threshold"],
                           "margin": MARGIN, "direct": direct})
            if direct:
                output = {"label": int(distance >= 0)}
        if output is None:
            output = ask_agent(item_id, pair, model, library, deadline, events, usage)
            reason = "agent_label"
        else:
            reason = "direct_label"
        seconds_left(deadline)
        status = "ok"
    except AgentStop as exc:
        output, status, reason = None, exc.status, str(exc)
    elapsed = int((time.monotonic() - started) * 1000)
    if not model.local and any(e["event"] == "model" and "usage" not in e for e in events):
        usage["cost"] = None
    result = {"id": item_id, "output": output}
    events.append({"event": "stop", "status": status, "reason": reason, "output": output})
    return result, {"id": item_id, "status": status, "latency_ms": elapsed, "usage": usage, "events": events}


def ask_agent(item_id, pair, model, library, deadline, events, usage):
    plan = model.decide("plan", ROUTER, {"text_pair": pair}, deadline, events, usage)
    seconds_left(deadline)
    tool = {"event": "tool", "name": plan["tool"], "arguments": {"mode": plan["mode"]}}
    events.append(tool)
    usage["tool_calls"] += 1
    tool_started = time.monotonic()
    try:
        cases = library.retrieve_similar(item_id, pair, plan["mode"])
        if len(cases) != 2:
            raise ValueError("both_labels_required")
    except (ValueError, KeyError) as exc:
        tool.update(status="error", reason=str(exc))
        raise AgentStop("error", "retrieval_failed") from exc
    finally:
        tool["latency_ms"] = int((time.monotonic() - tool_started) * 1000)
    tool.update(status="ok", result=cases)
    evidence = [{"text_pair": case["text_pair"], "label": case["label"]} for case in cases]
    return model.decide("answer", JUDGE, {"examples": evidence, "current_text_pair": pair},
                        deadline, events, usage)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    timestamp = datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["agent"], default="agent")
    parser.add_argument("--split", default="test")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", "--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ablation", action="store_true", help="关闭提前作答，所有题都走检索分支")
    parser.add_argument("--local-url", help="本机 llama.cpp 的 /v1 地址")
    parser.add_argument("--local-model", default="qwen2.5-0.5b-instruct-q4_0")
    parser.add_argument("--limit", type=int, help="本地只检查输入前 N 行")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正整数")
    base = args.local_url or os.environ.get("OJ_LLM_BASE_URL")
    name = args.local_model if args.local_url else os.environ.get("OJ_LLM_MODEL", "deepseek-flash")
    if not base:
        parser.error("需要 OJ_LLM_BASE_URL，或使用 --local-url 指向本机模型")
    model = Model(base, name, None if args.local_url else os.environ.get("OJ_LLM_API_KEY"),
                  bool(args.local_url), args.seed)
    contents = args.input.read_bytes()
    rows = [json.loads(line) for line in contents.decode("utf-8-sig").splitlines() if line.strip()][:args.limit]
    ids = [row.get("id", row.get("item_id")) for row in rows]
    if not all(type(i) in (str, int) and i != "" for i in ids) or len(ids) != len(set(ids)):
        parser.error("每条输入都必须有唯一的 id 或 item_id")
    library = CaseLibrary(CORPUS)
    weights = None if args.ablation else json.loads(WEIGHTS.read_bytes())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    traces_path = args.out.with_suffix(".trace.jsonl")
    meta_path = args.out.with_suffix(".run.json")
    if len({path.resolve() for path in (args.input, args.out, traces_path, meta_path)}) != 4:
        parser.error("输出应使用独立的 .jsonl 路径")
    counts = Counter()
    with (args.out.open("w", encoding="utf-8") as results,
          traces_path.open("w", encoding="utf-8") as traces,
          ThreadPoolExecutor(max_workers=args.workers) as pool):
        for result, trace in pool.map(lambda row: run_item(row, model, library, weights), rows):
            results.write(json_text(result) + "\n")
            results.flush()
            traces.write(json_text(trace) + "\n")
            traces.flush()
            counts[trace["status"]] += 1
    meta = {
        "started_at": timestamp, "wall_seconds": round(time.monotonic() - started, 3),
        "variant": "off" if args.ablation else "on", "margin": None if args.ablation else MARGIN,
        "weights_sha256": None if args.ablation else file_hash(WEIGHTS),
        "code_sha256": {f: file_hash(ROOT / "oj" / f) for f in ("run.py", "model.py", "retrieval.py")},
        "split": args.split, "item_count": len(rows), "limit": args.limit,
        "input_file": args.input.name, "input_sha256": hashlib.sha256(contents).hexdigest(),
        "corpus_sha256": file_hash(CORPUS),
        "model": name, "backend": "llama.cpp" if args.local_url else "course_gateway",
        "local_seed": args.seed if args.local_url else None,
        "workers": args.workers, "temperature": 0, "item_seconds": ITEM_SECONDS,
        "request_seconds": REQUEST_SECONDS, "attempts_per_step": ATTEMPTS_PER_STEP,
        "max_tools_per_item": 1, "max_output_tokens": TOKEN_LIMITS, "statuses": dict(counts),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{args.split}: {len(rows)} rows, {dict(counts)}")


if __name__ == "__main__":
    main()
