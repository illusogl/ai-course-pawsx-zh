"""离线检查输入、分流、案例、两次请求、输出与计费记录，不需要模型服务。"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from model import decision_score, features, read_jsonl, write_json
from retrieval import CaseLibrary, signature
from run import (CORPUS, JUDGE, MARGIN, ROOT, ROUTER, WEIGHTS, file_hash,
                 json_text, valid_decision)


def check(ok, where):
    if not ok:
        raise ValueError(f"记录不一致：{where}")


def replay(row, result, trace, weights, library):
    key = row["item_id"]
    pair = row["text_pair"]
    events = trace["events"]
    end = events[-1]
    check(set(result) == {"id", "output"} and result["id"] == trace["id"] == key, key)
    check(end["event"] == "stop" and end["status"] == trace["status"]
          and end["output"] == result["output"], key)
    calls = [e for e in events if e["event"] == "model"]
    tools = [e for e in events if e["event"] == "tool"]
    usage = trace["usage"]
    check(len(tools) == usage["tool_calls"] <= 1 and len(calls) <= 4, key)
    for field, source in [("tokens_in", "prompt_tokens"), ("tokens_out", "completion_tokens")]:
        check(usage[field] == sum(e.get("usage", {}).get(source, 0) for e in calls), key)
    check(usage["cost"] == 0 and trace["latency_ms"] >= 0, key)
    if trace["status"] != "ok":
        check(trace["status"] in ("timeout", "error", "fail") and result["output"] is None, key)
        return
    check(valid_decision(result["output"], "answer"), key)
    if weights is not None:
        gate = events[0]
        score = decision_score(weights, features(pair))
        delta = score - weights["threshold"]
        direct = abs(delta) >= MARGIN
        check(gate["event"] == "gate" and math.isclose(gate["score"], score, abs_tol=1e-10)
              and gate["threshold"] == weights["threshold"] and gate["margin"] == MARGIN
              and gate["direct"] == direct, key)
        if direct:
            check(len(events) == 2 and end["reason"] == "direct_label"
                  and result["output"]["label"] == int(delta >= 0), key)
            return
    else:
        check(not any(e["event"] == "gate" for e in events), key)
    check(len(tools) == 1 and end["reason"] == "agent_label", key)
    tool = tools[0]
    mode = tool["arguments"]["mode"]
    cases = library.retrieve_similar(key, pair, mode)
    check(tool["result"] == cases and tool["name"] == "retrieve_similar" and len(cases) == 2, key)
    examples = [{"text_pair": c["text_pair"], "label": c["label"]} for c in cases]
    pivot = events.index(tool)
    for step, prompt, body, decision, block in [
        ("plan", ROUTER, {"text_pair": pair}, {"tool": tool["name"], "mode": mode},
         events[int(weights is not None):pivot]),
        ("answer", JUDGE, {"examples": examples, "current_text_pair": pair},
         result["output"], events[pivot+1:-1]),
    ]:
        expected = [{"role": "system", "content": prompt}, {"role": "user", "content": json_text(body)}]
        check(1 <= len(block) <= 2, key)
        for attempt, event in enumerate(block, 1):
            check(event["step"] == step and event["messages"] == expected and event["attempt"] == attempt, key)
        last = block[-1]
        check(last["status"] == "ok" and last["decision"] == json.loads(last["content"]) == decision, key)


def verify(folder, test_input=None):
    library = CaseLibrary(CORPUS)
    weights = json.loads(WEIGHTS.read_bytes())
    dev = ROOT / "data/eval100.jsonl"
    sentences = {s for row in read_jsonl(dev) for s in signature(row["text_pair"])}
    check(all(sentences.isdisjoint(signature(row["text_pair"])) for row in read_jsonl(CORPUS)), "句子重叠")
    files = [(f"{mode}.{r}", dev, 100) for mode in ("off", "on") for r in range(1, 4)]
    if test_input:
        files.append(("test400", test_input, 400))
    report = {}
    for name, path, n in files:
        meta = json.loads((folder / f"{name}.run.json").read_bytes())
        active = not name.startswith("off.")
        check(meta["backend"] == "llama.cpp" and meta["input_sha256"] == file_hash(path)
              and meta["corpus_sha256"] == file_hash(CORPUS)
              and meta["weights_sha256"] == (file_hash(WEIGHTS) if active else None), name)
        check(meta["variant"] == ("on" if active else "off") and meta["local_seed"] == 0
              and meta["temperature"] == 0 and meta["workers"] == 8, name)
        for file, sha in meta["code_sha256"].items():
            check(file_hash(ROOT / "oj" / file) == sha, file)
        rows = read_jsonl(path)[:n]
        results = read_jsonl(folder / f"{name}.jsonl")
        traces = read_jsonl(folder / f"{name}.trace.jsonl")
        check(len({r["item_id"] for r in rows}) == meta["item_count"] == len(traces) == len(results) == n, name)
        for row, result, trace in zip(rows, results, traces):
            replay(row, result, trace, weights if active else None, library)
        statuses = Counter(t["status"] for t in traces)
        check(statuses == meta["statuses"], name)
        report[name] = {"rows": n, "statuses": statuses, "tool_calls": sum(t["usage"]["tool_calls"] for t in traces)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--test-input", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    report = verify(args.runs, args.test_input)
    if args.save:
        write_json(args.save, report)
    print(json.dumps(report, indent=2))
