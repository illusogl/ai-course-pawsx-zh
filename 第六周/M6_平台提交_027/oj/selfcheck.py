"""用原输入、案例库和逐题 JSONL 回放检索与终止状态。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from run import CORPUS, CaseLibrary, read_pair, valid_decision


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check(input_path, result_path):
    meta = json.loads(result_path.with_suffix(".run.json").read_text(encoding="utf-8"))
    require(meta["input_sha256"] == hashlib.sha256(input_path.read_bytes()).hexdigest(), "输入哈希不匹配")
    require(meta["corpus_sha256"] == hashlib.sha256(CORPUS.read_bytes()).hexdigest(), "案例库哈希不匹配")
    source = read_rows(input_path)[:meta["limit"]]
    results = read_rows(result_path)
    traces = read_rows(result_path.with_suffix(".trace.jsonl"))
    library = CaseLibrary(CORPUS)
    ids = [row.get("item_id", row.get("id")) for row in source]
    require(len(ids) == len(set(ids)) == meta["item_count"], "输入题号重复或数量不符")
    require(ids == [row["item_id"] for row in results] == [row["item_id"] for row in traces], "顺序或覆盖率异常")
    modes = Counter()
    labels = Counter()
    model_requests = 0
    tool_calls = 0
    for item, result, trace in zip(source, results, traces):
        item_id = result["item_id"]
        events = trace["events"]
        stop = events[-1]
        tools = [event for event in events if event["event"] == "tool"]
        models = [event for event in events if event["event"] == "model"]
        model_requests += len(models)
        tool_calls += len(tools)
        require(set(result) == {"item_id", "output", "status", "latency_ms", "usage"}, f"{item_id} 结果协议不符")
        require(set(result["usage"]) == {"tokens_in", "tokens_out", "cost", "tool_calls"}, f"{item_id} 用量协议不符")
        require(len(tools) == result["usage"]["tool_calls"] <= 1, f"{item_id} 工具次数异常")
        require(stop["event"] == "stop" and stop["reason"], f"{item_id} 缺终止原因")
        require((stop["status"], stop["output"]) == (result["status"], result["output"]), f"{item_id} 终止状态不符")
        for step in ("plan", "answer"):
            attempts = [model["attempt"] for model in models if model["step"] == step]
            require(attempts in ([], [1], [1, 2]), f"{item_id} 的 {step} 尝试次数异常")
        for key, provider_key in (("tokens_in", "prompt_tokens"), ("tokens_out", "completion_tokens"), ("cost", "cost")):
            actual = sum(model.get("usage", {}).get(provider_key) or 0 for model in models)
            require(actual == result["usage"][key], f"{item_id} 的 {key} 用量不符")
        if result["status"] != "ok":
            require(result["status"] in ("error", "fail", "timeout") and result["output"] is None,
                    f"{item_id} 失败状态不符")
            continue
        labels[result["output"]["label"]] += 1
        require(len(tools) == 1 and tools[0]["name"] == "retrieve_similar", f"{item_id} 缺一次真实工具调用")
        tool = tools[0]
        mode = tool["arguments"]["mode"]
        modes[mode] += 1
        tool_offset = events.index(tool)
        plan, answer = events[tool_offset - 1], events[-2]
        require(plan.get("step") == "plan" and plan["decision"] == {"tool": tool["name"], "mode": mode},
                f"{item_id} 工具参数和模型决策不符")
        require(answer.get("step") == "answer" and tool_offset < len(events) - 2
                and valid_decision(answer.get("decision"), "answer") and answer["decision"] == result["output"],
                f"{item_id} 模型未在取得工具结果后输出标签")
        pair = read_pair(item)
        require(tool["status"] == "ok" and tool["result"] == library.retrieve_similar(item_id, pair, mode),
                f"{item_id} 无法重现检索结果")
        evidence = [{"text_pair": case["text_pair"], "label": case["label"]} for case in tool["result"]]
        require(json.loads(plan["messages"][1]["content"]) == {"text_pair": pair}, f"{item_id} 初次请求包含额外字段")
        require(json.loads(answer["messages"][1]["content"]) == {"examples": evidence, "current_text_pair": pair},
                f"{item_id} 最终请求与工具返回不一致")
    statuses = Counter(row["status"] for row in results)
    require(statuses == meta["statuses"], "汇总状态与运行记录不符")
    return {"rows": len(ids), "statuses": dict(statuses), "labels": dict(labels),
            "model_requests": model_requests, "tool_calls": tool_calls, "retrieval_modes": dict(modes)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.input, args.results), ensure_ascii=False))
