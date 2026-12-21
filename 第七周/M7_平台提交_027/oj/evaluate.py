"""离线复算三轮消融。抽样单位为题号，同一题的重复测量不增加样本量。"""
import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from model import classify, features, read_jsonl, write_json
from run import ROOT, WEIGHTS, json_text, valid_decision


def align(ids, rows, traces):
    """严格接受整数标签。按完整题单对齐，缺行、重复、超时和非法输出都记错。"""
    outputs = {r["id"]: r.get("output") for r in rows}
    statuses = {t["id"]: t["status"] for t in traces}
    counts = Counter(r["id"] for r in rows)
    trace_counts = Counter(t["id"] for t in traces)
    return [outputs[k]["label"] if counts[k] == trace_counts[k] == 1 and statuses[k] == "ok"
            and valid_decision(outputs[k], "answer") else None for k in ids]


def interval(values):
    # 与课程 eval_split.py 一致，按题有放回抽 1000 次，取 2.5% 和 97.5% 分位点。
    rng = random.Random(0)
    n = len(values)
    estimates = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(1000))
    return [round(estimates[25], 6), round(estimates[974], 6)]


def score(gold, preds):
    pairs = Counter(zip(gold, preds, strict=True))
    correct = [int(g == p) for g, p in zip(gold, preds)]
    f1 = [2 * pairs[k, k] / max(1, gold.count(k) + preds.count(k)) for k in (0, 1)]
    return {"correct": sum(correct), "total": len(gold), "wrong_including_failures": len(gold) - sum(correct),
            "accuracy": statistics.mean(correct), "accuracy_ci95": interval(correct),
            "macro_f1": round(statistics.mean(f1), 6), "false_positive": pairs[0, 1],
            "false_negative": pairs[1, 0], "invalid": preds.count(None)}


def compare(gold, before, after):
    delta = [int(b == g) - int(a == g) for g, a, b in zip(gold, before, after, strict=True)]
    return {"fixed": delta.count(1), "regressed": delta.count(-1),
            "delta_accuracy": statistics.mean(delta), "paired_ci95": interval(delta)}


def load_run(folder, name, ids=None):
    meta = json.loads((folder / f"{name}.run.json").read_bytes())
    rows = read_jsonl(folder / f"{name}.jsonl")
    traces = read_jsonl(folder / f"{name}.trace.jsonl")
    # 无标签切片只统计格式。题号顺序由 selfcheck 对照原始输入逐条核验。
    if ids is None:
        ids = [t["id"] for t in traces]
    preds = align(ids, rows, traces)
    events = [e for t in traces for e in t["events"]]
    calls = [e for e in events if e["event"] == "model"]
    costs = [t["usage"]["cost"] for t in traces]
    counts = Counter(t["status"] for t in traces)
    stats = {
        "input_count": meta["item_count"], "output_rows": len(rows), "valid": len(ids) - preds.count(None),
        "statuses": dict(counts), "timeouts": counts["timeout"], "errors": counts["error"] + counts["fail"],
        "direct": sum(t["events"][-1]["reason"] == "direct_label" for t in traces),
        "local_scores": sum(e["event"] == "gate" for e in events),
        "model_requests": len(calls), "retries": sum(e["attempt"] > 1 for e in calls),
        "request_timeouts": sum(e["status"] == "timeout" for e in calls),
        "tool_calls": sum(e["event"] == "tool" for e in events),
        "tokens_in": sum(t["usage"]["tokens_in"] for t in traces),
        "tokens_out": sum(t["usage"]["tokens_out"] for t in traces),
        "api_cost_cny": sum(costs) if None not in costs else None,
        "wall_seconds": meta["wall_seconds"],
    }
    return stats, preds


def stability(runs, labels):
    acc = [r["accuracy"] for r in runs]
    return {"mean_accuracy": statistics.mean(acc), "sample_sd": round(statistics.stdev(acc), 8),
            "range": [min(acc), max(acc)],
            "same_valid_label_all_rounds": sum(None not in p and len(set(p)) == 1 for p in zip(*labels)),
            "total_model_requests": sum(r["model_requests"] for r in runs),
            "total_tool_calls": sum(r["tool_calls"] for r in runs),
            "total_api_cost_cny": (sum(r["api_cost_cny"] for r in runs)
                                   if all(r["api_cost_cny"] is not None for r in runs) else None)}


def evaluate(folder):
    data = read_jsonl(ROOT / "data/eval100.jsonl")
    ids = [r["item_id"] for r in data]
    gold = [r["target"]["label"] for r in data]
    weights = json.loads(WEIGHTS.read_bytes())
    trad = [classify(weights, features(r["text_pair"])) for r in data]
    summary = {"sample": dict(Counter(gold)), "m4_only": score(gold, trad),
               "bootstrap": {"unit": "item_id", "seed": 0, "resamples": 1000, "confidence": 0.95}}
    predictions = {"off": [], "on": []}
    for mode in predictions:
        runs = []
        for i in range(1, 4):
            stats, labels = load_run(folder, f"{mode}.{i}", ids)
            runs.append({"round": i, **score(gold, labels), **stats})
            predictions[mode].append(labels)
        summary[mode] = {"runs": runs, "stability": stability(runs, predictions[mode])}
    off, on = predictions["off"], predictions["on"]
    summary["on_minus_off"] = [compare(gold, a, b) for a, b in zip(off, on)]
    by_item = [statistics.mean(int(b[i] == g) - int(a[i] == g) for a, b in zip(off, on))
               for i, g in enumerate(gold)]
    summary["mean_on_minus_off"] = {"delta_accuracy": round(statistics.mean(by_item), 6),
                                    "paired_ci95": interval(by_item)}
    summary["on_minus_m4"] = [compare(gold, trad, p) for p in on]
    summary["first10"] = [{"round": i, "off": score(gold[:10], a[:10]), "on": score(gold[:10], b[:10]),
                           "paired": compare(gold[:10], a[:10], b[:10])}
                          for i, (a, b) in enumerate(zip(off, on), 1)]
    routes = {t["id"]: t["events"][-1]["reason"] for t in read_jsonl(folder / "on.1.trace.jsonl")}
    summary["routes_round1"] = {}
    for route in sorted(set(routes.values())):
        subset = [i for i, key in enumerate(ids) if routes.get(key) == route]
        summary["routes_round1"][route] = {
            "total": len(subset), **{name: sum(preds[i] == gold[i] for i in subset)
                                      for name, preds in [("m4", trad), ("off", off[0]), ("on", on[0])]}}
    with (folder / "paired.jsonl").open("w", encoding="utf-8") as f:
        for i, key in enumerate(ids):
            item = {"id": key, "gold": gold[i], "m4": trad[i], "off": [r[i] for r in off],
                    "on": [r[i] for r in on], "route_round1": routes.get(key, "missing"),
                    "text_pair": data[i]["text_pair"]}
            f.write(json_text(item) + "\n")
    if (folder / "test400.run.json").exists():
        stats, labels = load_run(folder, "test400")
        summary["test400_unlabeled"] = {**stats, "label_counts": dict(Counter(labels))}
    write_json(folder / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    result = evaluate(parser.parse_args().runs)
    for name in ("off", "on"):
        print(name, result[name]["stability"])
    print("on - off", result["on_minus_off"])
