"""从冻结开发集构建配对实验与检索库。按题号抽样，不看答案。"""
import argparse
import hashlib
from pathlib import Path

from model import read_jsonl
from retrieval import signature


def prepare(data, out):
    source = data / "splits/dev1200.jsonl"
    smoke = {row["item_id"] for row in read_jsonl(data / "dev100.jsonl")}
    lines = source.read_bytes().splitlines()
    rows = read_jsonl(source)
    by_id = {row["item_id"]: line for row, line in zip(rows, lines)}
    if len(by_id) != 1200 or len(smoke) != 100 or not smoke <= by_id.keys():
        raise ValueError("需要原课程包 dev1200 和 dev100")
    sample = sorted(by_id.keys() - smoke, key=lambda key: hashlib.sha256(key.encode()).digest())[:100]
    sentences = {s for row in rows if row["item_id"] in sample for s in signature(row["text_pair"])}
    cases = [row["item_id"] for row in rows if sentences.isdisjoint(signature(row["text_pair"]))]
    out.mkdir(parents=True, exist_ok=True)
    for name, ids in [("eval100", sample), ("cases", cases)]:
        (out / f"{name}.jsonl").write_bytes(b"".join(by_id[key] + b"\n" for key in ids))
        print(name, len(ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.out)
