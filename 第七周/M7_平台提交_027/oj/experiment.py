"""在同一批题上独立发起六次运行，交替执行顺序。"""
import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-url", default="http://127.0.0.1:8097/v1")
    parser.add_argument("--test-input", type=Path, help="可选。对无标签测试集前 400 题做格式检查")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("*.json*")):
        parser.error("请使用空目录，以免覆盖已有实验")
    base = [sys.executable, "-S", str(ROOT / "oj/run.py"), "--workers", "8", "--seed", "0",
            "--local-url", args.local_url]
    for r in range(1, 4):
        for variant in (["off", "on"] if r % 2 else ["on", "off"]):
            path = args.out / f"{variant}.{r}.jsonl"
            cmd = base + ["--input", str(ROOT / "data/eval100.jsonl"), "--split", "eval100",
                          "--out", str(path)]
            print(path.name, flush=True)
            subprocess.run(cmd + (["--ablation"] if variant == "off" else []), check=True)
    if args.test_input:
        subprocess.run(base + ["--input", str(args.test_input), "--split", "test400", "--limit", "400",
                               "--out", str(args.out / "test400.jsonl")], check=True)


if __name__ == "__main__":
    main()
