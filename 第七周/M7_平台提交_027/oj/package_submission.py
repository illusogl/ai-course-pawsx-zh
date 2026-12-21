"""按允许清单打包，避免带上本机服务、缓存、凭据或复现实验的副本。"""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def package():
    policy = ROOT / "agent/policy.md"
    if not policy.is_file() or not policy.read_text(encoding="utf-8").strip():
        raise ValueError("缺少有效的 agent/policy.md")
    files = [ROOT / "README.md", ROOT / "M7实验报告.docx", ROOT / "manifest.json", policy]
    for pattern in ("data/*.json*", "data/PAWS-LICENSE.txt", "models/*.json", "oj/*.py", "oj/tools.yaml",
                    "prompts/*.md", "runs/*.json", "runs/*.jsonl"):
        files.extend(ROOT.glob(pattern))
    target = ROOT / "package.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError("压缩包校验失败")
        for path in files:
            if archive.read(path.relative_to(ROOT).as_posix()) != path.read_bytes():
                raise ValueError(f"文件内容与压缩包不一致：{path}")
    print(f"{target.name}: {len(files)} files, {target.stat().st_size} bytes")


if __name__ == "__main__":
    package()
