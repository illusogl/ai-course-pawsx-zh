# M6 Agent 方法实现

027 组，题目 T4-PAR-⑩ 中文改写语义一致性核查系统。标签 0 表示语义不同，标签 1 表示语义一致。

## Agent 怎样判定

1. 模型看到当前两句文本，返回 `retrieve_similar` 和检索模式。句中人名、地点或术语集中时可选 `topic`，疑似用词相近但语序或关系发生变化时可选 `structure`。
2. 程序按模型的参数执行本地检索。案例库是 M2 冻结的 1,200 条开发集句对。检索时统一字符宽度和大小写并去掉非字母数字字符，跳过同题号和规范化后完全相同的句对，交换两句顺序后相同也跳过。
3. 检索用相邻两个字符组成的片段比对字词。话题分数是当前句对与候选句对的片段交集除以并集。结构分数是两道题内部的片段重合率差值取绝对值后用 1 减去。两种模式的话题权重分别为 85% 和 35%。每个标签各取一条最高分案例，轨迹保留案例 ID、标签、句子和分数。
4. 模型再次收到当前句对和两条案例，输出整数标签。当前题的题号和答案只在输入与评测一侧使用。工具见 [oj/tools.yaml](oj/tools.yaml)。

每题 2 个决策阶段，全题预算 24 秒，单个 HTTP 请求最多等待 10 秒或该题的剩余时间。每个阶段最多重试 1 次，最多 4 次模型请求、1 次检索。请求超时、连接错误、HTTP 429/部分 5xx 和无效 JSON 可在剩余时间内重试。其他 HTTP 错误立即结束。失败题同样输出一行，轨迹记录失败阶段、请求次数和终止原因。

## 课程平台

两阶段的原始提示词与请求模板见 [prompts/system.md](prompts/system.md)，检索触发、预算、重试和终止条件见 [agent/policy.md](agent/policy.md)。

判题包走程序轨。入口读 `--input` 与 `--out`（也支持 `--output`）。只需 Python 3.10 以上的标准库。包内有开发集案例库，模型通过平台注入的 `OJ_LLM_BASE_URL`、`OJ_LLM_MODEL` 与 `OJ_LLM_API_KEY` 调用。平台默认模型是 deepseek-flash，程序使用 JSON 输出并关闭思考模式，以遵循每步输出预算。费用以平台网关扣费为准，结果逐题记录服务端回传的 token 与可用的费用字段。 [DeepSeek Chat Completions 接口](https://api-docs.deepseek.com/api/create-chat-completion/)

```sh
python -S oj/run.py --method agent --split test --input items.jsonl --out results.jsonl --seed 0
```

## 本地复现

真实调用运行于 Windows CPU 的 llama.cpp b12758。模型为 Qwen2.5-0.5B-Instruct Q4_0，温度 0，种子 0，决策与判定输出上限分别为 32、24 token。权重 SHA-256 为 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`。可复用 M5 判题包里的同一份 Q4_0 权重。 [llama.cpp b12758](https://github.com/ggml-org/llama.cpp/releases/tag/b12758) [Qwen GGUF 权重](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67)

```powershell
./llama-server.exe -m ./qwen2.5-0.5b-instruct-q4_0.gguf --alias qwen2.5-0.5b-instruct-q4_0 --host 127.0.0.1 --port 8096 -ngl 0 -c 8192 -np 8 -t 8 -tb 10 --no-webui
```

从 M6 提交目录运行。新结果写入 `repro/`。

```powershell
$data = '../../pawsx_zh/T4-PAR-中文改写语义一致性/data'
python -S oj/run.py --method agent --split holdout100 --input "$data/splits/holdout746.jsonl" --out repro/holdout100.jsonl --limit 100 --local-url http://127.0.0.1:8096/v1 --workers 8
python -S oj/run.py --method agent --split test400 --input "$data/test_inputs.jsonl" --out repro/test400.jsonl --limit 400 --local-url http://127.0.0.1:8096/v1 --workers 8
python -S oj/selfcheck.py --input "$data/splits/holdout746.jsonl" --results runs/holdout100.jsonl
python -S oj/selfcheck.py --input "$data/test_inputs.jsonl" --results runs/test400.jsonl
python -S oj/ablate.py --input "$data/splits/holdout746.jsonl" --out repro/no-retrieval.holdout100.jsonl
```

稳定性检查以留出题前 10 行在首次运行中的结果为第一轮，再独立执行两轮。

```powershell
foreach ($round in 2..3) {
    python -S oj/run.py --split "holdout10_repeat$round" --input "$data/splits/holdout746.jsonl" --out "repro/holdout10.repeat$round.jsonl" --limit 10 --local-url http://127.0.0.1:8096/v1 --workers 8
}
```

`selfcheck.py` 复算检索排序，核对题号、工具调用、模型实际收到的案例、用量及终止状态。每组 `*.jsonl` 是判题输出，`*.trace.jsonl` 是逐题过程，`*.run.json` 是切片、参数及哈希。`runs/fault_injection/` 是本机模拟网关的异常测试数据，实际模型的推理记录见 `runs/holdout100*` 和 `runs/test400*`。

## 本地结果

留出集使用冻结的 `holdout746` 文件前 100 行，三种方法在同一批题号上配对。本地公开测试用 `test_inputs` 前 400 行检查覆盖、格式和真实工具调用。正式准确率以课程平台的 deepseek-flash 重跑为准。

| 方法 | 留出集准确率 | Macro-F1 | 合法输出 |
| --- | ---: | ---: | ---: |
| M4 传统方法 | 78/100 | 0.7688 | 100/100 |
| M5 零样本 Q4_K_M | 59/100 | 0.3782 | 94/100 |
| M6 Agent Q4_0 | 54/100 | 0.4415 | 100/100 |

M6 在该切片上误报 14 条、漏报 32 条，比 M4 低 24 个百分点，配对 bootstrap 95% 区间为 `[-37, -11]` 个百分点。M6 比 M5 零样本低 5 个百分点，区间为 `[-14, 3]` 个百分点，两次运行的量化权重和提示词也有差别。逐题对照及区间见 [错题记录](runs/errors.holdout100.jsonl) 和 [指标汇总](runs/summary.json)。

固定 Q4_0 模型和判定提示词、将案例置空后答对 50/100。使用检索案例后的准确率差为 4 个百分点，配对 95% 区间为 `[-11, 20]` 个百分点。留出题前 10 行共运行三轮，10 题的三轮标签一致。

两组主实验 500/500 题返回合法标签，共有 1,000 次模型调用和 500 次真实检索。公开测试 400 题中，292 题输出 0，108 题输出 1。本地模型全部选择 `structure`，`topic` 的执行路径由模拟网关测试覆盖。 [回放核验](runs/selfcheck.json)

例如，留出题 `paws-zh-validation-1115` 的第一步返回 `structure`。工具取到标签 0 的案例 5332 和标签 1 的案例 4288，第二次请求原样带入两条案例，模型最终判为 1，与该题标签一致。 [留出逐题轨迹](runs/holdout100.trace.jsonl)
