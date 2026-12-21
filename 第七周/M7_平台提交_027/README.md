# M7 中文改写核查的提前作答实验

027 组，T4-PAR-⑩。标签 0 表示语义不同，1 表示语义一致。[实验报告](M7实验报告.docx)按课程模板分为四节。

在相同的 100 道开发题上，提前作答使三轮平均准确率从 **52% 提高到 73%**，每轮少请求大模型 154 次，少检索 77 次。单独使用第四周的传统模型也能答对 73 题。当前证据支持用传统模型替代一部分大模型判断，尚未显示再让 Agent 复核能超过单用传统模型。

## 改了什么

- **关闭（off）**。沿用第六周的两阶段 Agent。模型先选按话题或结构检索，再读取一条同义和一条不同义案例，给出最终标签。两组使用相同的[提示词](prompts/system.md)、[工具](oj/tools.yaml)、模型、案例库、输入顺序和预算。
- **开启（on，程序默认）**。先用[第四周冻结模型](models/trad.json)计算每题的分数。分数与原分类边界 −0.30 相距至少 0.50 时直接作答，≤ −0.80 判 0，≥ 0.20 判 1。其余题交给相同的 Agent。0.50 在运行前固定，分数距离只作分流条件，不能解释为正确概率。关闭时跳过整个本地打分步骤。
- **补充对照**。同一题单只用第四周模型，按 −0.30 分类，逐题结果在 [paired.jsonl](runs/paired.jsonl) 的 m4 字段。该对照只执行本地分类，调用大模型与检索的次数均为 0。

### 三轮实测

每行分母为 100。调用列依次为大模型请求和案例检索次数，词元列是网关回传的输入、输出 token 数。开启组每轮另有 100 次本地分类器打分。费用只算实际 API 支出，未折算 CPU 和电费。

| 轮次 | 提前作答 | 答对 | 答错 | 超时 | Macro-F1 | 调用（次） | 词元（输入 / 输出） | 用时（秒） | API 费（元） |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 关闭 | 53 | 47 | 0 | 0.4930 | 200 / 100 | 44,165 / 1,800 | 70.312 | 0 |
| 1 | 开启 | 73 | 27 | 0 | 0.7238 | 46 / 23 | 9,705 / 414 | 13.703 | 0 |
| 2 | 关闭 | 52 | 48 | 0 | 0.4852 | 200 / 100 | 44,165 / 1,800 | 52.360 | 0 |
| 2 | 开启 | 73 | 27 | 0 | 0.7238 | 46 / 23 | 9,705 / 414 | 12.719 | 0 |
| 3 | 关闭 | 51 | 49 | 0 | 0.4715 | 200 / 100 | 44,165 / 1,800 | 57.453 | 0 |
| 3 | 开启 | 73 | 27 | 0 | 0.7238 | 46 / 23 | 9,705 / 414 | 19.063 | 0 |

每轮独立运行两个进程，顺序为关→开、开→关、关→开，共用同一个本地模型服务。没有复制前一轮答案。关闭组三轮准确率的样本标准差为 1 个百分点，95/100 题三轮标签相同。开启组标准差为 0，100/100 题标签相同。即使温度和种子固定，本地并发执行的结果仍可能波动。

先把每题的三轮正确性差值取平均，再以 100 个题号为单位做 1,000 次有放回的配对重采样（种子 0，百分位法）。平均增幅为 21 个百分点，95% 区间为 9.3 至 32.3 个百分点。逐轮增幅为 20、21、22 个百分点，95% 区间分别为 [8, 32]、[9, 33]、[10, 33]。重复作答并未增加独立样本数。

- 首轮改对 29 题、改错 9 题。误报从 16 降至 12，漏报从 31 降至 15。题号 5463 交换了导演和制片人，提前作答纠正了误报。题号 6374 中，“以滨水区为起点”与“构成滨水城区的第一阶段”不同，提前作答误判为同义。
- 77 题直接作答，首轮答对数由 41 增至 61。其余 23 题中，Agent 和传统模型都答对 12 题，互有 4 题对方没答对。开启组相对单用传统模型的准确率差为 0，95% 区间为 −5 至 6 个百分点。23 题的检索均为 structure，未实测出两种检索模式间的优劣。
- 从每轮相同题单取前 10 题做小样本核对。关闭组三轮答对 4、3、4 题，每轮请求 20 次、检索 10 次。开启组均答对 8 题，每轮请求 4 次、检索 2 次。两组均无超时，API 费 0 元。这些题已计入 100 题，平台的 dev 10 另行评测。
- 公开测试输入前 400 行只检查默认入口。合法输出 400/400，标签 0 有 267 条，1 有 133 条。直接作答 288 条，模型请求 224 次，检索 112 次，超时 0 次，耗时 74.203 秒，本地 API 费 0 元。该文件无标签，无法计算准确率。

### 数据与判分

课程数据版本 course-v1-20261028，来源为 Google LLC 的 [PAWS-X](https://github.com/google-research-datasets/paws/tree/master/pawsx)，随包保留[声明](data/PAWS-LICENSE.txt)和[标签顺序](data/metadata.json)。从 dev1200 中去掉用于程序自检的 dev100，按题号 UTF-8 字节的 SHA-256 值从小到大选前 100 题，见 [eval100](data/eval100.jsonl)。该批有 56 道不同义和 44 道同义。M4 选参用过 dev1200，本次实验属于开发集比较，未重新使用 holdout746 选模或判分。

[案例库](data/cases.jsonl)从 dev1200 移除实验的 100 题以及共享整句的另 24 条，剩 1,076 条。比对整句时统一全半角和大小写，忽略非字母数字字符。线上检索同样跳过同题号和共享任一整句的案例。只把当前句对与检索案例交给模型。当前题的标注只用于离线判分。

逐题结果、过程和配置分别保存在 runs/ 下的 *.jsonl、*.trace.jsonl、*.run.json。按题号对齐，答错、超时、失败、缺行、重复、非法标签均以 0 分进入原分母。模型请求次数包含重试。除分数和调用量外，[指标汇总](runs/summary.json)还记录合法率相关计数、误报、漏报、区间和波动。[回放记录](runs/selfcheck.json)对应本次七次运行。

## 平台运行

[Agent 执行策略](agent/policy.md)列出检索阈值、决策步数、重试上限和终止条件。

Python 3.10 以上，只依赖标准库。平台通过 OJ_LLM_BASE_URL、OJ_LLM_MODEL 和 OJ_LLM_API_KEY 注入兼容网关。默认平台模型为 deepseek-flash，启用 JSON 输出。每题 24 秒，每个请求至多 10 秒，每阶段最多重试 1 次，每题最多 4 次请求、1 次检索。默认 4 路并发。程序不保存密钥，网关未返回的费用记为 null，正式成绩和费用以平台记录为准。

~~~sh
python -S oj/run.py --method agent --split test --input items.jsonl --out results.jsonl --seed 0
python -S oj/run.py --method agent --split dev --input dev10.jsonl --output off.jsonl --ablation
~~~

读取扁平的 item_id、text_pair 或嵌套的 id、input.text_pair，输出逐行刷新，正常行形如 {"id":"示例","output":{"label":1}}。失败行保持原 id，output 为 null，详细状态写入旁边的轨迹文件。两组各跑一次同一批开发题时，只需切换 --ablation 并区分输出路径。

## 复现

下列命令在提交目录执行。前两条不需要模型服务。第三条从六轮记录重算汇总与逐题对照，保留原始推理记录。

~~~powershell
python -S oj/test_m7.py -v
python -S oj/selfcheck.py
python -S oj/evaluate.py
~~~

核对公开测试的原始输入及重建开发题单时，将 $data 指向原始课程数据目录。重建写入单独目录。

~~~powershell
$data = '../../pawsx_zh/T4-PAR-中文改写语义一致性/data'
python -S oj/selfcheck.py --test-input "$data/test_inputs.jsonl"
python -S oj/prepare.py --data "$data" --out check_data
~~~

本地实测环境为 Windows、Python 3.10.11、[llama.cpp b12758 CPU 版](https://github.com/ggml-org/llama.cpp/releases/download/b12758/llama-b12758-bin-win-cpu-x64.zip) 和 [Qwen2.5-0.5B-Instruct Q4_0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_0.gguf)。也可从第五周 package.zip 的 models/ 提取同一权重，SHA-256 为 7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed。本地按 JSON Schema 限制模型输出，温度与种子均为 0，规划和判定输出上限为 32、24 token。平台网关使用 JSON 对象模式，程序再检查字段和整数标签。

将权重放在服务程序旁，在该目录另开终端启动模型服务。

~~~powershell
./llama-server.exe -m ./qwen2.5-0.5b-instruct-q4_0.gguf --alias qwen2.5-0.5b-instruct-q4_0 --host 127.0.0.1 --port 8097 -ngl 0 -c 8192 -np 8 -t 8 -tb 10 --no-webui
~~~

在提交目录执行三轮对照。只复现开发集时省略两处 --test-input 及其路径。实验输出目录应为空，避免覆盖已有运行记录。

~~~powershell
python -S oj/experiment.py --out repro --test-input "$data/test_inputs.jsonl"
python -S oj/evaluate.py --runs repro
python -S oj/selfcheck.py --runs repro --test-input "$data/test_inputs.jsonl"
~~~

运行 python -S oj/package_submission.py 可从提交目录重新生成 package.zip。压缩包根目录直接包含 manifest.json、oj/、数据、传统模型、报告和本次运行记录，不含本地模型服务和 GGUF 权重。
