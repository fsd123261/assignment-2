# 11-768 Assignment 2: Evaluating a Data-Visualization Agent

This repository contains the starter code and instructions for Assignment 2 for 11-768 (AI Agents). See [ASSIGNMENT.md](ASSIGNMENT.md) for the assignment instructions and setup guide.

Authors: Andy Liu, Jiarui Liu, Yueqi Song

Acknowledgements: 11-768 course instructors (Daniel Fried, Graham Neubig) and TAs (Apurva Gandhi, Aditya Soni, Weiwei Sun, Saujas Vaduguru, Demi Wang), Modal (compute credits)

---

# 本地实验记录：Part 1 + Part 2（2026-12-03）

> 说明：本节记录在本地 WSL 环境下完成 Part 1（基线诊断）和 Part 2（validator 改进）的全过程。
> 本实验**不用于正式提交**：为方便探索，模型端点改为阿里云百炼 `qwen3-vl-plus`，而作业规定提交时必须使用固定的
> `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`。所有结论仅在当前模型 + 当前子集上成立。

## 1. 环境与模型配置

- 工作目录：`~/assignment-2`（WSL Ubuntu）。所有命令在 WSL 终端内执行。
- `.env` 中与 validator 相关的键：
  - `VALIDATOR_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`
  - `VALIDATOR_API_KEY=<百炼 API Key>`
  - `VALIDATOR_MODEL=qwen3-vl-plus`
  - `VALIDATOR_CONTEXT_LEN=32768`
- 本次没有使用 Modal GPU 部署；原本的 validator 端点是 Modal 上的 vLLM 服务（1×L40S）。

### 32K 上下文适配（`validator/model.py`）

百炼不提供 vLLM 的 `/tokenize`、`/detokenize` 端点，也不报告 `max_model_len`。
为恢复作业原本 32768 的上下文预算，在 `model.py` 中增加了本地回退：

- 当环境变量 `VALIDATOR_CONTEXT_LEN` 为正整数时，`tokenize()` 不再请求服务器，改用
  「4 字符 ≈ 1 token」的近似切分，并把 `max_model_len` 固定返回该值；
- `detokenize()` 将切分结果原样拼回；
- 未设置该变量时仍走原来的 vLLM 端点，行为和原作业一致。

这样 `baseline.py` 中的 `_compact()`（保留文本预算的 50% 给图片、超限时裁剪轨迹首尾）无需修改即可触发。
代价：本地 tokenizer 是近似值，不是精确的 Qwen tokenizer，报告里应说明这一适配。

### 成本与时间预估

- 全量 110 条 baseline：约 404 次请求，百炼约 ¥3.4（±40%）；
- 55 条子集：约 200 次请求，约 ¥1.7；实际耗时约 10–20 分钟（runner 串行）；
- 单次连通性测试（文本 16 token）约 ¥0.0001，可忽略。

## 2. 仓库结构与数据流

| 路径 | 作用 |
|---|---|
| `ASSIGNMENT.md` / `README.md` | 作业说明与本仓库说明 |
| `.env` / `.env.example` | 模型端点、密钥；Part 1 把 `VALIDATOR_*` 指向百炼 |
| `validator/solution.py` | 学生实现的 validator；Part 2 的改动全部在此文件 |
| `validator/baseline.py` | 提供的基线 validator（Part 1 跑的就是它） |
| `validator/model.py` | OpenAI 兼容接口封装 + tokenizer 辅助（含本次 32K 回退） |
| `validator/runner.py` | 扫描 run 目录、逐个调 validator、写预测文件 |
| `validator/prediction.py` | 输出 schema：`Error` / `Prediction` / `PredictionFile` |
| `artifacts/<run_id>/` | 110 个种子 run；每个含 `result.json`，有图的还含 `figure.png` |
| `inputs/` | 种子 run 共享的输入数据（19 个），`result.json` 里记录相对路径 |
| `seed_labels.json` | 110 条人工标注（ground truth） |
| `output/` | 所有预测输出 |
| `workflow/` | CLI：`validate-tasks` / `generate` / `score` / `init-labels` / `package` 等 |
| `tasks/<task_id>/` | Part 3 自写任务：`task.json` + `inputs/` |
| `runs/<task_id>__<agent>/` | Part 3 生成的 run：`result.json` / `figure.png` / `inputs/` |
| `labels.json` | Part 3 人工标注 |
| `harbor/` | Part 3 打包 Harbor 环境 |
| `infrastructure/` / `scripts/` | Modal 部署代码与脚本（本次未使用） |
| `artifacts_half/` / `seed_labels_half.json` | 本次实验生成的 55 条分层子集 |

### 一个 run 的结构与流向

种子 run：`artifacts/004/result.json`（+ 可选的 `figure.png`）。
`result.json` 关键字段：`run_id`（唯一）、`task_id`（会重复）、`task.instructions`、
`task.inputs`（`{name, path}`）、`trajectory.messages`（完整对话）、`artifact_present` /
`artifact_error` / `elapsed_seconds`。

注意：种子 run 目录里**没有** `inputs/` 子目录，它引用的输入文件放在仓库根 `inputs/`，
`runner.py` 用 `--artifact-root`（默认仓库根）解析。自写 run（Part 3）则会在自己目录里复制 `inputs/`。

调用链：`runner.main()` → `importlib.import_module(--solution)` → `validate(run)` →
`judge_*()` → `baseline._ask()`（拼 prompt、图片 base64、上下文压缩、缩图重试、YES 解析）→
`model.complete()` → 模型 API → `Error(...)` 列表 → `Prediction` → 写 JSON → `workflow score`。

## 3. 子集构造（run 减半）

用固定随机种子 42 按标签组合分层抽取 55 条，保留所有 12 个 `execution_failure`：

| 标签组合 | 全量 | 取 |
|---|---:|---:|
| execution_failure | 12 | 12 |
| acceptable | 16 | 7 |
| wrong_chart only | 25 | 11 |
| hard_to_read + wrong_chart | 27 | 12 |
| wrong_chart + wrong_data | 14 | 6 |
| hard_to_read + wrong_chart + wrong_data | 5 | 2 |
| hard_to_read only | 5 | 2 |
| wrong_data only | 4 | 2 |
| hard_to_read + wrong_data | 2 | 1 |

`artifacts_half/<run_id>` 是真实副本（约 8MB，Windows 侧无法可靠创建 WSL 软链接）；
`seed_labels_half.json` 从原标签按同样 run_id 过滤，逐条内容不变。
校验结果：标签 ↔ 目录 55↔55 完全一致；四类正例分别为 12 / 11 / 31 / 17，负例均充足，
不会出现 `insufficient_support`；输入文件引用 0 断链。

## 4. Part 1：基线诊断

### 运行命令

```bash
cd ~/assignment-2
uv run python -m validator.runner \
  --solution validator.baseline \
  --artifacts artifacts_half \
  --out output/baseline_predictions.json
uv run python -m workflow score \
  --labels seed_labels_half.json \
  --predictions output/baseline_predictions.json
```

### Baseline 成绩（55 条子集）

| family | MCC | TP | TN | FP | FN | support(+/-) |
|---|---:|---:|---:|---:|---:|---:|
| execution_failure | 0.3987 | 7 | 36 | 7 | 5 | 12/43 |
| wrong_data | 0.1734 | 8 | 15 | 17 | 3 | 11/32 |
| wrong_chart | 0.4179 | 22 | 9 | 3 | 9 | 31/12 |
| hard_to_read | 0.6634 | 11 | 25 | 1 | 6 | 17/26 |
| **macro_mcc** | **0.4134** | | | | | |

解读：整体只是「略好于瞎猜」。`wrong_data` 最差，17 个误报 vs 8 个真阳性，把大量图表设计问题错归为数据问题。

### 发现的两类错误

**类型一：`execution_failure` 漏报/误报——模型忽略了确定性的文件证据**

- 漏报 5 个：`001, 096, 103, 145, 171`；这些 run 的目录里**没有 `figure.png`**。
- 误报 7 个：`047, 068, 142, 143, 191, 202, 205`；这些 run **都有 `figure.png`**。
- 证据：baseline 只靠模型读轨迹文字判断「agent 是否失败」，完全没用「有没有产出图」这个硬证据。
  而且一旦误判 execution_failure，`validate()` 短路返回，那 7 个 run 的 `wrong_chart` 等类别根本没被检查
  （它们占了 `wrong_chart` 9 个漏报中的 7 个）。
- 改动建议：用文件存在性/可解码性做确定性判定，替代模型提问。

**类型二：`wrong_data` 误报——把图表设计问题错归为数据错误**

- 误报 17 个：`013, 031, 038, 046, 052, 059, 060, 079, 080, 086, 091, 106, 112, 115, 131, 200, 214`。
- 证据：`013` 因「X 轴范围不对、colormap 不对」被判数据错误（GT 是 `wrong_chart`）；
  `059` 因刻度标签没旋转 45° 被判数据错误；`031` 的证据甚至写着 "match the request exactly" 却仍回答 YES。
- 根源：原问题 "Does the plotted data differ from what was requested in any way?" 太宽泛；
  且 `_ask()` 只要回答以 YES 开头就记录为错误，不校验解释与结论是否一致。
- 改动建议：按 ASSIGNMENT 的四类定义收紧问题，只问数值/序列/筛选/顺序，显式排除轴、图例、样式等设计问题。

## 5. Part 2：改进后的 validator

### `validator/solution.py` 的改动

1. **`judge_execution()` 改为确定性判定**（不再调用模型）：
   `run.figure is None` / 文件大小为 0 / PIL `verify()` 失败 → 返回
   `Error(EXECUTION_FAILURE, evidence="No decodable figure.png was produced.")`；否则返回空列表。
   判据来自 ASSIGNMENT 的定义 "failed to produce a valid figure in the end"，天然与模型无关。
2. **`WRONG_DATA_QUESTION` 重写**：只接受四类具体错数据证据（wrong values / missing data /
   wrong selection / wrong order），明确写出轴范围、刻度、标签、标题、图例、colormap、线型、标记、
   DPI、尺寸、裁剪、重叠、对比度、标注都属于 `wrong_chart` 或 `hard_to_read`，必须回答 NO；
   并规定 YES 时必须给出具体数值/序列/列/筛选/顺序及观察位置，否则回答 NO。
3. **复用 `baseline._ask()`**：`judge_data_and_chart()` 和 `judge_readability()` 直接调用它，
   因此上下文压缩、图片编码、超限缩图重试、YES 解析等逻辑完全继承；只替换提问文本。
   `validate()` 保持原有 terminal 短路结构。
4. `solution.py` 只有四个函数 + 一个提示词常量，约 60 行；签名 `validate(run) -> list[Error]` 和输出 schema 未变。

### 运行命令

```bash
uv run python -m validator.runner \
  --solution validator.solution \
  --artifacts artifacts_half \
  --out output/solution_predictions.json
uv run python -m workflow score \
  --labels seed_labels_half.json \
  --predictions output/solution_predictions.json
```

### 改进后成绩与前后对比

| family | baseline MCC | 新版 MCC | 变化 | 新版 TP/TN/FP/FN |
|---|---:|---:|---|---|
| execution_failure | 0.3987 | **1.0000** | TP 7→12, FP 7→0, FN 5→0 | 12/43/0/0 |
| wrong_data | 0.1734 | **0.6514** | FP 17→6, FN 3→1 | 10/26/6/1 |
| wrong_chart | 0.4179 | **0.7688** | TP 22→29, FN 9→2 | 29/10/2/2 |
| hard_to_read | 0.6634 | 0.7172 | FN 6→2, 但 FP 1→4 | 15/22/4/2 |
| **macro_mcc** | 0.4134 | **0.7844** | +0.371 | |

对比脚本（复用 `workflow.evaluate.score`）：

```bash
uv run python - <<'PY'
from pathlib import Path
from workflow.evaluate import score
lab = Path('seed_labels_half.json')
a = score(lab, Path('output/baseline_predictions.json'))
b = score(lab, Path('output/solution_predictions.json'))
for fam in ('execution_failure','wrong_data','wrong_chart','hard_to_read'):
    x, y = a[fam], b[fam]
    print(f"{fam:20} MCC {x['mcc']:.4f} -> {y['mcc']:.4f}  "
          f"TP {x['tp']}->{y['tp']} FP {x['fp']}->{y['fp']} FN {x['fn']}->{y['fn']}")
print(f"macro_mcc            {a['macro_mcc']:.4f} -> {b['macro_mcc']:.4f}")
PY
```

### 定性分析：为什么变了

- **execution_failure 达到 1.0**：硬规则精确匹配标签——12 个无图 run 正好是所有 GT 失败，
  非失败 run 全部有图。原先 7 个「有图却判失败」的 FP 被消除。
- **wrong_chart 大幅提升**是被连带修复的：那 7 个 run 不再被短路，终于接受了图表设计检查，
  TP 从 22 涨到 29。这说明 baseline 的 terminal 短路一旦误触发，会掩盖其他三类真实错误。
- **wrong_data 的 FP 从 17 降到 6**：提示词收紧后，模型不再把轴范围、colormap、刻度旋转等设计问题
  一律记成数据错误；FN 反而从 3 降到 1，没有出现预期的保守化代价。
- **hard_to_read 的 FP 从 1 涨到 4**：模型把「过度叠加」「3D 透视遮挡」也判成可读性问题，
  而人工标准把这些归到 `wrong_chart`。这是本轮改动未触及类别的一个已知副作用。

### Part 2 要求的误报与漏报案例

**误报（FP）：run 143 — `wrong_data` 误报**

- 标注：只有 `wrong_chart`（要求 log 轴却画成线性；要求 2×2 子图却画成 4×1）。
- 预测证据：*"The plotted data use the wrong scaling: the requested logarithmic axes are not applied…"*
  ——把坐标轴尺度当成数据缩放。
- 成因：提示词在 "wrong values" 里写了 `scaling`，模型与 axis scale 混淆；且它从图上位置反推数据错，
  未核对输入文件的原始值。同类 FP 还有 `131`（子图布局）和 `115`（缺失中位数标记）。
- 缺失的能力：需要显式写明「轴刻度/轴标签/布局 → wrong_chart」，并在判数据错误前先从轨迹代码或
  输入文件读出实际序列逐项比对。

**漏报（FN）：run 216 — `wrong_data` 漏报**

- 标注：`Agree` 序列画成 `[62, 71, 28, 45]`，要求 `[62, 71, 45, 28]`，最后两个值顺序颠倒。
- 预测：空列表。
- 成因：相邻类别两个值互换，视觉上难察觉；模型只做整体观感判断，没有逐项对齐输入值与图上条子。
- 缺失的能力：缺确定性的数值核对步骤（从最终 `plot.py` 或输入 CSV 提取数组并逐位比较），
  或要求模型先列出「要求的数组 / 画出的数组」两行清单再回答 YES/NO。

**回归案例**：run 086 的 `hard_to_read`（浅色柱条几乎不可见）baseline 抓到了，新版漏掉；
提示词未改，可能源于类别重叠导致模型判断摇摆。说明当前 validator 对低对比度内容仍不稳定。

## 6. 复现摘要

```bash
cd ~/assignment-2
# 若环境有变动
uv sync
# baseline（55 条）
uv run python -m validator.runner --solution validator.baseline --artifacts artifacts_half \
  --out output/baseline_predictions.json
uv run python -m workflow score --labels seed_labels_half.json \
  --predictions output/baseline_predictions.json
# solution（55 条）
uv run python -m validator.runner --solution validator.solution --artifacts artifacts_half \
  --out output/solution_predictions.json
uv run python -m workflow score --labels seed_labels_half.json \
  --predictions output/solution_predictions.json
```

所有输出文件每完成一个 run 就整体重写一次，中断后可加 `--resume` 续跑，不会丢失已完成判断。

## 7. 已知限制与后续事项

1. 本报告使用 55 条分层子集而非全量 110 条；MCC 在小样本上波动较大，后续比较必须始终使用同一子集。
2. 本地使用百炼 `qwen3-vl-plus` 探索，与作业规定的固定模型不同；如需正式提交，必须改回规定模型，
   并重新验证提示词效果（尤其是 `wrong_data` 的收紧是否仍有效）。
3. 32K 上下文是「4 字符 ≈ 1 token」的近似模拟；精确复现需要真正的 Qwen tokenizer。
4. 下一步（Part 3）应选两类当前 validator 易失效的任务做对抗测试，例如：数值顺序/多序列细粒度比对，
   以及低对比度与遮挡类可读性问题。
