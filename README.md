# BioEval-Harness

**Can an agent reach a correct scientific answer, and can we check how it got there?**

BioEval-Harness runs tool-using agents on small bioinformatics tasks, records their actions and checks structured answers field by field. The bundled tasks use synthetic data and can be inspected without sending anything to a model.

[Run offline](#quick-start) · [Inspect the 32 tasks](tasks/bioeval_v1_32.json) · [See a scored run](outputs/report_deepseek-chat_v1_32.md) · [SciTrace](https://github.com/wanziw/SciTrace)

## 两个项目怎样配合

[SciTrace](https://github.com/wanziw/SciTrace) 帮研究者把一次纠错整理成题面、证据和评分细则。BioEval-Harness 关注能独立核对的部分，例如样本是否一致、数值是否正确、工具出错后能否恢复。两个公开项目可以独立运行。跨项目自动实验设计仍在研究中。

## 从一道题到一条可复核的轨迹

```mermaid
flowchart LR
    T[题目与文件清单] --> A[智能体]
    A --> P[列目录或执行 Python]
    P -->|工具结果| A
    A -->|交卷| V[逐字段判分]
    K[预设答案与容差] --> V
    V --> D[轨迹诊断]
```

### 一次答对，过程里能有错误吗？

[开启自纠的 32 题记录](outputs/report_deepseek-chat_v1_32.md)和[关闭自纠的 32 题记录](outputs/report_deepseek-chat_v1_32_no_sc.md)都得到 32/32。前一组有一次工具报错，智能体修正后交出了正确答案。后一组没有工具报错，因此无法据此比较两组的纠错能力。

这组小型合成题用于检查评测流程。诊断时会分开记录最终答案、工具错误和对话完整性。[查看诊断汇总](outputs/diagnosis_summary.md)。

> **Execution boundary** — The runner copies input files into a temporary directory and limits execution time. The Python subprocess retains host permissions. Use an isolated environment without unrelated credentials or private files for live agent runs. Check tracebacks and model outputs for private details before sharing them.

## Quick Start

### 1. 离线检查题库和判分器（不调用模型）
```bash
python3 -m pip install -r requirements.txt
python3 run_eval.py --dry-run
```

### 2. 评测真实模型（兼容 DeepSeek / Qwen / OpenAI / vLLM）
```bash
read -rs OPENAI_API_KEY  # Bash or Zsh. Enter the key locally.
export OPENAI_API_KEY
export OPENAI_BASE_URL="https://api.deepseek.com/v1"
python3 run_eval.py --model deepseek-chat
```

### 3. 复现 32 题与轨迹诊断

```bash
python3 src/synth_task.py --seed 42 --num-tasks 32 --out-tasks tasks/bioeval_v1_32.json
python3 run_eval.py --tasks tasks/bioeval_v1_32.json --dry-run
python3 -m unittest discover -s tests -v
python3 -m src.diagnose --outputs-dir outputs --out-dir outputs
```

四类题各 8 道，使用 `data/synth_v1/` 下的小型模拟 CSV。基因 ID 映射仅供测试。生成器回读文件计算真值，测试独立复算。dry-run 检查沙箱文件并回放模拟答案，不调用模型，也不写训练轨迹。默认 BIO-002 故意保留数值错例。

真实评测时移除 `--dry-run`，用不同的 `--report-tag` 区分报告与轨迹。加上 `--no-self-correction` 后，工具首次报错即结束当前题。子进程在临时工作目录执行模型代码，运行真实评测请使用隔离环境。

诊断过程保留输入记录。仓库展示的两份历史报错已将运行机器的绝对路径换成占位符。无工具报错且对话完整的 PASS 写入 `sft_train.jsonl`。FAIL 的最终错误类型、首次可定位错误及截至该事件的轨迹写入 `dpo_failed_manifest.jsonl`，仅含失败样本，不构造偏好对。缺少中间证据时采用首次交卷或最后可见步骤，空轨迹的起点为 null。

## Roadmap
- [x] Temporary working directory with input copies and a Python timeout
- [x] OpenAI-compatible Function Calling Agent Harness & full trajectory logging
- [x] Programmatic Verifier & automated Bad Case Taxonomy
- [x] Deterministic task & rubric generator (`src/synth_task.py`)
- [ ] Multi-model benchmark leaderboard (DeepSeek / Qwen / GPT / Claude) on 15+ bio-research tasks
