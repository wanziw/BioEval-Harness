# BioEval-Harness

**A Lightweight Verifiable Agent Harness & Error-Attribution Benchmark for Bioinformatics / AI4Science**

面向真实生物信息学与生命科学数据分析场景的**轻量级科研智能体评测沙盒（Agent Harness）、可验证自动判分器（Programmatic Verifier）与错例归因框架**。

## Why BioEval-Harness?
当前科学大模型与科研 Agent 评测普遍面临三大痛点：
1. **伪闭环 / 易刷榜**：仅靠纯文本问答，无法检验模型在真实多表、双套基因命名（RAP vs MSU）、统计口径边界下的代码执行与科学判断能力；
2. **缺少防篡改沙盒**：Agent 直接在工作目录运行脚本时可能覆盖源数据或陷入死循环；
3. **只有总分没有归因**：缺乏细粒度 Bad Case 分类（格式错误 vs 工具报错 vs 统计口径漂移 vs 生物学逻辑误判），难以反哺 SFT / RL 数据合成。

## Architecture
```
Task Spec (JSON + Rubric) + Raw Bio Data
        │
        ▼
[Agent Harness]  ── Function Calling (list_workspace_files / run_python) ──▶ [Isolated Code Sandbox]
        │                                                                      (Copy-on-read + Timeout)
        ▼ (Trajectory + Final JSON)
[Programmatic Verifier & Bad-Case Auditor] ──▶ Pass@1 Report + Error Taxonomy (for SFT/RL Data Synthesis)
```

## Quick Start

### 1. 离线快速验证（零 API 费用，跑通沙盒与判分器）
```bash
python3 run_eval.py --dry-run
```

### 2. 评测真实模型（兼容 DeepSeek / Qwen / OpenAI / vLLM）
```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your_api_key"
export OPENAI_BASE_URL="https://api.deepseek.com/v1"
python3 run_eval.py --model deepseek-chat
```

## Roadmap
- [x] Isolated Python sandbox with read-only data copy & timeout guard
- [x] OpenAI-compatible Function Calling Agent Harness & full trajectory logging
- [x] Programmatic Verifier & automated Bad Case Taxonomy
- [ ] LLM-assisted synthetic task & rubric generator (`src/synth_task.py`)
- [ ] Multi-model benchmark leaderboard (DeepSeek / Qwen / GPT / Claude) on 15+ bio-research tasks
