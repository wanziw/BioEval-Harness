"""
agent_harness.py — 轻量级科研 Agent Harness（智能体主循环引擎）

【大白话理解】
大模型本身只会“吐文字”，不会自己点鼠标或跑代码。
这个文件就是套在模型外面的“大脑调度器”，负责一轮一轮地：
  把题目发给模型 -> 模型说“我要调 run_python 跑这段代码”
  -> 我们真去沙箱里跑 -> 把运行结果(或报错)塞回对话历史 messages
  -> 模型看结果继续算/修 Bug -> 直到模型输出最终 JSON 答案（或达到最大步数止损）。

面试可直接讲清的 4 个核心模块：
1. Tool Schema（TOOLS 说明书）：告诉模型它手里有哪些工具、参数长什么样。
2. ReAct / CodeAct 多步循环（for step in range(1, max_steps + 1)）：有限步数防死循环烧 Token。
3. 沙箱自纠错闭环（Self-Correction）：报错 stderr 原样回传，模型自己换写法重跑。
4. Trajectory 全轨迹落盘：完整记录每一步，供后续错例归因或 SFT/RL 训练复用。
"""

import json
from typing import Any, Dict, List, Tuple

from src.sandbox import CodeSandbox

# 1. 工具说明书（Tool Schema）：按 OpenAI Function Calling 标准格式写给大模型看
# 大模型看到这份说明书后，就知道自己可以调用这两个工具，而不是光靠嘴胡猜
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": "列出当前沙盒工作区中的所有可读数据文件。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "在隔离沙盒中执行 Python 代码分析数据并返回 stdout/stderr。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "要执行的完整 Python 代码（使用相对路径读取数据）。",
                    }
                },
                "required": ["code"],
            },
        },
    },
]

# 2. 系统提示词（System Prompt）：给模型立规矩，强迫它“先查数据、再写代码算、最后按格式交卷”
SYSTEM_PROMPT = (
    "你是一名严谨的生物信息学与数据科学科研智能体（AI Scientist Agent）。"
    "请先使用 list_workspace_files 和 run_python 亲自检查数据结构并编写代码完成统计计算，"
    "严禁凭空猜测数字。拿到全部准确计算结果后，严格按题目要求的 JSON 格式输出最终答案。"
)


def run_agent_on_task(
    task: Dict[str, Any],
    model: str,
    api_key: str,
    base_url: str,
    project_root: str = ".",
    max_steps: int = 8,
    enable_self_correction: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    from openai import OpenAI

    # 初始化 OpenAI 协议客户端（DeepSeek / Qwen / GPT / 本地 vLLM 全都兼容这一套接口）
    # 显式指定 gzip/deflate，避免 httpx2 + 旧版 brotli 解码器报 TypeError: process() takes no keyword arguments
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers={"Accept-Encoding": "gzip, deflate"},
    )
    # 为这道题单独创建一个隔离沙箱
    sandbox = CodeSandbox(data_files=task["data_files"], project_root=project_root)

    # messages 是 Agent 的“短期工作记忆”，随着每一轮工具调用不断往里追加（像滚雪球一样）
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]
    # trajectory 用来给人类和后续判分器留底：记录每一步调了啥、沙箱回了啥
    trajectory: List[Dict[str, Any]] = []
    final_answer = ""

    # 使用 try...finally 确保无论中途是否报错，最后一定会执行 sandbox.cleanup() 清理临时目录
    try:
        # 3. 核心 Agent Loop：最多允许模型思考/调工具 max_steps（默认 8）轮，防止无限死循环
        for step in range(1, max_steps + 1):
            # 把当前的完整对话记忆 messages + 工具说明书 TOOLS 一起发给大模型
            # temperature=0.0：把随机性降到最低，让科研评测结果尽量稳定、可复现
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                temperature=0.0,
            )
            msg = resp.choices[0].message
            # 把模型这一轮的回复（可能是调用工具的指令，也可能是最终答案）存进短期记忆
            messages.append(msg.model_dump(exclude_none=True))

            # 分支 A：模型决定调用工具（比如 list_workspace_files 或 run_python）
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    # 解析模型生成的 JSON 参数（例如 {"code": "import pandas..."}）
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = tc.function.arguments
                    trajectory.append({"step": step, "type": "tool_call", "tool": fn_name, "args": args})

                    # 真正执行工具的地方（大模型只负责“发号施令”，是我们本地代码帮它执行）
                    if not isinstance(args, dict) or (fn_name == "run_python" and not isinstance(args.get("code"), str)):
                        result = {"exit_code": 1, "stderr": "Invalid tool arguments", "error_type": "FORMAT_ERROR"}
                    elif fn_name == "list_workspace_files":
                        result = {"exit_code": 0, "files": sandbox.list_files()}
                    elif fn_name == "run_python":
                        result = sandbox.run_python(args.get("code", ""))
                    else:
                        result = {"exit_code": 1, "stderr": f"Unknown tool: {fn_name}"}

                    # 记录工具执行结果到轨迹日志
                    trajectory.append({"step": step, "type": "tool_result", "tool": fn_name, **result})
                    if not enable_self_correction and result["exit_code"] != 0:
                        return "", trajectory
                    if not enable_self_correction:
                        result.pop("stderr", None)
                    # 关键一步：把沙箱输出/报错以 role="tool" 的身份塞回 messages
                    # 下一轮循环时，模型就能“看见”刚才代码跑出了什么（如果缺包报错，它就会自己改代码！）
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    })
            else:
                # 分支 B：模型不再调用工具，说明它觉得已经算完了，直接输出最终文本答案并跳出循环
                final_answer = msg.content or ""
                trajectory.append({"step": step, "type": "final_answer", "content": final_answer})
                break
    finally:
        # 无论成功还是异常，都把临时沙箱打扫干净
        sandbox.cleanup()

    return final_answer, trajectory
