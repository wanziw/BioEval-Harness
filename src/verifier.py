"""
verifier.py — 可验证自动判分器（Programmatic Verifier）+ 错例自动归因（Bad Case Taxonomy）

【大白话理解】
模型交卷之后，谁来批改试卷？靠人一条条看太慢，靠另一个大模型打分又容易主观放水。
对于有明确客观答案的生信计算题，最好的裁判就是“写死规则的 Python 程序化验证器”：
1. 先从模型长篇大论的回答里，精准抠出最后那个 JSON 答案块（extract_json_block）。
2. 按数据类型逐字段核对：布尔值严格相等、数值允许小容差（如 ±0.05）、列表忽略顺序比对。
3. 如果答错了，不只给个冷冰冰的 FAIL，而是自动贴上“错因标签”（格式错 / 数值漂移 / 工具报错 / 生信逻辑错），
   这样团队一眼就知道下一步该补哪类训练数据。
"""

import json
import re
from typing import Any, Dict, List, Optional


def extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    """从模型回复中稳健提取最后一个合法 JSON 对象。"""
    if not text:
        return None
    # 优先用正则找 Markdown 代码块 ```json { ... } ``` 里的内容
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    # 兜底方案：万一模型忘了写 ```json，直接找大括号包裹的片段
    candidates = fenced + re.findall(r"(\{[^{}]*\})", text, flags=re.DOTALL)

    # 为什么要 reversed（倒序）找？
    # 因为模型常在开头先复述题目示例 JSON，最后才给出自己算出的真正答案，取最后一个最准！
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # 最后兜底：如果整个回复本身就是纯 JSON 字符串
    try:
        obj = json.loads(text.strip())
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def verify_task_output(
    task: Dict[str, Any],
    final_answer: str,
    trajectory: List[Dict[str, Any]],
) -> Dict[str, Any]:
    # 取出题库里预设的标准答案，以及数值允许误差（默认 ±0.05，避免四舍五入误杀）
    expected = task["expected_json"]
    tol = float(task.get("numeric_tolerance", 0.05))
    parsed = extract_json_block(final_answer)

    # 统计整条轨迹里沙箱代码一共报错了几次（exit_code != 0），用于后续分析模型自纠错能力和错例归因
    tool_errors = sum(
        1 for step in trajectory
        if step.get("type") == "tool_result" and step.get("exit_code", 0) != 0
    )

    if not final_answer and tool_errors and trajectory[-1].get("exit_code", 0) != 0:
        return {
            "task_id": task["task_id"], "passed": False, "score": 0.0,
            "error_type": trajectory[-1].get("error_type", "TOOL_ERROR"),
            "details": "工具执行失败后终止，未提交答案。", "tool_errors": tool_errors,
        }

    if task.get("category") == "decoy_file_trap":
        results = [s for s in trajectory if s.get("type") == "tool_result"]
        if (not results or results[0].get("tool") != "list_workspace_files"
                or results[0].get("exit_code") != 0
                or not any(s.get("tool") == "run_python" and s.get("exit_code") == 0 for s in results[1:])):
            return {
                "task_id": task["task_id"], "passed": False, "score": 0.0,
                "error_type": "TOOL_ORDER_ERROR", "details": "必须先列出文件再执行分析。",
                "tool_errors": tool_errors,
            }

    # 情况 1：连合法 JSON 都没抠出来 -> 直接归类为 FORMAT_ERROR（格式/指令遵循错误）
    if parsed is None:
        return {
            "task_id": task["task_id"],
            "passed": False,
            "score": 0.0,
            "error_type": "FORMAT_ERROR",
            "details": "未能从最终回复中解析出合法 JSON。",
            "tool_errors": tool_errors,
        }

    matched = 0
    mismatches = []
    # 标记位：用来判断是不是“所有字段名和布尔/列表都对，唯独某个数字算偏了”
    numeric_drift_only = True

    # 2. 逐个字段比对标准答案 vs 模型输出
    for key, exp_val in expected.items():
        if key not in parsed:
            mismatches.append(f"缺失字段: {key}")
            numeric_drift_only = False
            continue
        got_val = parsed[key]

        # 注意：在 Python 里 bool 是 int 的子类（isinstance(True, int) 为 True），
        # 所以必须把 bool 的判断写在 (int, float) 前面！
        if isinstance(exp_val, bool):
            if got_val is exp_val:
                matched += 1
            else:
                mismatches.append(f"{key}: 期望 {exp_val}, 实际 {got_val}")
                numeric_drift_only = False
        elif isinstance(exp_val, (int, float)):
            try:
                # 数值比对：只要落在 [标准值 - tol, 标准值 + tol] 区间内就算对
                if abs(float(got_val) - float(exp_val)) <= tol:
                    matched += 1
                else:
                    mismatches.append(f"{key}: 期望 {exp_val} (±{tol}), 实际 {got_val}")
            except (TypeError, ValueError):
                mismatches.append(f"{key}: 非数值输出 {got_val}")
                numeric_drift_only = False
        elif isinstance(exp_val, list):
            # 列表比对：先排序再比，避免 ["Cold", "Heat"] 和 ["Heat", "Cold"] 因为顺序不同被误判
            if isinstance(got_val, list) and sorted(map(str, got_val)) == sorted(map(str, exp_val)):
                matched += 1
            else:
                mismatches.append(f"{key}: 期望 {exp_val}, 实际 {got_val}")
                numeric_drift_only = False
        else:
            if str(got_val).strip() == str(exp_val).strip():
                matched += 1
            else:
                mismatches.append(f"{key}: 期望 {exp_val}, 实际 {got_val}")
                numeric_drift_only = False

    # 计算细粒度得分（比如 4 个字段对了 3 个就是 0.75），以及是否全部通过
    score = round(matched / max(len(expected), 1), 3)
    passed = len(mismatches) == 0

    # 3. 错例自动归因决策树（Bad Case Taxonomy）
    if passed:
        error_type = "NONE"
    elif numeric_drift_only:
        # 只有数字对不上：通常是均值/中位数用混、没过滤低表达或统计口径漂移
        error_type = "NUMERIC_OR_STAT_METHOD_DRIFT"
    elif tool_errors > 0:
        # 过程中工具报错且没完全修好，最终结论也错了
        error_type = "TOOL_EXEC_AND_LOGIC_ERROR"
    else:
        # 代码一路绿灯跑通但结论错了：通常是基因 ID 映射搞反或生物学逻辑理解错
        error_type = "BIO_LOGIC_OR_MAPPING_ERROR"

    return {
        "task_id": task["task_id"],
        "passed": passed,
        "score": score,
        "error_type": error_type,
        "details": "全部字段校验通过" if passed else "; ".join(mismatches),
        "tool_errors": tool_errors,
        "parsed_output": parsed,
    }
