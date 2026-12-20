"""离线诊断评测轨迹，导出无错误的 PASS 对话和截至首个错误的 FAIL 记录。"""

import argparse
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

from src.agent_harness import SYSTEM_PROMPT, TOOLS
from src.verifier import extract_json_block, verify_task_output

ROOT = Path(__file__).resolve().parents[1]
DRIFT = "NUMERIC_OR_STAT_METHOD_DRIFT"


def load_tasks():
    """旧轨迹没有题面，从随仓库提供的题库补齐。"""
    tasks = {}
    for path in sorted((ROOT / "tasks").glob("*.json")):
        for task in json.loads(path.read_text(encoding="utf-8")):
            tasks[task["task_id"]] = task
    return tasks


def event_error(event, task=None):
    kind = event.get("type", "")
    label = (event.get("error_type") or kind).upper()
    if label in ("FORMAT_ERROR", "PARSE_ERROR", "JSON_PARSE_ERROR"):
        return "FORMAT_ERROR"
    if (
        label == "TOOL_ERROR"
        or kind == "tool_error"
        or event.get("tool_error")
        or event.get("exit_code", 0) != 0
    ):
        return "TOOL_ERROR"
    if label in (DRIFT, "STAT_DRIFT", "NUMERIC_DRIFT"):
        return DRIFT
    if kind == "final_answer" or (task and kind == "tool_result"):
        content = event.get("content" if kind == "final_answer" else "stdout", "")
        parsed = extract_json_block(content)
        if kind == "final_answer" and parsed is None:
            return "FORMAT_ERROR"
        if task and parsed and parsed.keys() == task["expected_json"].keys():
            # 对完整的候选答案只复核字段，不重复检查工具调用顺序。
            verdict = verify_task_output({**task, "category": None}, content, [])
            if verdict["error_type"] == DRIFT:
                return DRIFT
    return None


def failure_prefix(events, result, task):
    """按日志顺序检查显式报错与完整答案，保留首个错误事件。"""
    for i, event in enumerate(events):
        error = event_error(event, task)
        if error:
            return events[: i + 1], error
    # 旧版仅在 result 标注最终错误，回退到首次交卷或最后一个可观察步骤。
    end = next((i + 1 for i, e in enumerate(events) if e.get("type") == "final_answer"), len(events))
    return events[:end], result.get("error_type", "UNKNOWN")


def clean_messages(prompt, events):
    """按 step 合并并行调用，并为旧版无 ID 的工具调用重建一一对应的 tool_call_id。"""
    if not prompt or not events or events[-1].get("type") != "final_answer":
        return None
    if any(event_error(e) or "step" not in e for e in events):
        return None
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    for step, group in groupby(events[:-1], key=lambda e: e["step"]):
        calls, replies = [], []
        for event in group:
            name = event.get("tool")
            if event.get("type") == "tool_call" and name and isinstance(event.get("args"), dict):
                calls.append(
                    {
                        "id": f"call_{step}_{len(calls)}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(event["args"], ensure_ascii=False),
                        },
                    }
                )
            elif event.get("type") == "tool_result" and len(replies) < len(calls):
                call = calls[len(replies)]
                if call["function"]["name"] != name:
                    return None
                payload = {k: v for k, v in event.items() if k not in ("type", "step", "tool")}
                replies.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(payload, ensure_ascii=False),
                    }
                )
            else:
                return None
        if len(calls) != len(replies):
            return None
        messages.append({"role": "assistant", "tool_calls": calls})
        messages.extend(replies)
    messages.append({"role": "assistant", "content": events[-1]["content"]})
    return messages


def diagnose(outputs_dir, out_dir):
    tasks = load_tasks()
    out_dir.mkdir(parents=True, exist_ok=True)
    passed = exported = failed = 0
    onsets, errors = Counter(), Counter()
    with (out_dir / "sft_train.jsonl").open("w", encoding="utf-8") as sft, (
        out_dir / "dpo_failed_manifest.jsonl"
    ).open("w", encoding="utf-8") as dpo:
        for path in sorted(outputs_dir.glob("*_trajectory.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            tid, result, events = record["task_id"], record["result"], record["trajectory"]
            task = tasks.get(tid, {})
            if result["passed"]:
                passed += 1
                messages = clean_messages(record.get("prompt") or task.get("prompt"), events)
                if messages and not result.get("tool_errors"):
                    sft.write(json.dumps({"messages": messages, "tools": TOOLS}, ensure_ascii=False) + "\n")
                    exported += 1
                continue

            failed += 1
            if record.get("prompt", task.get("prompt")) != task.get("prompt"):
                task = None
            prefix, cause = failure_prefix(events, result, task)
            onset = prefix[-1].get("step") if prefix else None
            onsets[onset] += 1
            error = result.get("error_type") or cause
            errors[error] += 1
            item = {
                "task_id": tid,
                "model": record.get("model") or path.name.removesuffix(f"_{tid}_trajectory.json"),
                "report_tag": record.get("report_tag"),
                "error_type": error,
                "failure_onset_step": onset,
                "failure_onset_type": cause,
                "details": result.get("details", ""),
                "trajectory": prefix,
            }
            dpo.write(json.dumps(item, ensure_ascii=False) + "\n")

    lines = [
        "# Trajectory Diagnosis",
        "",
        f"- 总轨迹数 {passed + failed}",
        f"- PASS {passed}",
        f"- FAIL {failed}",
        f"- SFT 导出 {exported}，排除含错误或不完整的 PASS {passed - exported}",
    ]
    for title, counts in (("Failure Onset 分布（step）", onsets), ("最终错误类型计数", errors)):
        lines.extend(["", f"## {title}", ""])
        lines.extend(f"- {key if key is not None else '未知'} × {n}" for key, n in counts.most_common())
        if not counts:
            lines.append("无失败轨迹。")
    summary = "\n".join(lines) + "\n"
    (out_dir / "diagnosis_summary.md").write_text(summary, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if not args.outputs_dir.is_dir():
        parser.error(f"找不到输入目录 {args.outputs_dir}")
    print(diagnose(args.outputs_dir, args.out_dir))


if __name__ == "__main__":
    main()
