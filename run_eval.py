"""
run_eval.py — BioEval-Harness v0.2 总控入口（一键串联：读题库 -> 跑 Agent -> 判分 -> 过程指标看板）

v0.2 新增能力：
- 支持高难抗扰动测试（BIO-003 脏数据 QC 陷阱、BIO-004 诱饵文件干扰）
- 评测报告新增过程级指标：Steps（推理步数）、Tool Errors（工具报错/自纠错次数）、平均步数与自纠错成功率
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

from src.sandbox import CodeSandbox
from src.verifier import verify_task_output


def _count_steps(trajectory: List[Dict]) -> int:
    """从轨迹日志中计算 Agent 实际运行了多少轮（Step）。"""
    step_nums = [item.get("step", 0) for item in trajectory if isinstance(item.get("step"), int)]
    return max(step_nums) if step_nums else 0


def run_dry_run(tasks: List[Dict], project_root: str, enable_self_correction: bool = True) -> List[Dict]:
    """离线演练模式：不花 API 费，验证全部题目的沙箱拷贝 + 判分器 + 过程指标看板。"""
    results = []
    mock_answers = {
        "BIO-002": json.dumps({
            "wheat_heat_mean": 52.08,
            "wheat_cold_mean": 30.5,
            "heat_species_median_ratio": 2.95,  # 故意错例：演示 NUMERIC_OR_STAT_METHOD_DRIFT 归因
            "low_baseline_species": ["Wheat"],
        }, ensure_ascii=False),
    }
    for task in tasks:
        tid = task["task_id"]
        sb = CodeSandbox(task["data_files"], project_root=project_root)
        traj = []
        try:
            files = sb.list_files()
            if files != sorted(task["data_files"]):
                raise FileNotFoundError(f"{tid} 沙箱文件不完整，实际文件 {files}")
            if task.get("category") == "decoy_file_trap":
                traj.append({"step": 1, "type": "tool_result", "tool": "list_workspace_files",
                             "exit_code": 0, "files": files})
            check = sb.run_python(f"from pathlib import Path\nfor name in {files!r}:\n    print(Path(name).stat().st_size)")
            if check["exit_code"]:
                raise RuntimeError(f"{tid} 沙箱检查失败 {check['stderr']}")
        finally:
            sb.cleanup()
        # 为 BIO-003/004 模拟标准答案（并给 BIO-003 模拟 1 次报错后自纠错通过，展示看板效果）
        traj.append({"step": len(traj) + 1, "type": "tool_result", "tool": "run_python", **check})
        ans = mock_answers.get(tid, json.dumps(task["expected_json"], ensure_ascii=False))
        if tid == "BIO-003":
            traj.append({"step": 2, "type": "tool_result", "tool": "run_python", "exit_code": 1, "stderr": "ValueError: could not convert string to float: 'NA'"})
            if enable_self_correction:
                traj.append({"step": 3, "type": "tool_result", "tool": "run_python", "exit_code": 0, "stdout": "cleaned 16 rows"})
            else:
                ans = ""
        res = verify_task_output(task, ans, traj)
        res["steps"] = _count_steps(traj)
        results.append(res)
    return results


def write_markdown_report(model_name: str, results: List[Dict], out_path: Path) -> None:
    """生成带过程级指标（Steps / Tool Errors / 自纠错率）的 Markdown 评测看板。"""
    total = max(len(results), 1)
    passed_cnt = sum(1 for r in results if r["passed"])
    pass_rate = passed_cnt / total * 100
    avg_steps = sum(r.get("steps", 0) for r in results) / total

    # 自纠错统计：在执行过程中遇到过报错（tool_errors > 0），但最终仍成功 PASS 的题目占比
    errored_tasks = [r for r in results if r.get("tool_errors", 0) > 0]
    recovered_cnt = sum(1 for r in errored_tasks if r["passed"])
    recovery_str = (
        f"{recovered_cnt}/{len(errored_tasks)} ({recovered_cnt / len(errored_tasks) * 100:.1f}%)"
        if errored_tasks else "N/A (无工具报错)"
    )

    lines = [
        f"# BioEval-Harness v0.2 Evaluation Report (`{model_name}`)",
        "",
        f"- **Pass@1**: {passed_cnt}/{len(results)} ({pass_rate:.1f}%)",
        f"- **Avg Steps**: {avg_steps:.2f}",
        f"- **Self-Correction Recovery**: {recovery_str}",
        "",
        "| Task ID | Passed | Score | Steps | Tool Errors | Error Taxonomy | Details |",
        "| :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
    ]
    for r in results:
        lines.append(
            f"| {r['task_id']} | {'PASS' if r['passed'] else 'FAIL'} | {r['score']} | "
            f"{r.get('steps', 0)} | {r.get('tool_errors', 0)} | `{r['error_type']}` | {r['details']} |"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BioEval-Harness v0.2 benchmark.")
    parser.add_argument("--tasks", default="tasks/bio_tasks.json")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--no-self-correction", action="store_true", help="工具报错时终止当前题，不向模型回传报错")
    parser.add_argument("--report-tag", help="报告与轨迹共用的文件名标签")
    parser.add_argument("--dry-run", action="store_true", help="离线验证沙盒与判分管线，不调用外部 API")
    args = parser.parse_args()

    project_root = str(Path(__file__).resolve().parent)
    tasks = json.loads((Path(project_root) / args.tasks).read_text(encoding="utf-8"))
    default_tag = args.model
    if args.dry_run:
        default_tag = "dry-run-demo" if Path(args.tasks).name == "bio_tasks.json" else f"dry-run-{Path(args.tasks).stem}"
    tag = args.report_tag or default_tag + ("_no_sc" if args.no_self_correction else "")
    if Path(tag).name != tag or tag in (".", ".."):
        parser.error("标签不能包含路径，模型名含 / 时请指定 --report-tag")

    if args.dry_run:
        results = run_dry_run(tasks, project_root, enable_self_correction=not args.no_self_correction)
        model_tag = "dry-run-demo" if tag == "dry-run-demo" else f"dry-run 模拟答案，无 API 调用 | {tag}"
    else:
        from src.agent_harness import run_agent_on_task
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
        if not api_key:
            raise ValueError("请先设置环境变量 OPENAI_API_KEY（或先用 --dry-run 本地试跑）。")
        results = []
        for task in tasks:
            ans, traj = run_agent_on_task(task, model=args.model, api_key=api_key, base_url=base_url,
                                          project_root=project_root, enable_self_correction=not args.no_self_correction)
            res = verify_task_output(task, ans, traj)
            res["steps"] = _count_steps(traj)
            results.append(res)
            traj_path = Path(project_root) / "outputs" / f"{tag}_{task['task_id']}_trajectory.json"
            traj_path.parent.mkdir(parents=True, exist_ok=True)
            record = {"task_id": task["task_id"], "model": args.model, "prompt": task["prompt"],
                      "report_tag": tag, "enable_self_correction": not args.no_self_correction,
                      "result": res, "trajectory": traj}
            traj_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        model_tag = f"{args.model} | self-correction={'off' if args.no_self_correction else 'on'}"

    report_path = Path(project_root) / "outputs" / f"report_{tag}.md"
    write_markdown_report(model_tag, results, report_path)
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
