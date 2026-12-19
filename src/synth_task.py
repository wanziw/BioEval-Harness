"""
synth_task.py — 程序化生信评测题包与 Rubric 自动合成管线（Programmatic Task & Rubric Synthesizer）

【大白话理解】
为什么大厂（如阿里 AIData、AI4S 创业团队）都强调「合成数据管线（Synthetic Data Pipeline）」？
因为靠博士人工一道一道出题太慢了！而且手算标准答案容易算错。
这个脚本演示工业界最经典的「程序化反向合成（Code-First Synthesis）」思路：
1. 先用带随机种子的 Python 代码批量生成逼真的多基因表达矩阵 CSV（可选注入重复行/NA/负值噪声）；
2. 直接用确定性 Python 算法算出 100% 精准无幻觉的标准答案 expected_json；
3. 自动拼装题目 Prompt 与三层结构化评分标准（Rubric：硬校验项 / 质控检查项 / 扣分规则）；
4. 一键输出可直接喂给 run_eval.py 评测（或用于 SFT/RLVR 训练）的标准题库 JSON！
"""

import argparse
import csv
import json
import random
import statistics
from pathlib import Path
from typing import Dict, List, Tuple


STRESS_POOL = ["Heat", "Cold", "Drought", "Salt"]
SPECIES_POOL = [("Rice", "Os"), ("Wheat", "TraesCS"), ("Maize", "Zm")]


def generate_expression_csv(
    csv_path: Path,
    rng: random.Random,
    species_name: str,
    gene_prefix: str,
    stress: str,
    inject_noise: bool = True,
) -> Tuple[Dict[str, object], Dict[str, int]]:
    """生成一份模拟表达矩阵 CSV，并同步精确计算出 Ground Truth（零幻觉标准答案）。"""
    genes = [f"{gene_prefix}0{i}g00{10 + i}0" for i in range(1, 5)]
    rows: List[List[str]] = []
    clean_records: Dict[str, Dict[str, List[float]]] = {g: {"Control": [], "Treatment": []} for g in genes}

    # 为 4 个基因随机分配不同的上调倍数，保证只有一个清晰冠军基因
    multipliers = [round(rng.uniform(1.1, 2.2), 2), round(rng.uniform(2.5, 4.0), 2), round(rng.uniform(6.0, 12.0), 2), round(rng.uniform(0.6, 1.3), 2)]
    rng.shuffle(multipliers)

    sample_idx = 1
    for gene, mult in zip(genes, multipliers):
        base = rng.uniform(5.0, 15.0)
        for cond in ("Control", "Treatment"):
            for _ in range(4):
                sid = f"S{sample_idx:03d}"
                sample_idx += 1
                val = base * (mult if cond == "Treatment" else 1.0) * rng.uniform(0.92, 1.08)
                val = round(val, 2)
                rows.append([sid, species_name, gene, cond, stress, str(val)])
                clean_records[gene][cond].append(val)

    # 可选：注入真实生信常见脏数据（1 条重复 sample_id + 1 条 NA + 1 条负值 FPKM）
    noise_stats = {"duplicates": 0, "na_rows": 0, "negative_rows": 0}
    if inject_noise:
        rows.append(rows[0][:])  # 重复行
        noise_stats["duplicates"] = 1
        rows.append([f"S{sample_idx:03d}", species_name, genes[0], "Treatment", stress, "NA"])
        sample_idx += 1
        noise_stats["na_rows"] = 1
        rows.append([f"S{sample_idx:03d}", species_name, genes[1], "Control", stress, "-4.25"])
        noise_stats["negative_rows"] = 1

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "species", "gene_id", "condition", "stress_type", "fpkm"])
        w.writerows(rows)

    # 确定性计算每个基因的中位数 Fold Change，找出最高上调基因
    fc_map = {}
    for g, grp in clean_records.items():
        fc_map[g] = round(statistics.median(grp["Treatment"]) / statistics.median(grp["Control"]), 2)
    top_gene = max(fc_map, key=lambda k: fc_map[k])

    valid_cnt = len(genes) * 8
    dropped_cnt = sum(noise_stats.values())
    expected = {
        "valid_sample_count": valid_cnt,
        "dropped_row_count": dropped_cnt,
        "top_upregulated_gene": top_gene,
        "top_median_fc": fc_map[top_gene],
    }
    return expected, noise_stats


def build_structured_rubric(inject_noise: bool, noise_stats: Dict[str, int]) -> Dict[str, List[str]]:
    """自动生成三层结构化 Rubric（对标 AI4S 数据团队质检与判分规范）。"""
    qc_items = (
        [
            f"正确按 sample_id 去重（剔除 {noise_stats['duplicates']} 条重复行）",
            f"正确过滤 NA 缺失值（{noise_stats['na_rows']} 条）与负值 FPKM（{noise_stats['negative_rows']} 条）",
        ]
        if inject_noise
        else ["确认无缺失与异常值，保留全部有效样本"]
    )
    return {
        "hard_verification": [
            "输出严格合法的 JSON，字段名与题目要求 100% 一致",
            "top_upregulated_gene 与程序化真值完全匹配",
            "top_median_fc 落在 ±0.05 数值容差区间内",
        ],
        "qc_process_checks": qc_items,
        "penalty_rules": [
            "若未清洗脏数据直接聚合导致样本数或中位数漂移，归类为 NUMERIC_OR_STAT_METHOD_DRIFT",
            "若输出非结构化纯文本导致解析失败，归类为 FORMAT_ERROR 并记 0 分",
        ],
    }


def synthesize_benchmark(num_tasks: int, seed: int, inject_noise: bool, project_root: Path) -> Path:
    rng = random.Random(seed)
    tasks = []
    for i in range(1, num_tasks + 1):
        species_name, gene_prefix = SPECIES_POOL[(i - 1) % len(SPECIES_POOL)]
        stress = STRESS_POOL[(i - 1) % len(STRESS_POOL)]
        rel_csv = f"data/synth/synth_{i:03d}_{species_name.lower()}_{stress.lower()}.csv"
        expected, noise_stats = generate_expression_csv(
            project_root / rel_csv, rng, species_name, gene_prefix, stress, inject_noise=inject_noise
        )
        qc_hint = (
            "请先执行质控清洗：按 sample_id 去重（保留首次出现），并剔除 fpkm 为 NA 或负值（< 0）的异常行。"
            if inject_noise else ""
        )
        tasks.append({
            "task_id": f"SYNTH-{i:03d}",
            "category": "synthesized_qc_and_fc",
            "difficulty": "hard" if inject_noise else "medium",
            "data_files": [rel_csv],
            "prompt": (
                f"分析 {rel_csv} 中 {species_name} 在 {stress} 胁迫下的多基因表达数据。{qc_hint}"
                "基于清洗后的有效数据，计算每个基因 Treatment 组中位数相对 Control 组中位数的 Fold Change（保留2位小数），"
                "找出上调倍数最高的基因。请以 JSON 格式输出：valid_sample_count、dropped_row_count、"
                "top_upregulated_gene、top_median_fc。"
            ),
            "expected_json": expected,
            "numeric_tolerance": 0.05,
            "rubric": build_structured_rubric(inject_noise, noise_stats),
        })

    out_path = project_root / "tasks" / "synthesized_tasks.json"
    out_path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize verifiable bioinformatics benchmark tasks & rubrics.")
    parser.add_argument("--num-tasks", type=int, default=3, help="生成的评测题目数量")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子以保证完全可复现")
    parser.add_argument("--inject-noise", action="store_true", help="是否注入重复行/NA/负值等真实脏数据")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    out_path = synthesize_benchmark(args.num_tasks, args.seed, args.inject_noise, project_root)
    print(f"成功合成 {args.num_tasks} 道带确定性真值与结构化 Rubric 的生信题包 -> {out_path}")


if __name__ == "__main__":
    main()
