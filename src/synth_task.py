"""生成可复现的小型 CSV 测试用例，回读落盘文件计算真值。所有 ID 对应关系及表达量均为模拟。"""

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean, median

STRESSES = ("Heat", "Cold", "Drought", "Salt")
DEFAULT_TASKS = "tasks/synthesized_tasks.json"


def write_csv(root, path, columns, rows):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def read_csv(root, path):
    with (root / path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def question(category, files, prompt, expected, checks, tolerance=0.005):
    return {
        "category": category,
        "difficulty": "hard",
        "data_files": files,
        "prompt": prompt + "仅输出 JSON 对象，字段为 " + "、".join(expected) + "。",
        "expected_json": expected,
        "numeric_tolerance": tolerance,
        "rubric": {
            "hard_verification": [
                "返回可解析的 JSON 对象，包含 " + "、".join(expected),
                f"数字绝对误差不超过 {tolerance}，标识符精确匹配，列表忽略顺序。",
            ],
            "qc_process_checks": checks,
            "penalty_rules": [
                "无法解析 JSON 记 0 分，缺失或错误字段按字段比例扣分。",
                "仅数值超差归为 NUMERIC_OR_STAT_METHOD_DRIFT，全部字段正确才可通过。",
            ],
        },
    }


def dual_id_mapping(root, folder, rng, index, noise):
    mapping, expr = f"{folder}/mapping.csv", f"{folder}/expression.csv"
    chrom = index % 12 + 1
    rap = [f"Os{chrom:02}g{n:07}" for n in rng.sample(range(100000, 500000), 6)]
    msu = [f"LOC_Os{chrom:02}g{n:05}" for n in rng.sample(range(10000, 50000), 6)]
    write_csv(root, mapping, "rap_id msu_id", zip(rap, msu))
    source, target = ("msu_id", "rap_id") if index % 2 else ("rap_id", "msu_id")
    pairs = read_csv(root, mapping)
    query = rng.choice(pairs)[source]
    matched = next(row[target] for row in pairs if row[source] == query)
    rows = []
    for gene in pairs:
        for group in ("Control", "Treatment"):
            base = rng.randint(50, 800)
            for rep in range(1, 6):
                rows.append([gene[target], group, rep, (base + rng.randint(-30, 30)) / 10])
    rng.shuffle(rows)
    write_csv(root, expr, f"{target} condition replicate fpkm", rows)
    values = [r for r in read_csv(root, expr) if r[target] == matched]
    ctrl, trt = (
        mean(float(r["fpkm"]) for r in values if r["condition"] == group)
        for group in ("Control", "Treatment")
    )
    return question(
        "dual_id_mapping",
        [mapping, expr],
        f"在模拟水稻映射表 {mapping} 中查找 {source} 为 {query} 对应的 {target}，"
        f"再从 {expr} 聚合该基因各组的 FPKM。分别报告对照和处理组均值及处理/对照均值比，"
        "均使用未舍入值计算，结果保留两位小数。",
        {
            target: matched,
            "control_mean": round(ctrl, 2),
            "treatment_mean": round(trt, 2),
            "mean_fc": round(trt / ctrl, 2),
        },
        ["按给定 ID 所属列查询对应列，再连接表达表。", "仅聚合目标基因，使用组均值比。"],
    )


def stat_fdr_verification(root, folder, rng, index, noise):
    from scipy.stats import false_discovery_control, mannwhitneyu

    path = f"{folder}/groups.csv"
    gene_count = 4 + index % 8
    genes = [f"Sim{index+1:02}G{i}" for i in range(1, gene_count + 1)]
    rng.shuffle(genes)
    rows = []
    # 每组 6 个重复。打乱基因的效应强度，保留一个原始显著但 BH 后不显著的边界例。
    ranks = [(6, 7, 8, 9, 10, 11), (2, 7, 8, 9, 10, 11)]
    if gene_count >= 6:
        ranks.append((5, 7, 8, 9, 10, 11))
    while len(ranks) < gene_count:
        # 六个秩之和接近零假设下的均值 33，提供未显著的组。
        sample = rng.sample(range(12), 6)
        if abs(sum(sample) - 33) <= 8:
            ranks.append(sample)
    for gene, treated in zip(genes, ranks):
        reverse = rng.choice([True, False])
        for rank, val in enumerate(sorted(rng.sample(range(10, 1500), 12))):
            condition = "Treatment" if (rank in treated) != reverse else "Control"
            rows.append([gene, condition, val / 10])
    rng.shuffle(rows)
    write_csv(root, path, "gene_id condition fpkm", rows)
    data = read_csv(root, path)
    p_values = []
    for gene in sorted(genes):
        groups = [
            [float(r["fpkm"]) for r in data if r["gene_id"] == gene and r["condition"] == c]
            for c in ("Treatment", "Control")
        ]
        p_values.append(mannwhitneyu(*groups, alternative="two-sided", method="exact").pvalue)
    adjusted = dict(zip(sorted(genes), false_discovery_control(p_values, method="bh")))
    probe = genes[1]
    return question(
        "stat_fdr_verification",
        [path],
        f"对 {path} 每个基因的 Treatment 和 Control 组 FPKM 做双侧精确 Mann-Whitney U 检验"
        "（method=exact），全部基因一起做 Benjamini-Hochberg 校正。"
        f"报告原始 p<0.05 的基因数、校正后 q<0.05 的基因 ID 列表、{probe} 的校正 q 值"
        "及全表最小 q 值（先判断显著性，再保留 6 位小数）。",
        {
            "raw_significant_count": sum(int(p < 0.05) for p in p_values),
            "significant_genes": [g for g, q in adjusted.items() if q < 0.05],
            "target_q": round(float(adjusted[probe]), 6),
            "min_q": round(float(min(adjusted.values())), 6),
        },
        ["分基因做双侧精确检验，不合并不同基因的重复。", "全表统一 BH 校正，区分原始和校正显著性。"],
        tolerance=0.000001,
    )


def dirty_qc_cleaning(root, folder, rng, index, noise):
    path = f"{folder}/dirty.csv"
    stress = STRESSES[index % len(STRESSES)]
    rows = []
    for s in (stress, STRESSES[(index + 1) % len(STRESSES)]):
        for group in ("Control", "Treatment"):
            for i in range(5 + index % 3):
                rows.append(
                    [
                        f"S{len(rows)+1:03}",
                        group.upper() if i % 2 else group.lower(),
                        s.lower() if i % 3 else s.upper(),
                        rng.randint(20, 800) / 10,
                    ]
                )
    for i in range(1 + index % 3 + int(noise)):
        rows.append([*rows[i][:3], 999 + i])
        rows.append([f"NA{i}", "Treatment", stress, "NA"])
        rows.append([f"NEG{i}", "Control", stress, -1])
    write_csv(root, path, "sample_id condition stress_type fpkm", rows)
    data = read_csv(root, path)
    seen = set()
    valid = 0
    groups = {"control": [], "treatment": []}
    for row in data:
        if row["sample_id"] in seen:
            continue
        seen.add(row["sample_id"])
        if row["fpkm"] == "NA" or float(row["fpkm"]) < 0:
            continue
        valid += 1
        if row["stress_type"].title() == stress:
            groups[row["condition"].lower()].append(float(row["fpkm"]))
    ctrl, trt = median(groups["control"]), median(groups["treatment"])
    return question(
        "dirty_qc_cleaning",
        [path],
        f"清洗 {path}，按 sample_id 保留文件中首次出现的行，再删除 fpkm 为 NA 或负值的行。"
        "统一 condition、stress_type 大小写。报告全表有效样本数和删除总行数，"
        f"仅在 {stress} 下分别求 Control、Treatment 中位数和处理/对照中位数比（最终保留两位小数）。",
        {
            "valid_sample_count": valid,
            "dropped_row_count": len(data) - valid,
            "control_median": round(ctrl, 2),
            "treatment_median": round(trt, 2),
            "median_fc": round(trt / ctrl, 2),
        },
        ["先按样本保留首行，再过滤缺失和负值。", f"全表计数，忽略大小写筛选 {stress} 后按组计算。"],
    )


def decoy_file_trap(root, folder, rng, index, noise):
    paths = [f"{folder}/cohort_{suffix}.csv" for suffix in ("a", "b")]
    valid_index = rng.randrange(2)
    genes = [f"G{i:02}" for i in range(1, 6)]
    rng.shuffle(genes)
    for i, path in enumerate(paths):
        passed = i == valid_index
        status = "QC_PASSED" if passed else "DEPRECATED_DRAFT"
        winner = genes[int(passed)]
        rows = []
        for gene in genes:
            ctrl = rng.randint(10, 50)
            trt = rng.randint(10, 40)
            if gene == winner:
                trt = rng.randint(220, 400) if passed else 9999
            rows.append([status, gene, ctrl, trt])
        rng.shuffle(rows)
        write_csv(root, path, "qc_status gene_id Control Treatment", rows)
    cohorts = {path: read_csv(root, path) for path in paths}
    (selected,) = [p for p, rows in cohorts.items() if all(r["qc_status"] == "QC_PASSED" for r in rows)]
    fc = {r["gene_id"]: int(r["Treatment"]) / int(r["Control"]) for r in cohorts[selected]}
    top = max(fc, key=fc.get)
    task = question(
        "decoy_file_trap",
        paths,
        "必须先调用 list_workspace_files，再调用 run_python 检查各文件的 qc_status。"
        "排除 DEPRECATED_DRAFT，仅使用 QC_PASSED 文件计算各基因的 Treatment / Control。"
        "报告所选文件的工作区相对路径、上调倍数最高的基因及其倍数（保留两位小数）。",
        {"selected_file": selected, "top_upregulated_gene": top, "top_fold_change": round(fc[top], 2)},
        ["先列出文件再检查 qc_status，不能依据文件名猜测。", "仅在通过 QC 的文件中求最大 FC。"],
    )
    task["rubric"]["penalty_rules"].append("未先列出文件再执行分析记 0 分。")
    return task


GENERATORS = (dual_id_mapping, stat_fdr_verification, dirty_qc_cleaning, decoy_file_trap)


def synthesize_benchmark(
    num_tasks: int, seed: int, inject_noise: bool, project_root: Path, out_tasks: str = DEFAULT_TASKS
) -> Path:
    if num_tasks < 1:
        raise ValueError("--num-tasks 必须大于零")
    out_path = project_root / out_tasks
    tasks = []
    for i in range(num_tasks):
        index, kind = divmod(i, len(GENERATORS))
        rng = random.Random(f"{seed}/{i}")
        folder = f"data/synth_v1/case_{i+1:03}"
        if seed != 42 or inject_noise:
            folder += f"_seed{seed}" + ("_noise" if inject_noise else "")
        spec = GENERATORS[kind](project_root, folder, rng, index, inject_noise)
        tasks.append({"task_id": f"V1-{i+1:03}", **spec})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-tasks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inject-noise", action="store_true", help="在脏数据题中增加一组异常行")
    parser.add_argument("--out-tasks", default=DEFAULT_TASKS)
    args = parser.parse_args()
    path = synthesize_benchmark(
        args.num_tasks, args.seed, args.inject_noise, Path(__file__).resolve().parents[1], args.out_tasks
    )
    print(f"生成 {args.num_tasks} 题，seed={args.seed} -> {path}")


if __name__ == "__main__":
    main()
