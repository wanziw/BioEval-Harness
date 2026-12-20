"""Offline regression tests. Temporary files stay under the repository root."""

import json
import re
import tempfile
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from src.agent_harness import run_agent_on_task
from src.diagnose import clean_messages, diagnose
from src.synth_task import synthesize_benchmark
from src.verifier import verify_task_output

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "tasks/bioeval_v1_32.json"
TASKS = json.loads(BANK.read_text(encoding="utf-8"))


def exact_bh(table, probe):
    # Independent reference: enumerate all 924 allocations of six out of twelve ranks.
    null = [abs(sum(choice) - 33) for choice in combinations(range(12), 6)]
    p = {}
    for gene, group in table.groupby("gene_id"):
        ranks = group.fpkm.rank() - 1
        observed = abs(ranks[group.condition == "Treatment"].sum() - 33)
        p[gene] = sum(x >= observed for x in null) / len(null)
    q = {}
    minimum = 1.0
    for rank, gene in reversed(list(enumerate(sorted(p, key=p.get), 1))):
        minimum = min(minimum, p[gene] * len(p) / rank)
        q[gene] = minimum
    return dict(
        raw_significant_count=sum(x < 0.05 for x in p.values()),
        significant_genes=sorted(g for g in q if q[g] < 0.05),
        target_q=round(q[probe], 6),
        min_q=round(minimum, 6),
    )


def recompute(task):
    paths = task["data_files"]
    table = pd.read_csv(ROOT / paths[0])
    prompt = task["prompt"]
    if task["category"] == "stat_fdr_verification":
        return exact_bh(table, re.search(r"Sim\d+G\d+", prompt).group())
    if task["category"] == "dual_id_mapping":
        expr = pd.read_csv(ROOT / paths[1])
        query, key = ("rap_id", "msu_id") if "msu_id" in expr else ("msu_id", "rap_id")
        joined = expr.merge(table, on=key, validate="many_to_one")
        selected = joined[joined[query].map(lambda x: x in prompt)]
        m = selected.groupby("condition").fpkm.mean()
        return {
            key: selected[key].unique().item(),
            "control_mean": round(m.Control, 2),
            "treatment_mean": round(m.Treatment, 2),
            "mean_fc": round(m.Treatment / m.Control, 2),
        }
    if task["category"] == "dirty_qc_cleaning":
        clean = table.drop_duplicates("sample_id").query("fpkm >= 0").copy()
        clean["condition"] = clean.condition.str.title()
        stress = re.search(r"仅在 (\w+) 下", prompt).group(1)
        m = clean[clean.stress_type.str.title() == stress].groupby("condition").fpkm.median()
        return dict(
            valid_sample_count=len(clean),
            dropped_row_count=len(table) - len(clean),
            control_median=m.Control,
            treatment_median=m.Treatment,
            median_fc=round(m.Treatment / m.Control, 2),
        )
    cohorts = pd.concat([table, pd.read_csv(ROOT / paths[1])], keys=paths)
    valid = cohorts[cohorts.qc_status == "QC_PASSED"]
    fc = valid.Treatment / valid.Control
    return dict(
        selected_file=fc.idxmax()[0],
        top_upregulated_gene=valid.loc[fc.idxmax()].gene_id,
        top_fold_change=round(float(fc.max()), 2),
    )


class BenchmarkTests(unittest.TestCase):
    def test_reproducible(self):
        counts = Counter(t["category"] for t in TASKS)
        self.assertEqual(
            counts,
            dict.fromkeys(
                ["dual_id_mapping", "stat_fdr_verification", "dirty_qc_cleaning", "decoy_file_trap"], 8
            ),
        )
        self.assertEqual(len({t["task_id"] for t in TASKS}), 32)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = synthesize_benchmark(32, 42, False, Path(tmp))
            self.assertEqual(path.read_bytes(), BANK.read_bytes())
            for task in TASKS:
                self.assertEqual(
                    set(task["rubric"]), {"hard_verification", "qc_process_checks", "penalty_rules"}
                )
                self.assertTrue(all(task["rubric"].values()))
                self.assertGreater(task["numeric_tolerance"], 0)
                for f in task["data_files"]:
                    self.assertEqual((ROOT / f).read_bytes(), (Path(tmp) / f).read_bytes())

    def test_answers(self):
        for task in TASKS:
            with self.subTest(task=task["task_id"]):
                answer = recompute(task)
                self.assertEqual(answer.keys(), task["expected_json"].keys())
                for k, v in answer.items():
                    if isinstance(v, float):
                        self.assertAlmostEqual(v, task["expected_json"][k], places=7)
                    else:
                        self.assertEqual(v, task["expected_json"][k])

    def test_decoy_requires_listing(self):
        task = TASKS[3]
        answer = json.dumps(task["expected_json"])
        self.assertFalse(verify_task_output(task, answer, [])["passed"])
        calls = [
            dict(step=i, tool=name, type="tool_result", exit_code=0)
            for i, name in enumerate(["list_workspace_files", "run_python"], 1)
        ]
        self.assertTrue(verify_task_output(task, answer, calls)["passed"])
        self.assertFalse(verify_task_output(task, answer, calls[::-1])["passed"])

    @patch("openai.OpenAI")
    def test_no_self_correction(self, client):
        create = client.return_value.chat.completions.create
        function = SimpleNamespace(
            name="run_python", arguments=json.dumps({"code": "raise ValueError('test')"})
        )
        call = SimpleNamespace(id="test", function=function)
        for enabled in (False, True):
            create.reset_mock()
            create.side_effect = [
                SimpleNamespace(choices=[SimpleNamespace(message=msg)])
                for msg in (Mock(tool_calls=[call]), Mock(tool_calls=[], content="{}"))
            ]
            answer, traj = run_agent_on_task(
                TASKS[0], "mock", "unused", "unused", str(ROOT), enable_self_correction=enabled
            )
            self.assertEqual(create.call_count, 2 if enabled else 1)
            messages = create.call_args.kwargs["messages"]
            self.assertEqual(any(m.get("role") == "tool" for m in messages), enabled)
            if not enabled:
                self.assertEqual(verify_task_output(TASKS[0], answer, traj)["error_type"], "TOOL_ERROR")

    def test_clean_parallel_calls(self):
        events = []
        for name in ("list_workspace_files", "run_python"):
            args = {} if name == "list_workspace_files" else {"code": "print(1)"}
            events.append(dict(step=1, type="tool_call", tool=name, args=args))
            events.append(dict(step=1, type="tool_result", tool=name, exit_code=0))
        events.append(dict(step=2, type="final_answer", content='{"value":1}'))
        messages = clean_messages("test", events)
        self.assertEqual(
            [m["role"] for m in messages], ["system", "user", "assistant", "tool", "tool", "assistant"]
        )
        self.assertEqual(
            [c["id"] for c in messages[2]["tool_calls"]], [m["tool_call_id"] for m in messages[3:5]]
        )
        events[1]["exit_code"] = 1
        self.assertIsNone(clean_messages("test", events))

    def test_failure_prefixes(self):
        drift = "NUMERIC_OR_STAT_METHOD_DRIFT"
        cases = [
            (dict(type="tool_error"), "TOOL_ERROR"),
            (dict(type="tool_result", exit_code=-1), "TOOL_ERROR"),
            (dict(type="final_answer", content="broken"), "FORMAT_ERROR"),
            (
                dict(type="tool_result", stdout=json.dumps(dict(TASKS[0]["expected_json"], mean_fc=-1))),
                drift,
            ),
            (
                dict(type="final_answer", content=json.dumps(dict(TASKS[0]["expected_json"], mean_fc=-1))),
                drift,
            ),
        ]
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            src, dst = Path(tmp), Path(tmp) / "exports"
            for i, (event, cause) in enumerate(cases):
                events = [
                    dict(step=1, type="tool_result", exit_code=0),
                    dict(step=2, **event),
                    dict(step=3, type="tool_error"),
                ]
                record = dict(
                    task_id=TASKS[0]["task_id"],
                    trajectory=events,
                    result=dict(passed=False, error_type=cause, details="test"),
                )
                (src / f"mock_{i}_V1-001_trajectory.json").write_text(json.dumps(record))
            diagnose(src, dst)
            rows = (dst / "dpo_failed_manifest.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), len(cases))
            for i, line in enumerate(rows):
                row = json.loads(line)
                self.assertEqual(row["model"], f"mock_{i}")
                self.assertEqual(row["failure_onset_step"], 2)
                self.assertEqual(row["failure_onset_type"], cases[i][1])
                self.assertEqual(len(row["trajectory"]), 2)
