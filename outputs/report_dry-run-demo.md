# BioEval-Harness v0.2 Evaluation Report (`dry-run-demo`)

- **Pass@1**: 3/4 (75.0%)
- **Avg Steps**: 1.50
- **Self-Correction Recovery**: 1/1 (100.0%)

| Task ID | Passed | Score | Steps | Tool Errors | Error Taxonomy | Details |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| BIO-001 | PASS | 1.0 | 1 | 0 | `NONE` | 全部字段校验通过 |
| BIO-002 | FAIL | 0.75 | 1 | 0 | `NUMERIC_OR_STAT_METHOD_DRIFT` | heat_species_median_ratio: 期望 1.74 (±0.1), 实际 2.95 |
| BIO-003 | PASS | 1.0 | 3 | 1 | `NONE` | 全部字段校验通过 |
| BIO-004 | PASS | 1.0 | 1 | 0 | `NONE` | 全部字段校验通过 |
