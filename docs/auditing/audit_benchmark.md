# Evaluation Harness for GPU Investigator v3, v4 and v5

This additive benchmark introduces a 50 item, initially labeled, offline causal claim dataset and reproducible evaluation outputs. The label annotations are preliminary, not independent truth. See `benchmarks/README.md` for the label rubric, examples and limitations.

## Commands

```powershell
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark evaluate --split all
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark evaluate --split holdout --output evaluation_results/causal_holdout
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark compare
& .\.venv\Scripts\python.exe -m pytest tests/test_audit_benchmark.py -q
```

The offline commands do not call Ollama, Docker, the Operations API or MLflow and do not modify any job or remediation state. They use standard library Python and the existing v5 audit module.

The version comparison reproduces observed prior reports with missing timing/token fields explicitly null. To make new latency measurements, follow the opt in live capture instructions in `benchmarks/README.md`.

**Research limitation:** The initial corpus is a functional regression fixture. Independent annotation, more incidents, calibrated inter reviewer agreement, and frozen evidence are required before treating the metrics as meaningful diagnostic accuracy.

