# NeuralX Agent

NeuralX is a deterministic ML experiment-planning assistant. It organizes user-provided dataset metadata and creates a reproducible experiment checklist.

## Features
- Validate and normalize dataset metadata.
- Create ML experiment plans from task type and objective.
- Preserve model candidates, metrics, split strategy, and random seed.
- Validate plan completeness and flag missing information.
- Export JSON or Markdown reports.

## Limits
This version does not load raw datasets, train models, tune hyperparameters, or calculate metrics. It plans experiments; it does not execute them.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
PYTHONPATH=src python -m neuralx_agent.cli --input examples/ml_request.json --format markdown --output experiment_plan.md
```

## Test and validate
```bash
PYTHONPATH=src pytest -q
python verification/readiness_audit.py
python verification/security_audit.py
opengap validate -d .
```
