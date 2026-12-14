# NeuralX Agent — Implementation Explainability

## Decision and Reasoning
The implementation in `src/neuralx_agent/core.py` uses deterministic rules. `profile_dataset()` validates supplied dataset metadata and reports the provided row count, feature names, target name, and missing-value summary when those values are supplied; it does not calculate statistics from an actual data file. `create_experiment_plan()` maps a user-stated ML task type to a predefined checklist and preserves the requested model candidates, metrics, split strategy, and random seed. `validate_experiment_plan()` checks required fields and flags missing reproducibility details. It does not train or select a model based on measured performance.

## Inputs and Data Sources
The CLI in `src/neuralx_agent/cli.py` accepts a JSON file containing task and dataset metadata. The expected fields include task type, objective, dataset name, feature names, target name, row count, missing-value summary, candidate models, evaluation metrics, split strategy, and random seed. All information must be supplied by the user in the input JSON. NeuralX does not load external datasets, browse the web, access remote repositories, or use hidden data.

## Implementation and Outputs
`profile_dataset()` returns a normalized dataset metadata profile and a list of missing metadata fields. `create_experiment_plan()` returns an ordered experiment checklist with the user's task details and reproducibility settings. `validate_experiment_plan()` checks required fields and returns validation errors and warnings. The CLI writes the profile, plan, and validation report as JSON or Markdown. Tool interfaces are described in `tools/`, and the reproducible workflow is documented in `skills/reproducible-ml-workflow/SKILL.md`.

## Limits and Known Issues
NeuralX does not read raw CSV or image files, perform preprocessing, train models, tune hyperparameters, calculate metrics, or verify data quality from actual records. Dataset profiling is limited to metadata supplied by the user. The task-to-checklist mapping is rule-based and does not provide expert model selection. Potential leakage checks are reminders for human review, not automated proof. No training results, external framework exports, or visas are claimed.
