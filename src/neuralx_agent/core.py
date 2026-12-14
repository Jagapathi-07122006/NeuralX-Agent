"""Deterministic dataset metadata profiling and ML experiment planning."""
from __future__ import annotations
from typing import Any

TASK_TYPES = {"classification", "regression", "clustering", "forecasting", "other"}
REQUIRED_PLAN_FIELDS = ("objective", "task_type", "dataset", "candidate_models", "metrics", "split_strategy")

def profile_dataset(metadata: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise ValueError("Dataset metadata must be an object")
    required = ("name", "features", "target")
    missing = [field for field in required if field not in metadata or metadata[field] in (None, "", [])]
    features = metadata.get("features", [])
    if not isinstance(features, list) or any(not isinstance(x, str) or not x.strip() for x in features):
        raise ValueError("features must be a list of non-empty strings")
    row_count = metadata.get("row_count")
    if row_count is not None and (not isinstance(row_count, int) or isinstance(row_count, bool) or row_count < 0):
        raise ValueError("row_count must be a non-negative integer")
    return {
        "name": metadata.get("name"),
        "row_count": row_count,
        "feature_count": len(features),
        "features": features,
        "target": metadata.get("target"),
        "missing_value_summary": metadata.get("missing_value_summary", "not supplied"),
        "missing_metadata": missing,
        "metadata_only": True,
    }

def create_experiment_plan(request: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise ValueError("Experiment request must be an object")
    task_type = request.get("task_type", "other")
    if task_type not in TASK_TYPES:
        raise ValueError(f"task_type must be one of: {', '.join(sorted(TASK_TYPES))}")
    dataset = request.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be an object")
    profile = profile_dataset(dataset)
    objective = request.get("objective", "")
    models = request.get("candidate_models", [])
    metrics = request.get("metrics", [])
    split = request.get("split_strategy", "")
    if not isinstance(models, list) or any(not isinstance(x, str) for x in models):
        raise ValueError("candidate_models must be a list of strings")
    if not isinstance(metrics, list) or any(not isinstance(x, str) for x in metrics):
        raise ValueError("metrics must be a list of strings")
    steps = [
        "Confirm dataset provenance, permissions, and target definition.",
        "Inspect class balance, missing values, duplicates, and potential leakage.",
        "Establish the stated train/validation/test split strategy.",
        "Build a simple baseline before evaluating candidate models.",
        "Evaluate using the specified metrics and record uncertainty.",
        "Document limitations and preserve the experiment configuration.",
    ]
    return {
        "objective": objective,
        "task_type": task_type,
        "dataset_profile": profile,
        "candidate_models": models,
        "metrics": metrics,
        "split_strategy": split,
        "random_seed": request.get("random_seed"),
        "steps": [{"id": f"step-{i}", "description": step} for i, step in enumerate(steps, 1)],
        "status": "planned_not_executed",
    }

def validate_experiment_plan(plan: dict[str, Any]) -> dict[str, Any]:
    errors, warnings = [], []
    if not isinstance(plan, dict):
        return {"valid": False, "errors": ["Plan must be an object"], "warnings": []}
    for field in REQUIRED_PLAN_FIELDS:
        if field not in plan or plan[field] in (None, "", []):
            errors.append(f"Missing required field: {field}")
    if plan.get("task_type") not in TASK_TYPES:
        errors.append("Invalid or missing task_type")
    if plan.get("random_seed") is None:
        warnings.append("Random seed is not specified; exact reproducibility may be limited.")
    profile = plan.get("dataset_profile", {})
    if profile.get("missing_metadata"):
        warnings.append("Dataset metadata is incomplete: " + ", ".join(profile["missing_metadata"]))
    if not plan.get("steps"):
        errors.append("Experiment plan has no steps")
    return {"valid": not errors, "errors": errors, "warnings": warnings}
