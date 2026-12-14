import argparse, json
from pathlib import Path
from .core import create_experiment_plan, validate_experiment_plan

def main():
    parser = argparse.ArgumentParser(description="Create and validate an ML experiment plan.")
    parser.add_argument("--input", required=True, help="JSON experiment request")
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    parser.add_argument("--output")
    args = parser.parse_args()
    request = json.loads(Path(args.input).read_text(encoding="utf-8"))
    plan = create_experiment_plan(request)
    plan["validation"] = validate_experiment_plan(plan)
    if args.format == "json":
        output = json.dumps(plan, indent=2)
    else:
        lines = ["# NeuralX Experiment Plan", "", f"**Objective:** {plan['objective']}",
                 f"**Task type:** {plan['task_type']}", f"**Dataset:** {plan['dataset_profile']['name']}",
                 f"**Status:** {plan['status']}", "", "## Candidate models",
                 *[f"- {m}" for m in plan["candidate_models"]],
                 "", "## Evaluation metrics", *[f"- {m}" for m in plan["metrics"]],
                 "", "## Execution checklist", *[f"- {s['id']}: {s['description']}" for s in plan["steps"]],
                 "", "## Validation", f"- Valid: {plan['validation']['valid']}",
                 *[f"- Warning: {w}" for w in plan["validation"]["warnings"]], ""]
        output = "\n".join(lines)
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"Experiment plan written to {args.output}")
    else:
        print(output)

if __name__ == "__main__":
    main()
