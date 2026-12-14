import pytest
from neuralx_agent.core import profile_dataset, create_experiment_plan, validate_experiment_plan

def sample():
    return {"objective":"Predict equipment failure","task_type":"classification",
            "dataset":{"name":"sensor-data","features":["temperature","vibration"],"target":"failure","row_count":1200},
            "candidate_models":["Logistic Regression","Random Forest"],
            "metrics":["F1","Recall"],"split_strategy":"stratified train/validation/test","random_seed":42}

def test_profile_counts_supplied_features():
    result = profile_dataset(sample()["dataset"])
    assert result["feature_count"] == 2 and result["metadata_only"]

def test_plan_is_marked_not_executed():
    plan = create_experiment_plan(sample())
    assert plan["status"] == "planned_not_executed"
    assert len(plan["steps"]) == 6

def test_valid_plan_passes():
    assert validate_experiment_plan(create_experiment_plan(sample()))["valid"]

def test_missing_seed_warns():
    request = sample()
    request.pop("random_seed")
    result = validate_experiment_plan(create_experiment_plan(request))
    assert any("Random seed" in warning for warning in result["warnings"])

def test_invalid_task_type_rejected():
    request = sample()
    request["task_type"] = "magic"
    with pytest.raises(ValueError):
        create_experiment_plan(request)

def test_missing_required_plan_field_fails():
    plan = create_experiment_plan(sample())
    plan["metrics"] = []
    assert not validate_experiment_plan(plan)["valid"]
