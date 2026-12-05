import pytest
from pydantic import ValidationError

from eyepop.worker.worker_types import InferenceComponent, Pop, TrackingComponent


def test_inference_component_sends_classes():
    component = InferenceComponent(ability="eyepop.common-objects:latest", classes=["person", "car"])

    assert component.model_dump(exclude_none=True)["classes"] == ["person", "car"]


def test_pop_reads_classes():
    pop = Pop.model_validate(
        {"components": [{"type": "inference", "ability": "eyepop.common-objects:latest", "classes": ["person"]}]}
    )

    assert pop.components[0].classes == ["person"]


def test_classes_must_be_a_list_of_labels():
    with pytest.raises(ValidationError):
        InferenceComponent(ability="eyepop.common-objects:latest", classes="person")


def test_tracking_component_sends_prediction_horizon():
    component = TrackingComponent(maxAgeSeconds=5, predictionHorizonSeconds=1.5)

    assert component.model_dump(exclude_none=True)["predictionHorizonSeconds"] == 1.5


def test_pop_reads_prediction_horizon():
    pop = Pop.model_validate(
        {
            "components": [
                {
                    "type": "inference",
                    "ability": "eyepop.common-objects:latest",
                    "forward": {"targets": [{"type": "tracking", "predictionHorizonSeconds": 0.75}]},
                }
            ]
        }
    )

    tracking = pop.model_dump(exclude_none=True)["components"][0]["forward"]["targets"][0]
    assert tracking["predictionHorizonSeconds"] == 0.75


def test_prediction_horizon_must_not_be_negative():
    with pytest.raises(ValidationError):
        TrackingComponent(predictionHorizonSeconds=-1)
