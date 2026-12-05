import json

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


def test_a_pop_is_sent_with_its_name_and_without_one_when_unset():
    named = Pop(name="people-counter", components=[])
    assert named.model_dump()["name"] == "people-counter"
    assert json.loads(named.model_dump_json())["name"] == "people-counter"
    unnamed = Pop(components=[])
    assert "name" not in unnamed.model_dump()
    assert "name" not in json.loads(unnamed.model_dump_json())
    assert Pop.model_validate(named.model_dump()) == named


@pytest.mark.parametrize("name, message", [
    ("x" * 129, "at most 128 characters"),
    ("people/counter", "no '/'"),
    ("people\ncounter", "no control characters"),
    ("people\x7fcounter", "no control characters"),
])
def test_a_pop_name_the_server_refuses_is_refused(name: str, message: str):
    with pytest.raises(ValidationError, match=message):
        Pop(name=name, components=[])
    Pop(name="x" * 128, components=[])
