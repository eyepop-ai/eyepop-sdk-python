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


def test_pop_reads_the_legacy_tracing_component_the_builtin_pops_carry():
    pop = Pop.model_validate(
        {
            "components": [
                {
                    "type": "inference",
                    "ability": "eyepop.person:latest",
                    "forward": {
                        "operator": {"type": "crop"},
                        "targets": [{"type": "tracing", "reidModel": "eyepop.person.reid:latest"}],
                    },
                }
            ]
        }
    )

    tracing = pop.model_dump(exclude_none=True)["components"][0]["forward"]["targets"][0]
    assert tracing == {"type": "tracing", "reidModel": "eyepop.person.reid:latest"}


def test_pop_reads_a_forward_operator_that_names_no_type():
    pop = Pop.model_validate(
        {
            "components": [
                {
                    "type": "inference",
                    "ability": "eyepop.common-objects:latest",
                    "forward": {"operator": {"includeClasses": ["person"]}, "targets": []},
                }
            ]
        }
    )

    operator = pop.model_dump(exclude_none=True)["components"][0]["forward"]["operator"]
    assert operator == {"includeClasses": ["person"]}


def test_a_select_operator_still_requires_its_select_block():
    with pytest.raises(ValidationError):
        Pop.model_validate(
            {
                "components": [
                    {
                        "type": "inference",
                        "ability": "eyepop.common-objects:latest",
                        "forward": {"operator": {"type": "select_crop"}, "targets": []},
                    }
                ]
            }
        )
