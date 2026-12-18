import pytest
from pydantic import ValidationError

from eyepop.worker.worker_types import (
    InferenceComponent,
    Pop,
    Tracker,
    TrackerMode,
    TrackingComponent,
)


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


def test_tracking_component_sends_botsort_and_its_settings():
    component = TrackingComponent(tracker=Tracker.BOTSORT, maxAgeSeconds=5, matchThreshold=0.8, outputUnconfirmed=False)

    assert component.model_dump(mode="json", exclude_none=True) == {
        "type": "tracking",
        "tracker": "botsort",
        "maxAgeSeconds": 5,
        "matchThreshold": 0.8,
        "outputUnconfirmed": False,
    }


def test_pop_reads_a_tracker_and_its_settings():
    pop = Pop.model_validate(
        {
            "components": [
                {
                    "type": "inference",
                    "ability": "eyepop.common-objects:latest",
                    "forward": {
                        "targets": [{"type": "tracking", "tracker": "botsort", "trackHighThreshold": 0.5, "useEmbeddings": True}]
                    },
                }
            ]
        }
    )

    tracking = pop.model_dump(mode="json", exclude_none=True)["components"][0]["forward"]["targets"][0]
    assert tracking == {"type": "tracking", "tracker": "botsort", "trackHighThreshold": 0.5, "useEmbeddings": True}


def test_a_tracking_component_without_a_tracker_sends_none():
    assert "tracker" not in TrackingComponent(maxAgeSeconds=5).model_dump(exclude_none=True)


def test_an_unknown_tracker_is_rejected():
    with pytest.raises(ValidationError):
        TrackingComponent(tracker="sort")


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


def test_tracking_component_sends_a_tracker_mode():
    component = TrackingComponent(trackerMode=TrackerMode.LARGE_AND_SPARSE, maxAgeSeconds=5)

    assert component.model_dump(mode="json", exclude_none=True) == {
        "type": "tracking",
        "trackerMode": "large_and_sparse",
        "maxAgeSeconds": 5,
    }


def test_pop_reads_a_tracker_mode():
    pop = Pop.model_validate(
        {
            "components": [
                {
                    "type": "inference",
                    "ability": "eyepop.common-objects:latest",
                    "forward": {"targets": [{"type": "tracking", "trackerMode": "small_or_crowded"}]},
                }
            ]
        }
    )

    tracking = pop.model_dump(mode="json", exclude_none=True)["components"][0]["forward"]["targets"][0]
    assert tracking == {"type": "tracking", "trackerMode": "small_or_crowded"}


def test_an_unknown_tracker_mode_is_rejected():
    with pytest.raises(ValidationError):
        TrackingComponent(trackerMode="crowded")
