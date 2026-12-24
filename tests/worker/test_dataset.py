"""The dataset a source is recorded to (eyepop-instance spec 029): the model refuses what the pipeline API refuses."""
import uuid

import pytest
from pydantic import ValidationError

from eyepop.exceptions import (
    DatasetRecordingException,
    PipelineCommandException,
    command_exception,
    dataset_refusal,
)
from eyepop.worker.dataset import (
    DATASET_MAX_STREAM_CHARS,
    DatasetRecording,
    DatasetStatus,
    check_dataset,
    to_dataset,
)

DASHLESS = "06b22d203f8f776b80006951157417ea"
DASHED = "06b22d20-3f8f-776b-8000-6951157417ea"


def test_the_wire_member_names_pop_name_as_the_instance_does():
    # an unset member is left out: the server's default, annotate true and the pop's hash, applies
    assert DatasetRecording(uuid=DASHLESS).wire() == {"uuid": DASHLESS}
    assert DatasetRecording(uuid=DASHLESS, annotate=True, pop_name="sdk-py").wire() == {
        "uuid": DASHLESS, "annotate": True, "popName": "sdk-py"}
    assert DatasetRecording(uuid=DASHED, annotate=False).wire() == {"uuid": DASHED, "annotate": False}


def test_a_dict_takes_either_member_name():
    assert to_dataset({"uuid": DASHLESS, "popName": "a"}) == to_dataset({"uuid": DASHLESS, "pop_name": "a"})
    assert to_dataset(None) is None
    recording = DatasetRecording(uuid=DASHLESS)
    assert to_dataset(recording) is recording


def test_an_empty_pop_name_is_left_to_the_pop_hash():
    assert "popName" not in DatasetRecording(uuid=DASHLESS, pop_name="").wire()


@pytest.mark.parametrize("pop_name", ["a", "Person.v2+tracked_1-x", "9", "x" * 128])
def test_a_pop_name_in_the_tag_grammar_is_taken(pop_name: str):
    assert DatasetRecording(uuid=DASHLESS, pop_name=pop_name).pop_name == pop_name


@pytest.mark.parametrize(("pop_name", "message"), [
    ("-leading", "must start with a letter or digit"),
    ("has space", "must start with a letter or digit"),
    ("ümlaut", "must start with a letter or digit"),
    ("x" * 129, "longer than 128 bytes"),
])
def test_a_pop_name_outside_the_tag_grammar_is_refused(pop_name: str, message: str):
    with pytest.raises(ValidationError, match=message):
        DatasetRecording(uuid=DASHLESS, pop_name=pop_name)


ASTRAL = "\U0001d4b3"  # outside the BMP: two UTF-16 units, four UTF-8 bytes, one character


def test_the_stream_goes_as_stream_id_and_stream_name():
    assert DatasetRecording(uuid=DASHLESS, pop_name="sdk-py", stream_id="cam-7", stream_name="Loading dock").wire() == {
        "uuid": DASHLESS, "popName": "sdk-py", "streamId": "cam-7", "streamName": "Loading dock"}
    assert DatasetRecording(uuid=DASHLESS, stream_id="cam-7").wire() == {"uuid": DASHLESS, "streamId": "cam-7"}
    assert to_dataset({"uuid": DASHLESS, "streamId": "a", "streamName": "b"}) == to_dataset(
        {"uuid": DASHLESS, "stream_id": "a", "stream_name": "b"})


@pytest.mark.parametrize("members", [{}, {"stream_id": None, "stream_name": None}, {"stream_id": "", "stream_name": ""},
                                     {"stream_id": ""}])
def test_an_unset_stream_is_not_sent(members: dict[str, str | None]):
    assert DatasetRecording(uuid=DASHLESS, **members).wire() == {"uuid": DASHLESS}  # pyright: ignore[reportArgumentType]


def test_an_empty_stream_name_beside_a_stream_id_is_dropped():
    assert DatasetRecording(uuid=DASHLESS, stream_id="cam-7", stream_name="").wire() == {
        "uuid": DASHLESS, "streamId": "cam-7"}


@pytest.mark.parametrize("value", ["a" * DATASET_MAX_STREAM_CHARS, ASTRAL * DATASET_MAX_STREAM_CHARS,
                                   "Kamera Süd, Tor 3 — \U0001f69a"])
def test_a_stream_of_255_characters_is_taken_counted_in_code_points(value: str):
    recording = DatasetRecording(uuid=DASHLESS, stream_id=value, stream_name=value)
    assert recording.wire() == {"uuid": DASHLESS, "streamId": value, "streamName": value}


@pytest.mark.parametrize("member", ["stream_id", "stream_name"])
@pytest.mark.parametrize(("value", "message"), [
    ("a" * (DATASET_MAX_STREAM_CHARS + 1), "longer than 255 characters"),
    (ASTRAL * (DATASET_MAX_STREAM_CHARS + 1), "longer than 255 characters"),
    *[(f"cam{control}7", "must not hold control characters")
      for control in ["\x00", "\t", "\n", "\x1f", "\x7f", "\x85", "\x9f"]],
    (7, "valid string"),
])
def test_a_bad_stream_id_or_stream_name_is_refused(member: str, value: object, message: str):
    members = {"stream_id": "cam-7", member: value}
    with pytest.raises(ValidationError, match=message):
        DatasetRecording(uuid=DASHLESS, **members)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValidationError, match=message):
        to_dataset({"uuid": DASHLESS, **members})


@pytest.mark.parametrize("stream_id", [None, ""])
def test_a_stream_name_without_a_stream_id_is_refused(stream_id: str | None):
    with pytest.raises(ValidationError, match="stream_name needs a dataset.stream_id"):
        DatasetRecording(uuid=DASHLESS, stream_id=stream_id, stream_name="Loading dock")
    with pytest.raises(ValidationError, match="stream_name needs a dataset.stream_id"):
        to_dataset({"uuid": DASHLESS, "streamName": "Loading dock"})


@pytest.mark.parametrize("value", [DASHLESS, DASHED, "{" + DASHED + "}", "urn:uuid:" + DASHED, "URN:UUID:" + DASHED,
                                   "Urn:Uuid:" + DASHLESS, DASHED.upper()])
def test_every_form_of_a_uuid_the_instance_parses_is_taken(value: str):
    assert DatasetRecording(uuid=value).uuid == value


def test_a_uuid_object_is_taken_as_its_text():
    recording = DatasetRecording(uuid=uuid.UUID(DASHED))  # type: ignore[arg-type]
    assert recording.wire() == {"uuid": DASHED}
    assert to_dataset({"uuid": uuid.UUID(DASHLESS)}) == recording


def test_a_short_retention_is_refused():
    dataset = DatasetRecording(uuid=DASHLESS)
    check_dataset(dataset, asset=False, media_cache_seconds=600)
    check_dataset(dataset, asset=False, media_cache_seconds=None)
    check_dataset(None, asset=False, media_cache_seconds=1)
    with pytest.raises(ValueError, match="below the 600"):
        check_dataset(dataset, asset=False, media_cache_seconds=599)


def test_an_asset_source_with_a_dataset_is_refused():
    dataset = DatasetRecording(uuid=DASHLESS)
    with pytest.raises(ValueError, match="cannot record an asset source"):
        check_dataset(dataset, asset=True, media_cache_seconds=None)
    check_dataset(None, asset=True, media_cache_seconds=None)


def test_a_dataset_code_in_an_error_body_is_typed():
    refusal = dataset_refusal(503, '{"error": "unavailable", "reason": "dataset_not_configured", "message": "none"}')
    assert isinstance(refusal, DatasetRecordingException)
    assert (refusal.code, refusal.status, refusal.message) == ("dataset_not_configured", 503, "none")
    assert dataset_refusal(503, '{"error": "overloaded", "reason": "overloaded"}') is None
    assert dataset_refusal(500, "not json") is None
    assert isinstance(command_exception("dataset_refused", "no"), DatasetRecordingException)
    assert type(command_exception("invalid_request", "no")) is PipelineCommandException


def test_a_uuid_that_is_not_one_is_refused():
    with pytest.raises(ValidationError, match="is not a uuid"):
        DatasetRecording(uuid="people")


def test_a_member_the_instance_does_not_take_is_refused():
    with pytest.raises(ValidationError):
        DatasetRecording.model_validate({"uuid": DASHLESS, "datasetVersion": 2})


def test_a_status_of_a_running_recording_before_any_prediction():
    status = DatasetStatus.model_validate({
        "mediaId": "v1.x", "datasetUuid": DASHED, "annotate": True, "popName": "1a2b3c4d5e6f",
        "credential": "uploader", "startedAt": "2026-12-15T10:00:00Z", "endedAt": None,
        "lastSeenAt": "2026-12-15T10:00:00Z", "coveredNs": None, "lostFlushes": 0,
        "chunks": {"pending": 0, "done": 0, "dropped": 0}, "drops": {}, "assets": 0, "bytesUploaded": 0})
    assert status.ended_at is None and status.covered_ns is None
    assert status.chunks.pending == 0 and status.drops == {}
