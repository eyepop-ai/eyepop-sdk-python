# ruff: noqa: F811
"""Motion-only recording (eyepop-pipeline#538): the members, the local refusals and the session rules."""
import io
import warnings

import pytest

from eyepop.worker.dataset import DatasetRecording
from eyepop.worker.session_backend import SessionBackend, _asset_body, _url_body
from eyepop.worker.worker_jobs import WorkerSource, _UploadSource
from eyepop.worker.worker_types import MotionDetectConfig, Pop, SourceDefaults
from tests.worker.pipeline_fakes import FakeComputeAPI, FakePipelineAPI
from tests.worker.test_pipeline_mode import compute, no_environment, pipeline, predictions, worker  # noqa: F401

URL = "https://videos.example/a.mp4"


def motion_source(**overrides) -> WorkerSource:
    options = dict(urls=[URL], motion_detect=MotionDetectConfig(), media_cache_seconds=600,
                   media_cache_reencode=True, record_motion_only=True)
    options.update(overrides)
    return WorkerSource(**options)


async def test_the_members_are_sent_with_the_set_source_and_left_out_when_unset(compute: FakeComputeAPI,
                                                                                  pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        await predictions(await endpoint.load_from(
            URL, motion_detect=MotionDetectConfig(motionGap=3), media_cache_seconds=600, media_cache_reencode=True,
            record_motion_only=True, motion_pre_roll=1.5, motion_post_roll=0))
        await predictions(await endpoint.load_from(URL, media_cache_seconds=600))
    first, second = pipeline.sockets[0].sources
    assert first["recordMotionOnly"] is True
    assert first["motionPreRoll"] == 1.5
    assert first["motionPostRoll"] == 0
    assert not [key for key in second if key.startswith(("recordMotion", "motionPre", "motionPost"))]


async def test_only_the_set_members_are_sent(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        await predictions(await endpoint.load_from(
            URL, motion_detect=MotionDetectConfig(), media_cache_seconds=600, media_cache_reencode=True,
            record_motion_only=True))
    command = pipeline.sockets[0].sources[0]
    assert command["recordMotionOnly"] is True
    assert "motionPreRoll" not in command and "motionPostRoll" not in command


@pytest.mark.parametrize("source, message", [
    (motion_source(media_cache_reencode=False), "needs re-encoding"),
    (motion_source(media_cache_seconds=None), "needs a source that records"),
    (motion_source(motion_detect=MotionDetectConfig(motionPreRoll=61)), "motion_pre_roll 61.0 is out of range"),
    (motion_source(motion_pre_roll=-1), "motion_pre_roll -1 is out of range"),
    (motion_source(motion_post_roll=61), "motion_post_roll 61 is out of range"),
    (motion_source(urls=[URL, URL], group=True), "not taken for a group"),
    (motion_source(urls=[URL, URL], group=True, motion_detect=None, record_motion_only=False),
     "not taken for a group"),
    (motion_source(urls=[URL, URL], group=True, motion_detect=None, record_motion_only=None,
                   motion_pre_roll=1), "not taken for a group"),
    (motion_source(urls=[URL, URL], group=True, motion_detect=None, record_motion_only=None,
                   motion_post_roll=1), "not taken for a group"),
])
async def test_a_mistake_is_refused_before_anything_is_sent(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                            source: WorkerSource, message: str):
    async with worker(compute) as endpoint:
        with pytest.raises(ValueError, match=message):
            await endpoint._submit(source, None)
    assert pipeline.sockets[0].sources == []


async def test_the_range_edges_and_a_dataset_recording_are_accepted(compute: FakeComputeAPI,
                                                                    pipeline: FakePipelineAPI):
    dataset = DatasetRecording(uuid="06b22d203f8f776b80006951157417ea", pop_name="p")
    async with worker(compute) as endpoint:
        await predictions(await endpoint._submit(motion_source(
            media_cache_seconds=None, dataset=dataset,
            motion_pre_roll=0, motion_post_roll=60), None))
    assert pipeline.sockets[0].sources[0]["motionPostRoll"] == 60


async def test_the_rolls_alone_need_only_motion_detect(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        await predictions(await endpoint._submit(motion_source(
            media_cache_seconds=None, media_cache_reencode=None, record_motion_only=None,
            motion_pre_roll=0.5, motion_post_roll=3), None))
    command = pipeline.sockets[0].sources[0]
    assert command["motionPreRoll"] == 0.5 and command["motionPostRoll"] == 3
    assert "recordMotionOnly" not in command


def test_a_session_sends_the_members_in_a_url_and_an_asset_body():
    url = _url_body(motion_source(motion_pre_roll=2, motion_post_roll=4))
    assert url["recordMotionOnly"] is True
    assert url["motionPreRoll"] == 2 and url["motionPostRoll"] == 4
    assert "recordMotionOnly" not in _url_body(WorkerSource(urls=[URL]))
    asset = _asset_body(motion_source(urls=[], asset_uuid="a", motion_pre_roll=1, motion_post_roll=4))
    assert asset["recordMotionOnly"] is True
    assert asset["motionPreRoll"] == 1 and asset["motionPostRoll"] == 4
    assert "motionPreRoll" not in _asset_body(WorkerSource(asset_uuid="a"))


@pytest.mark.parametrize("members", [
    dict(record_motion_only=True, media_cache_seconds=600),
    dict(motion_pre_roll=1, motion_post_roll=2),
])
async def test_the_members_go_without_motion_detect_on_the_source_for_the_pop_may_turn_it_on(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI, members: dict):
    async with worker(compute) as endpoint:
        await endpoint.set_pop(Pop(components=[], defaults=SourceDefaults(motionDetect=True)))
        await predictions(await endpoint.load_from(URL, **members))
    command = pipeline.sockets[0].sources[0]
    assert "motionDetect" not in command
    assert command.get("recordMotionOnly") == members.get("record_motion_only")
    assert command.get("motionPreRoll") == members.get("motion_pre_roll")


def test_motion_only_leaves_re_encoding_for_the_server_to_turn_on():
    body = _url_body(motion_source(media_cache_reencode=None))
    assert body["recordMotionOnly"] is True
    assert "mediaCacheReencode" not in body


def test_a_roll_on_the_source_wins_over_the_one_in_motion_detect():
    motion = MotionDetectConfig(motionPreRoll=2, motionPostRoll=4)
    for body in (_url_body(motion_source(motion_detect=motion, motion_pre_roll=1)),
                 _asset_body(motion_source(urls=[], asset_uuid="a", motion_detect=motion, motion_pre_roll=1))):
        assert body["motionPreRoll"] == 1 and body["motionPostRoll"] == 4


@pytest.mark.parametrize("model", [MotionDetectConfig, SourceDefaults])
def test_an_unset_roll_is_left_out_of_the_dump(model):
    assert not {"motionPreRoll", "motionPostRoll"} & model().model_dump().keys()
    assert model(motionPreRoll=0).model_dump()["motionPreRoll"] == 0


def test_a_session_warns_that_an_upload_does_not_take_them():
    backend = SessionBackend.__new__(SessionBackend)
    backend.relay = False
    source = motion_source(urls=[], uploads=[_UploadSource(io.BytesIO(b"x"), "video/mp4")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        backend.accept(source)
    assert any("record_motion_only" in str(w.message) and "upload" in str(w.message) for w in caught)


@pytest.mark.parametrize("members", [
    dict(motion_pre_roll=1),
    dict(motion_post_roll=1, record_motion_only=False),
    dict(record_motion_only=True),
])
def test_a_session_upload_is_warned_about_not_refused_for_motion_members(members):
    backend = SessionBackend.__new__(SessionBackend)
    backend.relay = False
    source = WorkerSource(uploads=[_UploadSource(io.BytesIO(b"x"), "video/mp4")], **members)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        backend.accept(source)
    assert any("motion_pre_roll" in str(w.message) and "upload" in str(w.message) for w in caught)


async def test_a_pipeline_upload_still_checks_the_motion_members(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    source = WorkerSource(uploads=[_UploadSource(io.BytesIO(b"x"), "video/mp4")], motion_pre_roll=61)
    async with worker(compute) as endpoint:
        with pytest.raises(ValueError, match="motion_pre_roll 61 is out of range"):
            await endpoint._submit(source, None)
    assert pipeline.sockets[0].sources == []
