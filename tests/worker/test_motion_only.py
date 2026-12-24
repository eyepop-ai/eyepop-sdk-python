# ruff: noqa: F811
"""Motion-only recording (eyepop-pipeline#538): the members, the local refusals and the session rules."""
import io
import warnings

import pytest

from eyepop.worker.dataset import DatasetRecording
from eyepop.worker.session_backend import SessionBackend, _asset_body, _url_body
from eyepop.worker.worker_jobs import WorkerSource, _UploadSource
from eyepop.worker.worker_types import MotionDetectConfig
from tests.worker.pipeline_fakes import FakeComputeAPI, FakePipelineAPI
from tests.worker.test_pipeline_mode import compute, no_environment, pipeline, predictions, worker  # noqa: F401

URL = "https://videos.example/a.mp4"


def motion_source(**overrides) -> WorkerSource:
    options = dict(urls=[URL], motion_detect=MotionDetectConfig(), media_cache_seconds=600,
                   media_cache_reencode=True, media_cache_motion_only=True)
    options.update(overrides)
    return WorkerSource(**options)


async def test_the_members_are_sent_with_the_set_source_and_left_out_when_unset(compute: FakeComputeAPI,
                                                                                  pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        await predictions(await endpoint.load_from(
            URL, motion_detect=MotionDetectConfig(motionGap=3), media_cache_seconds=600, media_cache_reencode=True,
            media_cache_motion_only=True, media_cache_motion_pre_roll=1.5, media_cache_motion_post_roll=0))
        await predictions(await endpoint.load_from(URL, media_cache_seconds=600))
    first, second = pipeline.sockets[0].sources
    assert first["mediaCacheMotionOnly"] is True
    assert first["mediaCacheMotionPreRoll"] == 1.5
    assert first["mediaCacheMotionPostRoll"] == 0
    assert not [key for key in second if key.startswith("mediaCacheMotion")]


async def test_only_the_set_members_are_sent(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        await predictions(await endpoint.load_from(
            URL, motion_detect=MotionDetectConfig(), media_cache_seconds=600, media_cache_reencode=True,
            media_cache_motion_only=True))
    command = pipeline.sockets[0].sources[0]
    assert command["mediaCacheMotionOnly"] is True
    assert "mediaCacheMotionPreRoll" not in command and "mediaCacheMotionPostRoll" not in command


@pytest.mark.parametrize("source, message", [
    (motion_source(motion_detect=None), "needs motion_detect"),
    (motion_source(motion_detect=MotionDetectConfig(motionDetect=False)), "needs motion_detect"),
    (motion_source(media_cache_reencode=None), "needs media_cache_reencode=True"),
    (motion_source(media_cache_reencode=False), "needs media_cache_reencode=True"),
    (motion_source(media_cache_seconds=None), "needs a source that records"),
    (motion_source(media_cache_motion_only=None, media_cache_motion_pre_roll=1), "need media_cache_motion_only"),
    (motion_source(media_cache_motion_only=False, media_cache_motion_post_roll=1), "need media_cache_motion_only"),
    (motion_source(media_cache_motion_pre_roll=-1), "media_cache_motion_pre_roll -1 is out of range"),
    (motion_source(media_cache_motion_post_roll=61), "media_cache_motion_post_roll 61 is out of range"),
    (motion_source(urls=[URL, URL], group=True), "not taken for a group"),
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
            media_cache_motion_pre_roll=0, media_cache_motion_post_roll=60), None))
    assert pipeline.sockets[0].sources[0]["mediaCacheMotionPostRoll"] == 60


def test_a_session_sends_the_members_in_a_url_and_an_asset_body():
    url = _url_body(motion_source(media_cache_motion_pre_roll=2, media_cache_motion_post_roll=4))
    assert url["mediaCacheMotionOnly"] is True
    assert url["mediaCacheMotionPreRoll"] == 2 and url["mediaCacheMotionPostRoll"] == 4
    assert "mediaCacheMotionOnly" not in _url_body(WorkerSource(urls=[URL]))
    asset = _asset_body(WorkerSource(asset_uuid="a", media_cache_motion_pre_roll=1))
    assert "mediaCacheMotionPreRoll" not in asset or asset["mediaCacheMotionPreRoll"] == 1


def test_a_session_warns_that_an_upload_does_not_take_them():
    backend = SessionBackend.__new__(SessionBackend)
    backend.relay = False
    source = motion_source(urls=[], uploads=[_UploadSource(io.BytesIO(b"x"), "video/mp4")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        backend.accept(source)
    assert any("media_cache_motion_only" in str(w.message) and "upload" in str(w.message) for w in caught)
