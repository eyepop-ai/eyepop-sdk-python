"""Pipeline mode (SDK-24): WorkerEndpoint's jobs on the pipeline API's socket, against the fakes."""
import asyncio
import contextlib
import io
import json
import logging
import threading
import warnings
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from eyepop import EyePopSdk
from eyepop.exceptions import (
    DatasetRecordingException,
    MediaReadException,
    PipelineCommandException,
    PipelineSocketClosedException,
    PipelineSourceException,
    PopConfigurationException,
)
from eyepop.settings import settings
from eyepop.worker.dataset import DatasetRecording, DatasetStatus
from eyepop.worker.pipeline_backend import PipelineBackend
from eyepop.worker.worker_endpoint import WorkerEndpoint
from eyepop.worker.worker_jobs import WorkerJob, WorkerSource, _UploadSource
from eyepop.worker.worker_types import (
    InferenceComponent,
    MotionDetectConfig,
    Pop,
    RecordingQuality,
    VideoMode,
)
from tests.worker.pipeline_fakes import FakeComputeAPI, FakePipelineAPI, prediction

PERSON = Pop(components=[InferenceComponent(ability="eyepop.person:latest")])
VEHICLE = Pop(components=[InferenceComponent(ability="eyepop.vehicle:latest")])


@pytest.fixture(autouse=True)
def no_environment(monkeypatch: pytest.MonkeyPatch):
    for name in ("EYEPOP_URL", "EYEPOP_API_KEY", "EYEPOP_SECRET_KEY", "EYEPOP_ACCESS_TOKEN", "EYEPOP_POP_ID",
                 "EYEPOP_SESSION_UUID", "EYEPOP_PIPELINE_MODE", "EYEPOP_LOCAL_MODE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def one_socket(monkeypatch: pytest.MonkeyPatch):
    """An endpoint that opens one socket, for what a socket does with the sources it holds."""
    monkeypatch.setattr(settings, "pipeline_sockets", 1)


@pytest.fixture
async def pipeline() -> AsyncIterator[FakePipelineAPI]:
    async with FakePipelineAPI() as fake:
        yield fake


@pytest.fixture
async def compute(pipeline: FakePipelineAPI) -> AsyncIterator[FakeComputeAPI]:
    async with FakeComputeAPI(pipeline.url) as fake:
        yield fake


def in_pipeline_mode(endpoint: object) -> bool:
    return isinstance(endpoint, WorkerEndpoint) and isinstance(endpoint.backend, PipelineBackend)


def worker(compute: FakeComputeAPI, **options) -> WorkerEndpoint:
    options.setdefault("api_key", "the api key")
    options.setdefault("pop", PERSON)
    endpoint = EyePopSdk.async_worker(eyepop_url=compute.url, is_pipeline_mode=True, **options)
    assert in_pipeline_mode(endpoint)
    return endpoint


def pipeline_backend(endpoint: WorkerEndpoint) -> PipelineBackend:
    assert isinstance(endpoint.backend, PipelineBackend)
    return endpoint.backend


async def predictions(job: WorkerJob) -> list[dict]:
    results = []
    while (result := await job.predict()) is not None:
        results.append(result)
    return results


async def predictions_within(job: WorkerJob, seconds: float) -> list[dict]:
    """The job's predictions; a job that has none in time is cancelled, so the test fails instead of hanging."""
    try:
        return await asyncio.wait_for(predictions(job), seconds)
    except TimeoutError:
        await job.cancel()
        raise AssertionError(f"the job got no predictions in {seconds} s") from None


@pytest.fixture
def image(tmp_path: Path) -> Path:
    path = tmp_path / "image.jpg"
    path.write_bytes(b"jpeg bytes")
    return path


# 1. Selection


def test_pipeline_mode_is_the_default():
    assert in_pipeline_mode(EyePopSdk.async_worker(access_token="t"))


@pytest.mark.parametrize("open_endpoint", [EyePopSdk.async_worker, EyePopSdk.sync_worker])
def test_a_worker_session_is_deprecated_and_the_warning_names_the_caller(open_endpoint: Callable[..., object]):
    with pytest.warns(DeprecationWarning, match="worker sessions") as caught:
        open_endpoint(api_key="k", is_pipeline_mode=False)
    assert caught[0].filename == __file__


def test_the_deprecated_worker_endpoint_names_the_caller_too():
    with pytest.warns(DeprecationWarning, match="worker sessions") as caught:
        EyePopSdk.workerEndpoint(api_key="k", is_pipeline_mode=False)
    assert [w.filename for w in caught if "worker sessions" in str(w.message)] == [__file__]


def test_a_secret_key_in_the_environment_alone_names_the_opt_out(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EYEPOP_API_KEY", raising=False)
    monkeypatch.delenv("EYEPOP_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("EYEPOP_SECRET_KEY", "a secret key")
    with pytest.raises(KeyError, match="EYEPOP_SECRET_KEY.*is_pipeline_mode=False"):
        EyePopSdk.async_worker(is_pipeline_mode=True)


@pytest.mark.parametrize("open_endpoint", [EyePopSdk.async_worker, EyePopSdk.sync_worker])
def test_an_on_premise_instance_is_reached_without_a_deprecation_warning(
        open_endpoint: Callable[..., object], monkeypatch: pytest.MonkeyPatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        open_endpoint(is_local_mode=True, is_pipeline_mode=False)
        monkeypatch.setenv("EYEPOP_LOCAL_MODE", "true")
        monkeypatch.setenv("EYEPOP_PIPELINE_MODE", "false")
        open_endpoint()


@pytest.mark.parametrize("open_endpoint", [EyePopSdk.async_worker, EyePopSdk.sync_worker])
def test_local_mode_alone_reaches_the_on_premise_instance(
        open_endpoint: Callable[..., object], monkeypatch: pytest.MonkeyPatch):
    # An on-premise instance serves worker sessions only, so local mode means a worker session on
    # 127.0.0.1:8080 unless the caller names a local pipeline API.
    monkeypatch.delenv("EYEPOP_ENV", raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        by_argument = open_endpoint(is_local_mode=True)
        monkeypatch.setenv("EYEPOP_LOCAL_MODE", "true")
        by_environment = open_endpoint()
    for endpoint in (by_argument, by_environment):
        endpoint = getattr(endpoint, "endpoint", endpoint)
        assert not in_pipeline_mode(endpoint)
        assert endpoint.eyepop_url == "http://127.0.0.1:8080"


@pytest.mark.parametrize("named", ["argument", "environment", "pipeline_api_url", "eyepop_env"])
def test_a_local_pipeline_api_is_pipeline_mode_said_so(named: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EYEPOP_ENV", raising=False)
    options: dict = {"is_local_mode": True}
    if named == "argument":
        options["is_pipeline_mode"] = True
    elif named == "environment":
        monkeypatch.setenv("EYEPOP_PIPELINE_MODE", "true")
    elif named == "pipeline_api_url":
        options["pipeline_api_url"] = "http://127.0.0.1:9100"
    else:
        monkeypatch.setenv("EYEPOP_ENV", "local")
    assert in_pipeline_mode(EyePopSdk.async_worker(**options))


def test_pipeline_mode_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        EyePopSdk.async_worker(access_token="t")


@pytest.mark.parametrize("value", ["false", "no", "0", "FALSE", " false "])
def test_the_environment_turns_pipeline_mode_off(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv("EYEPOP_PIPELINE_MODE", value)
    assert not in_pipeline_mode(EyePopSdk.async_worker(api_key="k"))


def test_the_argument_wins_over_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EYEPOP_PIPELINE_MODE", "false")
    assert in_pipeline_mode(EyePopSdk.async_worker(access_token="t", is_pipeline_mode=True))
    monkeypatch.setenv("EYEPOP_PIPELINE_MODE", "true")
    assert not in_pipeline_mode(EyePopSdk.async_worker(api_key="k", is_pipeline_mode=False))


@pytest.mark.parametrize("option", [
    {"pop_id": "a-named-pop"}, {"session_uuid": "a-session"}, {"pipeline_image": "an-image"},
    {"pipeline_version": "4.8.0"}, {"session_name": "a-name"},
    {"secret_key": "a secret key"}, {"job_queue_length": 257},
])
def test_pipeline_mode_refuses_what_only_a_worker_session_has(option: dict):
    with pytest.raises(ValueError):
        EyePopSdk.async_worker(is_pipeline_mode=True, api_key="k", **option)


def test_pipeline_mode_refuses_a_session_named_by_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EYEPOP_SESSION_UUID", "a-session")
    with pytest.raises(ValueError, match="session_uuid"):
        EyePopSdk.async_worker(is_pipeline_mode=True, api_key="k")


def test_pipeline_mode_holds_up_to_256_jobs_by_default():
    assert EyePopSdk.async_worker(is_pipeline_mode=True, api_key="k").sem._value == 256
    assert EyePopSdk.async_worker(is_pipeline_mode=True, api_key="k", job_queue_length=8).sem._value == 8


async def test_the_pipeline_api_url_comes_from_the_compute_apis_configs(compute: FakeComputeAPI,
                                                                        pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        assert await endpoint.session() == {"pipeline_api_url": pipeline.url}
    assert len(pipeline.sockets) == 1
    assert compute.config_authorizations == ["Bearer minted-1"]


async def test_a_given_pipeline_api_url_is_used_without_asking_the_compute_api(compute: FakeComputeAPI,
                                                                                  pipeline: FakePipelineAPI):
    async with worker(compute, pipeline_api_url=pipeline.url) as endpoint:
        assert await endpoint.session() == {"pipeline_api_url": pipeline.url}
    assert compute.config_authorizations == [], "the compute API still mints the token, and names nothing"
    assert pipeline.sockets[0].authorization == "Bearer minted-1"


@pytest.mark.parametrize("env_name, pipeline_url, compute_url", [
    ("staging", "https://pipeline.staging.eyepop.xyz", "https://compute.staging.eyepop.xyz"),
    ("PRODUCTION", "https://pipeline.eyepop.ai", "https://compute.eyepop.ai"),
])
def test_eyepop_env_names_the_pipeline_api_and_the_compute_api_that_mints_the_token(
        monkeypatch: pytest.MonkeyPatch, env_name: str, pipeline_url: str, compute_url: str):
    monkeypatch.setenv("EYEPOP_ENV", env_name)
    monkeypatch.delenv("EYEPOP_URL", raising=False)
    endpoint = EyePopSdk.async_worker(is_pipeline_mode=True, api_key="k")
    assert (endpoint.pipeline_api_url, endpoint.eyepop_url) == (pipeline_url, compute_url)


def test_a_given_pipeline_api_url_wins_over_eyepop_env_and_keeps_its_environments_compute_api(
        monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EYEPOP_ENV", "staging")
    monkeypatch.delenv("EYEPOP_URL", raising=False)
    endpoint = EyePopSdk.async_worker(is_pipeline_mode=True, api_key="k", pipeline_api_url="https://p.example")
    assert (endpoint.pipeline_api_url, endpoint.eyepop_url) == ("https://p.example", "https://compute.staging.eyepop.xyz")


@pytest.mark.parametrize("named_by", ["argument", "environment"])
def test_a_named_compute_api_names_the_environment_so_eyepop_env_is_not_read(monkeypatch: pytest.MonkeyPatch,
                                                                             named_by: str):
    # production's pipeline API with a token minted by another environment's compute API would be refused
    monkeypatch.setenv("EYEPOP_ENV", "production")
    monkeypatch.delenv("EYEPOP_URL", raising=False)
    kwargs: dict[str, str] = {}
    if named_by == "argument":
        kwargs["eyepop_url"] = "https://compute.staging.eyepop.xyz"
    else:
        monkeypatch.setenv("EYEPOP_URL", "https://compute.staging.eyepop.xyz")
    endpoint = EyePopSdk.async_worker(is_pipeline_mode=True, api_key="k", **kwargs)
    assert endpoint.pipeline_api_url is None
    assert endpoint.eyepop_url == "https://compute.staging.eyepop.xyz"


def test_eyepop_env_local_with_a_given_pipeline_api_url_never_reaches_a_compute_api(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EYEPOP_ENV", "local")
    monkeypatch.delenv("EYEPOP_URL", raising=False)
    endpoint = EyePopSdk.async_worker(is_pipeline_mode=True, pipeline_api_url="http://127.0.0.1:9100")
    assert endpoint.is_local_mode
    assert endpoint.pipeline_api_url == "http://127.0.0.1:9100"


def test_eyepop_env_local_is_local_mode_on_the_pipeline_api(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EYEPOP_ENV", "local")
    monkeypatch.delenv("EYEPOP_URL", raising=False)
    endpoint = EyePopSdk.async_worker(is_pipeline_mode=True)
    assert endpoint.is_local_mode
    assert endpoint.eyepop_url == "http://127.0.0.1:9002"


def test_an_unknown_eyepop_env_is_refused(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EYEPOP_ENV", "prod")
    with pytest.raises(ValueError, match="EYEPOP_ENV=prod is not one of staging, production, local"):
        EyePopSdk.async_worker(is_pipeline_mode=True, api_key="k")


def test_an_unknown_eyepop_env_is_not_read_when_a_compute_api_is_named(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EYEPOP_ENV", "dev")
    EyePopSdk.async_worker(is_pipeline_mode=True, api_key="k", eyepop_url="https://compute.example",
                           pipeline_api_url="https://pipeline.example")


def test_a_pipeline_api_url_is_refused_for_a_worker_session():
    with pytest.raises(ValueError, match="only pipeline mode uses"):
        EyePopSdk.async_worker(is_pipeline_mode=False, api_key="k", pipeline_api_url="https://p.example")


def test_eyepop_env_does_not_touch_a_worker_session(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EYEPOP_ENV", "prod")
    EyePopSdk.async_worker(is_pipeline_mode=False, api_key="k")


async def test_a_compute_api_without_a_pipeline_api_fails_the_connect_naming_the_key(pipeline: FakePipelineAPI):
    async with FakeComputeAPI(None) as compute:
        with pytest.raises(PopConfigurationException, match="pipeline_api_url"):
            await worker(compute).connect()


async def test_plain_http_is_refused_for_a_pipeline_api_off_loopback():
    async with FakeComputeAPI("http://pipeline.example") as compute:
        with pytest.raises(ValueError, match="https"):
            await worker(compute).connect()


async def test_local_mode_takes_eyepop_url_as_the_pipeline_api(pipeline: FakePipelineAPI):
    endpoint = EyePopSdk.async_worker(is_pipeline_mode=True, is_local_mode=True, eyepop_url=pipeline.url, pop=PERSON)
    async with endpoint:
        assert await predictions(await endpoint.load_from("https://images.example/a.jpg")) == [prediction(0), prediction(1)]
    assert pipeline.sockets[0].authorization is None


# 2. Source options


async def test_a_recording_is_sent_and_its_job_gets_the_media_id(compute: FakeComputeAPI,
                                                                  pipeline: FakePipelineAPI):
    # media_cache_seconds and media_cache_reencode are sent as the instance's names, without a
    # warning, and the job keeps the mediaId its start carries (spec 024)
    async with worker(compute) as endpoint:
        with warnings.catch_warnings():
            # the SDK's own warnings are UserWarning; a dependency's DeprecationWarning is not this test's
            warnings.simplefilter("error", UserWarning)
            recorded = await endpoint.load_from("https://images.example/a.jpg", media_cache_seconds=600,
                                                media_cache_reencode=True,
                                                recording_quality=RecordingQuality.HIGHEST)
            await predictions(recorded)
            plain = await endpoint.load_from("https://images.example/b.jpg")
            await predictions(plain)
    sources = pipeline.sockets[0].sources
    assert sources[0]["mediaCacheSeconds"] == 600
    assert sources[0]["mediaCacheReencode"] is True
    assert "mediaCacheSeconds" not in sources[1] and "mediaCacheReencode" not in sources[1]
    assert sources[0]["recordingQuality"] == "highest" and "recordingQuality" not in sources[1]
    assert recorded.media_id is not None and recorded.media_id.startswith("v1.")
    assert plain.media_id is None


async def test_a_warning_reaches_the_job_and_the_log(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                    caplog: pytest.LogCaptureFixture):
    # the pipeline API warns about a source that records with a long keyframe gap; the source runs on,
    # and the job keeps the warning and logs it (spec 024)
    gap = {"message": "the source went 12.0 s without a keyframe",
           "info": {"code": "media_cache_gop_too_long", "level": "warn", "gap_ms": 12000, "threshold_ms": 10000}}
    pipeline.warnings = [gap]
    async with worker(compute) as endpoint:
        with caplog.at_level(logging.WARNING, logger="eyepop"):
            job = await endpoint.load_from("https://images.example/a.jpg", media_cache_seconds=600)
            assert len(await predictions(job)) == pipeline.frames
    assert job.warnings == [gap]
    assert any("12.0 s without a keyframe" in record.getMessage() for record in caplog.records)


async def test_a_group_takes_the_recording_options_in_pipeline_mode(compute: FakeComputeAPI,
                                                                    pipeline: FakePipelineAPI):
    # from eyepop-worker 4.34.22 a group is recorded (AIW-231): the command carries both options
    async with worker(compute) as endpoint:
        await predictions(await endpoint.load_from_group(
            ["https://images.example/a.jpg", "https://images.example/b.jpg"],
            media_cache_seconds=60, media_cache_reencode=True))
    command = pipeline.sockets[0].sources[0]
    assert command["mediaCacheSeconds"] == 60
    assert command["mediaCacheReencode"] is True
    assert len(command["group"]) == 2


DATASET_UUID = "06b22d203f8f776b80006951157417ea"


async def test_a_dataset_is_sent_and_its_job_gets_the_media_id(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                               image: Path):
    # dataset goes as the instance's member, popName in its wire name, without a warning; the pipeline API
    # records it for 3600 s without mediaCacheSeconds, so its start carries a mediaId (spec 029)
    async with worker(compute) as endpoint:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            recorded = await endpoint.load_from("https://videos.example/a.mp4", dataset=DatasetRecording(
                uuid=DATASET_UUID, annotate=True, pop_name="sdk-py"))
            await predictions(recorded)
            from_dict = await endpoint.upload(str(image), media_cache_seconds=600,
                                              dataset={"uuid": DATASET_UUID, "annotate": False})
            await predictions(from_dict)
            plain = await endpoint.load_from("https://images.example/b.jpg")
            await predictions(plain)
    sources = pipeline.sockets[0].sources
    assert sources[0]["dataset"] == {"uuid": DATASET_UUID, "annotate": True, "popName": "sdk-py"}
    assert "mediaCacheSeconds" not in sources[0], "the pipeline API's default retention"
    assert sources[1]["dataset"] == {"uuid": DATASET_UUID, "annotate": False}
    assert sources[1]["mediaCacheSeconds"] == 600
    assert "dataset" not in sources[2]
    assert recorded.media_id is not None and from_dict.media_id is not None
    assert plain.media_id is None


async def test_an_asset_source_with_a_dataset_is_refused(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    # the pipeline API refuses it with invalid_request; the client says so before anything is sent
    async with worker(compute) as endpoint:
        with pytest.raises(ValueError, match="cannot record an asset source"):
            await endpoint.load_asset("an-asset", dataset={"uuid": DATASET_UUID})
        with pytest.raises(ValueError, match="cannot record an asset source"):
            await endpoint.load_asset("an-asset", media_cache_seconds=60,
                                      dataset={"uuid": DATASET_UUID, "annotate": False})
    assert not pipeline.sockets or not pipeline.sockets[0].sources


async def test_an_asset_source_without_a_dataset_still_runs(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        await predictions(await endpoint.load_asset("an-asset"))
    assert pipeline.sockets[0].sources[0]["assetUuid"] == "an-asset"
    assert "dataset" not in pipeline.sockets[0].sources[0]


async def test_a_group_takes_a_dataset_in_pipeline_mode(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        await predictions(await endpoint.load_from_group(
            ["https://images.example/a.jpg", "https://images.example/b.jpg"],
            media_cache_seconds=600, dataset={"uuid": DATASET_UUID}))
    command = pipeline.sockets[0].sources[0]
    assert command["dataset"] == {"uuid": DATASET_UUID}
    assert command["mediaCacheSeconds"] == 600
    assert [member["url"] for member in command["group"]] == [
        "https://images.example/a.jpg", "https://images.example/b.jpg"]


STREAM = {"uuid": DATASET_UUID, "stream_id": "cam-7", "stream_name": "Loading dock"}
STREAM_WIRE = {"uuid": DATASET_UUID, "streamId": "cam-7", "streamName": "Loading dock"}


async def test_the_stream_goes_on_every_set_source_and_is_left_out_when_unset(compute: FakeComputeAPI,
                                                                             pipeline: FakePipelineAPI,
                                                                             image: Path):
    # streamId and streamName need eyepop-worker 4.34.37; an older pipeline API refuses them, so unset is absent
    async with worker(compute) as endpoint:
        await predictions(await endpoint.load_from("https://videos.example/a.mp4", dataset=STREAM))
        await predictions(await endpoint.load_from("https://videos.example/a.mp4", dataset=DatasetRecording(
            uuid=DATASET_UUID, pop_name="sdk-py", stream_id="cam-7")))
        await predictions(await endpoint.load_from("https://videos.example/a.mp4", dataset={
            "uuid": DATASET_UUID, "streamId": "cam-7", "streamName": ""}))
        await predictions(await endpoint.load_from("https://videos.example/a.mp4", dataset={
            "uuid": DATASET_UUID, "streamId": "", "streamName": None}))
        await predictions(await endpoint.upload(str(image), dataset=STREAM))
        await predictions(await endpoint.upload_stream(io.BytesIO(image.read_bytes()), "image/jpeg", dataset=STREAM))
        await predictions(await endpoint.load_from_group(
            ["https://images.example/a.jpg", "https://images.example/b.jpg"], dataset=STREAM))
        await predictions(await endpoint.upload_group([str(image), str(image)], dataset=STREAM))
        await predictions(await endpoint.upload_stream_group([io.BytesIO(b"first"), io.BytesIO(b"second")],
                                                             mime_types=["image/jpeg"] * 2, dataset=STREAM))
    assert [source["dataset"] for source in pipeline.sockets[0].sources] == [
        STREAM_WIRE,
        {"uuid": DATASET_UUID, "popName": "sdk-py", "streamId": "cam-7"},
        {"uuid": DATASET_UUID, "streamId": "cam-7"},
        {"uuid": DATASET_UUID},
        *[STREAM_WIRE] * 5,
    ]


async def test_a_bad_stream_is_refused_before_it_is_sent(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        with pytest.raises(ValidationError, match="stream_name needs a dataset.stream_id"):
            await endpoint.load_from("https://videos.example/a.mp4",
                                     dataset={"uuid": DATASET_UUID, "stream_name": "Loading dock"})
        with pytest.raises(ValidationError, match="must not hold control characters"):
            await endpoint.load_from_group(["https://images.example/a.jpg"],
                                           dataset={"uuid": DATASET_UUID, "stream_id": "cam\n7"})
        with pytest.raises(ValidationError, match="longer than 255 characters"):
            await endpoint.upload_stream_group([io.BytesIO(b"x")], mime_types=["image/jpeg"],
                                               dataset={"uuid": DATASET_UUID, "stream_id": "a" * 256})
    assert pipeline.set_sources == []


async def test_a_dataset_the_pipeline_api_refuses_is_refused_before_it_is_sent(compute: FakeComputeAPI,
                                                                              pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        with pytest.raises(ValueError, match="below the 600 a source with dataset needs"):
            await endpoint.load_from("https://videos.example/a.mp4", media_cache_seconds=599,
                                     dataset={"uuid": DATASET_UUID})
        with pytest.raises(ValidationError, match="not a uuid"):
            await endpoint.load_from("https://videos.example/a.mp4", dataset={"uuid": "not-a-dataset"})
    assert pipeline.set_sources == []


async def test_the_pipeline_apis_dataset_refusal_ends_the_job(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    # the pipeline API answers the setSource dataset_refused (the Dataset API refused the caller's uploads)
    # or dataset_unavailable: the job raises it, and is not sent again
    pipeline.refusals = ["dataset_refused"]
    async with worker(compute) as endpoint:
        job = await endpoint.load_from("https://videos.example/a.mp4", dataset={"uuid": DATASET_UUID})
        with pytest.raises(DatasetRecordingException) as raised:
            await predictions(job)
    assert (raised.value.code, raised.value.status) == ("dataset_refused", None)
    assert isinstance(raised.value, PipelineCommandException), "a pipeline-mode caller that catches those"
    assert len(pipeline.set_sources) == 1


async def test_motion_detection_is_sent_with_the_set_source(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                           image: Path):
    async with worker(compute) as endpoint:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            await predictions(await endpoint.load_from("https://videos.example/a.mp4",
                                                       motion_detect=MotionDetectConfig(motionGap=1)))
            await predictions(await endpoint.load_asset("asset-1", motion_detect=MotionDetectConfig(
                motionDetect=True, motionSensitivity=0.4, motionThreshold=0.02, motionGap=3, motionGridX=8,
                motionGridY=6)))
            await predictions(await endpoint.upload(str(image), motion_detect=MotionDetectConfig(motionDetect=False)))
    by_url, by_asset, by_upload = pipeline.sockets[0].sources
    assert by_url == {"type": "setSource", "id": by_url["id"], "url": "https://videos.example/a.mp4",
                      "motionDetect": True, "motionGap": 1}
    assert {k: v for k, v in by_asset.items() if k.startswith("motion")} == {
        "motionDetect": True, "motionSensitivity": 0.4, "motionThreshold": 0.02, "motionGap": 3, "motionGridX": 8,
        "motionGridY": 6}
    assert by_upload["motionDetect"] is False


async def test_video_mode_is_sent_with_an_upload(compute: FakeComputeAPI, pipeline: FakePipelineAPI, image: Path):
    async with worker(compute) as endpoint:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            await predictions(await endpoint.upload(str(image), video_mode=VideoMode.STREAM))
            await predictions(await endpoint.upload_stream(io.BytesIO(b"mp4 bytes"), "video/mp4",
                                                           video_mode=VideoMode.BUFFER))
            await predictions(await endpoint.upload(str(image)))
    combined, chunked, unset = pipeline.sockets[0].sources
    assert combined["videoMode"] == "stream"
    assert chunked["videoMode"] == "buffer"
    assert "videoMode" not in unset


async def test_video_mode_on_a_source_that_is_not_one_upload_warns_and_is_not_sent(compute: FakeComputeAPI,
                                                                                   pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await predictions(await endpoint._submit(WorkerSource(urls=["https://videos.example/a.mp4"],
                                                                  video_mode=VideoMode.STREAM), None))
    assert [str(w.message) for w in caught] == [
        "video_mode is not sent to the pipeline API and has no effect in pipeline mode"]
    assert "videoMode" not in pipeline.sockets[0].sources[0]


async def test_motion_detection_on_a_group_is_refused_before_it_is_sent(compute: FakeComputeAPI,
                                                                        pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        for source in (
                WorkerSource(urls=["https://images.example/a.jpg", "https://images.example/b.jpg"], group=True,
                             motion_detect=MotionDetectConfig()),
                WorkerSource(uploads=[_UploadSource(io.BytesIO(b"one"), "image/png")], group=True,
                             motion_detect=MotionDetectConfig(motionDetect=False)),
        ):
            with pytest.raises(ValueError, match="motion_detect is not taken for a group"):
                await endpoint._submit(source, None)
    assert pipeline.sockets[0].sources == []


# 3. Session-era methods


async def test_session_era_methods_raise_and_get_pop_returns_the_last_pop(compute: FakeComputeAPI):
    async with worker(compute, pop=PERSON) as endpoint:
        await endpoint.set_pop(VEHICLE)
        assert await endpoint.get_pop() == VEHICLE
        with pytest.raises(NotImplementedError):
            await endpoint.pipeline_get("pop")
        with pytest.raises(NotImplementedError):
            await endpoint.dev_mode_pipeline_base_url()


# 4. Lifecycle


async def test_connect_opens_the_socket_and_sets_the_pop(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute, pop=PERSON):
        pass
    assert pipeline.sockets[0].protocols == ["eyepop.v1"]
    assert pipeline.sockets[0].pops == [PERSON.model_dump(mode="json")]


async def test_set_pop_sends_set_pop_and_a_refused_pop_raises(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute, pop=None) as endpoint:
        await endpoint.set_pop(PERSON)
        pipeline.pop_error = "invalid_request"
        with pytest.raises(PopConfigurationException, match="invalid_request"):
            await endpoint.set_pop(VEHICLE)
        assert await endpoint.get_pop() == PERSON, "the refused pop is not the one a reconnect sets"
    assert len(pipeline.sockets[0].pops) == 2


async def test_a_job_with_no_pop_is_refused_before_anything_is_sent(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute, pop=None) as endpoint:
        with pytest.raises(ValueError, match="no pop to run"):
            await endpoint.load_from("https://images.example/a.jpg")
        await endpoint.set_pop(PERSON)
        assert await predictions(await endpoint.load_from("https://images.example/a.jpg")) == [prediction(0), prediction(1)]


async def test_a_job_cancelled_before_its_source_went_out_ends(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        job = await endpoint.load_from("rtsp://camera.example/stream")
        await job.cancel()
        await asyncio.wait_for(asyncio.gather(*endpoint.tasks), 5)


async def test_after_an_idle_close_the_next_job_reconnects_and_sets_the_pop_again(compute: FakeComputeAPI,
                                                                                 pipeline: FakePipelineAPI):
    pipeline.idle_after_done = True
    async with worker(compute, pop=PERSON) as endpoint:
        await predictions(await endpoint.load_from("https://images.example/a.jpg"))
        await asyncio.sleep(0.05)
        assert await predictions(await endpoint.load_from("https://images.example/b.jpg")) == [prediction(0), prediction(1)]
    assert len(pipeline.sockets) == 2
    assert pipeline.sockets[1].pops == [PERSON.model_dump(mode="json")]


async def test_credential_expired_reconnects_at_once_with_a_new_token(compute: FakeComputeAPI,
                                                                      pipeline: FakePipelineAPI):
    pipeline.closes = {1: (1008, "credential_expired")}
    async with worker(compute, pop=PERSON) as endpoint:
        with pytest.raises(PipelineSocketClosedException):
            await predictions(await endpoint.load_from("https://images.example/a.jpg"))
        for _ in range(100):
            if len(pipeline.sockets) == 2 and pipeline.sockets[1].pops:
                break
            await asyncio.sleep(0.01)
        assert [s.authorization for s in pipeline.sockets] == ["Bearer minted-1", "Bearer minted-2"]
        assert pipeline.sockets[1].pops == [PERSON.model_dump(mode="json")]
        assert pipeline.sockets[1].sources == [], "the job in flight was not sent again"


async def test_a_job_in_flight_when_the_pipeline_stops_fails_with_the_close(compute: FakeComputeAPI,
                                                                            pipeline: FakePipelineAPI):
    pipeline.closes = {1: (1011, "pipeline_stopped")}
    async with worker(compute) as endpoint:
        job = await endpoint.load_from("https://images.example/a.jpg")
        with pytest.raises(PipelineSocketClosedException) as closed:
            await predictions(job)
        assert (closed.value.code, closed.value.reason) == (1011, "pipeline_stopped")
        assert await predictions(await endpoint.load_from("https://images.example/b.jpg")) == [prediction(0), prediction(1)]
    assert len(pipeline.sockets) == 2, "the next job opened a new socket; the failed one was not sent again"
    assert [s["url"] for s in pipeline.sockets[1].sources] == ["https://images.example/b.jpg"]


async def test_the_upgrade_waits_through_503_with_retry_after(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.upgrade_answers = [(503, {"Retry-After": "0"})]
    async with worker(compute):
        pass
    assert len(pipeline.sockets) == 1


async def test_a_live_job_refused_overloaded_goes_once_more_on_a_new_socket(compute: FakeComputeAPI,
                                                                            pipeline: FakePipelineAPI):
    pipeline.overloaded_live = 1
    async with worker(compute) as endpoint:
        job = await endpoint.load_from("rtsp://camera.example/stream")
        assert await job.predict() == prediction(0)
        await job.cancel()
    assert len(pipeline.sockets) == 2
    assert pipeline.sockets[1].sources[0]["url"] == "rtsp://camera.example/stream"


async def test_a_live_job_refused_overloaded_twice_raises(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.overloaded_live = 2
    async with worker(compute) as endpoint:
        with pytest.raises(PipelineCommandException, match="overloaded"):
            await predictions(await endpoint.load_from("rtsp://camera.example/stream"))


async def test_closes_one_after_another_wait_longer_before_each_reconnect(compute: FakeComputeAPI,
                                                                          pipeline: FakePipelineAPI):
    # Every socket is closed `1001 shutting_down` as it opens: the first reconnect is at once, the
    # next waits a second, the one after two
    pipeline.close_on_open = (1001, "shutting_down")
    async with worker(compute, pop=None):
        await asyncio.sleep(0.5)
        assert len(pipeline.sockets) == 2
        await asyncio.sleep(1)
        assert len(pipeline.sockets) == 3
        await asyncio.sleep(1)
        assert len(pipeline.sockets) == 3


async def test_a_disconnect_timeout_closes_the_socket_under_a_live_job(compute: FakeComputeAPI,
                                                                       pipeline: FakePipelineAPI):
    endpoint = worker(compute)
    await endpoint.connect()
    job = await endpoint.load_from("rtsp://camera.example/stream")
    assert await job.predict() == prediction(0)

    await endpoint.disconnect(timeout=0.2)

    backend = endpoint.backend
    assert isinstance(backend, PipelineBackend)
    assert backend._sockets == [], "the socket closed although the live job never ended on its own"
    with contextlib.suppress(PipelineSocketClosedException):
        while await asyncio.wait_for(job.predict(), 5) is not None:
            pass
    # A timed out disconnect skips the endpoint's own cleanup, as it always has.
    if endpoint.client_session is not None:
        await endpoint.client_session.close()


async def test_a_job_cancelled_before_its_turn_never_sends_its_set_source(compute: FakeComputeAPI,
                                                                          pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        # the setPop holds the line until it is answered; the job submitted after it waits its turn
        pipeline.pop_delay = 0.2
        changing = asyncio.create_task(endpoint.set_pop(PERSON))
        await asyncio.sleep(0)
        job = await endpoint.load_from("https://images.example/never.jpg")
        await asyncio.sleep(0.05)  # the job runs and waits for its turn behind the setPop
        await job.cancel()
        await changing
        assert await job.predict() is None
    assert pipeline.sockets[0].sources == []


async def test_a_cancelled_live_job_stops_its_source_and_the_next_job_plays(compute: FakeComputeAPI,
                                                                            pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        live = await endpoint.load_from("rtsp://camera.example/stream")
        assert await live.predict() == prediction(0)
        await live.cancel()
        # the live source no longer holds the pipeline's queue
        image = await endpoint.load_from("https://images.example/a.jpg")
        assert await asyncio.wait_for(predictions(image), 5) == [prediction(0), prediction(1)]
    socket = pipeline.sockets[0]
    assert {"type": "stopSource", "id": socket.sources[0]["id"]} in socket.commands


async def test_cancelling_against_a_pipeline_api_without_stop_source_still_ends_the_job(compute: FakeComputeAPI,
                                                                                        pipeline: FakePipelineAPI):
    pipeline.knows_stop_source = False
    async with worker(compute) as endpoint:
        live = await endpoint.load_from("rtsp://camera.example/stream")
        assert await live.predict() == prediction(0)
        await live.cancel()
        assert await live.predict() is None


async def test_a_source_that_ends_with_an_error_raises(compute: FakeComputeAPI):
    async with worker(compute) as endpoint:
        with pytest.raises(PipelineSourceException, match="bad media"):
            await predictions(await endpoint.load_from("https://images.example/bad.jpg"))


# 5. Uploads


async def test_a_small_file_goes_combined(compute: FakeComputeAPI, pipeline: FakePipelineAPI, image: Path):
    async with worker(compute) as endpoint:
        assert await predictions(await endpoint.upload(str(image))) == [prediction(0), prediction(1)]
    socket = pipeline.sockets[0]
    source = socket.sources[0]
    assert source["upload"] == {"contentType": "image/jpeg"}
    assert socket.combined == [source["id"]]
    assert socket.media[source["id"]] == {None: b"jpeg bytes"}


async def test_a_file_over_the_combined_limit_goes_in_chunks_within_credit(compute: FakeComputeAPI,
                                                                         pipeline: FakePipelineAPI, image: Path,
                                                                         monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "combined_upload_max_bytes", 4)
    pipeline.window = 3
    async with worker(compute) as endpoint:
        await predictions(await endpoint.upload(str(image)))
    socket = pipeline.sockets[0]
    source = socket.sources[0]
    assert socket.combined == []
    assert socket.media[source["id"]] == {None: b"jpeg bytes"}
    assert {"type": "uploaded", "id": source["id"]} in socket.commands


async def test_a_stream_and_a_live_upload_go_in_chunks(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async def pieces():
        yield b"video "
        yield b"bytes"

    async with worker(compute) as endpoint:
        await predictions(await endpoint.upload_stream(io.BytesIO(b"mp4 bytes"), "video/mp4"))
        live = await endpoint.upload_stream(pieces(), "video/mp4", is_live=True)
        assert await live.predict() == prediction(0)
        await live.cancel()
    socket = pipeline.sockets[0]
    first, second = socket.sources
    assert socket.combined == []
    assert socket.media[first["id"]] == {None: b"mp4 bytes"}
    assert socket.media[second["id"]] == {None: b"video bytes"}
    assert second["live"] is True


async def test_a_group_of_files_goes_combined_with_each_members_bytes(compute: FakeComputeAPI,
                                                                      pipeline: FakePipelineAPI, tmp_path: Path):
    (tmp_path / "a.png").write_bytes(b"one")
    (tmp_path / "b.jpg").write_bytes(b"two2")
    async with worker(compute) as endpoint:
        await predictions(await endpoint.upload_group([str(tmp_path / "a.png"), str(tmp_path / "b.jpg")]))
    socket = pipeline.sockets[0]
    source = socket.sources[0]
    assert source["group"] == [{"upload": {"contentType": "image/png", "bytes": 3}},
                               {"upload": {"contentType": "image/jpeg", "bytes": 4}}]
    assert socket.media[source["id"]] == {0: b"one", 1: b"two2"}


async def test_a_group_of_streams_uploads_each_member_in_chunks(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        await predictions(await endpoint.upload_stream_group([io.BytesIO(b"first"), io.BytesIO(b"second")],
                                                             mime_types=["image/png", "image/jpeg"]))
    socket = pipeline.sockets[0]
    source = socket.sources[0]
    assert source["group"] == [{"upload": {"contentType": "image/png"}}, {"upload": {"contentType": "image/jpeg"}}]
    assert socket.media[source["id"]] == {0: b"first", 1: b"second"}
    assert {"type": "uploaded", "id": source["id"], "member": 1} in socket.commands


async def test_an_upload_that_ends_early_is_uploaded_so_the_next_upload_on_the_socket_goes(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI, one_socket: None):
    pipeline.fail_upload_at = pipeline.window
    async with worker(compute) as endpoint:
        with pytest.raises(PipelineSourceException, match="stream error"):
            await predictions(await endpoint.upload_stream(io.BytesIO(b"x" * 64), "video/mp4"))
        second = await endpoint.upload_stream(io.BytesIO(b"mp4 bytes"), "video/mp4")
        assert await predictions_within(second, 5) == [prediction(0), prediction(1)]
    socket = pipeline.sockets[0]
    first_id, second_id = (source["id"] for source in socket.sources)
    assert {"type": "uploaded", "id": first_id} in socket.commands
    assert socket.media[second_id] == {None: b"mp4 bytes"}


async def test_a_group_member_that_ends_early_is_uploaded_and_the_next_upload_goes(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI, one_socket: None):
    pipeline.fail_upload_at = pipeline.window
    async with worker(compute) as endpoint:
        with pytest.raises(PipelineSourceException, match="stream error"):
            await predictions(await endpoint.upload_stream_group([io.BytesIO(b"x" * 64), io.BytesIO(b"second")],
                                                                 mime_types=["image/png", "image/jpeg"]))
        second = await endpoint.upload_stream(io.BytesIO(b"mp4 bytes"), "video/mp4")
        assert await predictions_within(second, 5) == [prediction(0), prediction(1)]
    socket = pipeline.sockets[0]
    group_id = socket.sources[0]["id"]
    uploaded = [c for c in socket.commands if c.get("type") == "uploaded" and c["id"] == group_id]
    # The member that never got its send gets no uploaded.
    assert uploaded == [{"type": "uploaded", "id": group_id, "member": 0}]


async def test_an_error_for_the_uploaded_of_an_upload_that_ended_early_fails_nothing(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI, one_socket: None):
    pipeline.fail_upload_at = pipeline.window
    pipeline.drop_ended_upload = True
    async with worker(compute) as endpoint:
        with pytest.raises(PipelineSourceException, match="stream error"):
            await predictions(await endpoint.upload_stream(io.BytesIO(b"x" * 64), "video/mp4"))
        second = await endpoint.upload_stream(io.BytesIO(b"mp4 bytes"), "video/mp4")
        assert await predictions_within(second, 5) == [prediction(0), prediction(1)]
        assert await predictions(await endpoint.load_from("https://images.example/a.jpg")) == [
            prediction(0), prediction(1)]
        assert len(pipeline.sockets) == 1
        assert not pipeline_backend(endpoint)._sockets[0].held
    socket = pipeline.sockets[0]
    assert {"type": "uploaded", "id": socket.sources[0]["id"]} in socket.commands


async def test_a_send_for_a_source_no_job_holds_is_answered_uploaded(compute: FakeComputeAPI,
                                                                    pipeline: FakePipelineAPI):
    # A cancelled job's upload whose send crossed its stopSource.
    async with worker(compute) as endpoint:
        await pipeline.runs[0].send({"type": "send", "id": "source-99", "credit": 16, "member": 1})
        assert await predictions(await endpoint.load_from("https://images.example/a.jpg")) == [
            prediction(0), prediction(1)]
    assert {"type": "uploaded", "id": "source-99", "member": 1} in pipeline.sockets[0].commands


async def test_load_from_group_and_load_asset_name_their_source(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        await predictions(await endpoint.load_from_group(["https://images.example/a.jpg", "https://images.example/b.jpg"]))
        await predictions(await endpoint.load_asset("an-asset"))
    group, asset = pipeline.sockets[0].sources
    assert group["group"] == [{"url": "https://images.example/a.jpg"}, {"url": "https://images.example/b.jpg"}]
    assert asset["assetUuid"] == "an-asset"
    assert "mode" not in group and "version" not in group, "queue is the default mode; the version is the API's"


# 6. Concurrency


@pytest.mark.usefixtures("one_socket")
async def test_jobs_go_out_in_submission_order_on_one_socket(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                             image: Path):
    urls = [f"https://images.example/{n}.jpg" for n in range(5)]
    async with worker(compute) as endpoint:
        jobs = [await endpoint.upload(str(image))] + [await endpoint.load_from(url) for url in urls]
        results = await asyncio.gather(*(predictions(job) for job in jobs))
    assert all(r == [prediction(0), prediction(1)] for r in results)
    assert len(pipeline.sockets) == 1
    assert [s.get("url") for s in pipeline.sockets[0].sources] == [None, *urls]


@pytest.mark.usefixtures("one_socket")
async def test_queue_full_with_no_other_source_open_raises(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.refusals = ["queue_full"]
    async with worker(compute) as endpoint:
        with pytest.raises(PipelineCommandException, match="queue_full"):
            await predictions(await endpoint.load_from("https://images.example/a.jpg"))


@pytest.mark.usefixtures("one_socket")
async def test_sources_refused_with_none_taken_raise_instead_of_sending_each_other_again(compute: FakeComputeAPI,
                                                                                        pipeline: FakePipelineAPI):
    pipeline.queue_full_at = 0
    async with worker(compute) as endpoint:
        jobs = [await endpoint.load_from(f"https://images.example/{name}.jpg") for name in "ab"]
        refused = await asyncio.wait_for(asyncio.gather(*(predictions(job) for job in jobs), return_exceptions=True), 5)
    assert [e.error for e in refused] == ["queue_full", "queue_full"]
    assert pipeline.queue_full_refused == 2


@pytest.mark.usefixtures("one_socket")
async def test_a_source_refused_queue_full_goes_again_once_another_ended(compute: FakeComputeAPI,
                                                                          pipeline: FakePipelineAPI):
    pipeline.queue_full_at = 2
    pipeline.source_delay = 0.02
    urls = [f"https://images.example/{n}.jpg" for n in range(30)]
    async with worker(compute) as endpoint:
        jobs = [await endpoint.load_from(url) for url in urls]
        results = await asyncio.wait_for(asyncio.gather(*(predictions(job) for job in jobs)), 10)
    assert all(r == [prediction(0), prediction(1)] for r in results)
    assert pipeline.queue_full_refused > 0
    # While the socket is full each end lets one send go, so no source is refused twice.
    assert pipeline.queue_full_refused <= len(urls)
    assert len(pipeline.sockets) == 1
    sent = [s["url"] for s in pipeline.sockets[0].sources]
    assert sorted(set(sent)) == sorted(urls) and len(sent) == len(urls) + pipeline.queue_full_refused


@pytest.mark.usefixtures("one_socket")
async def test_the_end_of_a_cancelled_source_lets_a_source_refused_queue_full_go(compute: FakeComputeAPI,
                                                                                pipeline: FakePipelineAPI):
    pipeline.queue_full_at = 1
    pipeline.source_delay = 0.3
    async with worker(compute) as endpoint:
        slow = await endpoint.load_from("https://images.example/slow.jpg")
        image = await endpoint.load_from("https://images.example/a.jpg")
        await asyncio.sleep(0.05)  # refused queue_full, it waits for room
        assert pipeline.queue_full_refused == 1
        await slow.cancel()
        assert await asyncio.wait_for(predictions(image), 5) == [prediction(0), prediction(1)]


@pytest.mark.usefixtures("one_socket")
async def test_a_job_cancelled_while_it_waits_for_room_ends_at_once(compute: FakeComputeAPI,
                                                                    pipeline: FakePipelineAPI):
    pipeline.queue_full_at = 1
    pipeline.source_delay = 0.3
    async with worker(compute) as endpoint:
        slow = await endpoint.load_from("https://images.example/slow.jpg")
        image = await endpoint.load_from("https://images.example/a.jpg")
        await asyncio.sleep(0.05)  # refused queue_full, it waits for room behind the slow source
        await image.cancel()
        for _ in range(100):
            if len(endpoint.tasks) == 1:
                break
            await asyncio.sleep(0.01)
        assert len(endpoint.tasks) == 1  # only the slow job runs on
        assert await predictions(slow) == [prediction(0), prediction(1)]
    assert pipeline.queue_full_refused == 1
    assert [s.get("url") for s in pipeline.sockets[0].sources] == ["https://images.example/slow.jpg",
                                                                   "https://images.example/a.jpg"]


@pytest.mark.usefixtures("one_socket")
async def test_an_upload_from_a_stream_refused_queue_full_raises(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.queue_full_at = 1
    pipeline.source_delay = 0.3
    async with worker(compute) as endpoint:
        slow = await endpoint.load_from("https://images.example/slow.jpg")
        # Its first bytes were read for the refused send; it cannot be sent again whole.
        job = await endpoint.upload_stream(io.BytesIO(b"jpeg bytes"), "image/jpeg")
        with pytest.raises(PipelineCommandException, match="queue_full"):
            await asyncio.wait_for(predictions(job), 5)
        await predictions(slow)


async def test_a_batch_spreads_over_pipeline_sockets_sockets_each_with_the_pop(compute: FakeComputeAPI,
                                                                              pipeline: FakePipelineAPI):
    pipeline.source_delay = 0.2
    urls = [f"https://images.example/{n}.jpg" for n in range(12)]
    async with worker(compute, pop=PERSON) as endpoint:
        jobs = [await endpoint.load_from(url) for url in urls]
        results = await asyncio.wait_for(asyncio.gather(*(predictions(job) for job in jobs)), 5)
    assert all(r == [prediction(0), prediction(1)] for r in results)
    assert len(pipeline.sockets) == settings.pipeline_sockets == 4
    assert all(socket.pops == [PERSON.model_dump(mode="json")] for socket in pipeline.sockets)
    assert all(socket.sources for socket in pipeline.sockets)
    assert sorted(s["url"] for socket in pipeline.sockets for s in socket.sources) == sorted(urls)


async def test_jobs_one_after_another_stay_on_one_socket(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        for n in range(3):
            assert await predictions(await endpoint.load_from(f"https://images.example/{n}.jpg")) == [
                prediction(0), prediction(1)]
    assert len(pipeline.sockets) == 1


async def test_set_pop_reaches_every_open_socket(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.source_delay = 0.2
    async with worker(compute, pop=PERSON) as endpoint:
        jobs = [await endpoint.load_from(f"https://images.example/{n}.jpg") for n in range(4)]
        await asyncio.wait_for(asyncio.gather(*(predictions(job) for job in jobs)), 5)
        await endpoint.set_pop(VEHICLE)
    assert len(pipeline.sockets) == 4
    assert all(socket.pops == [PERSON.model_dump(mode="json"), VEHICLE.model_dump(mode="json")]
               for socket in pipeline.sockets)


async def test_another_socket_the_pipeline_api_refuses_does_not_hold_up_the_job(compute: FakeComputeAPI,
                                                                               pipeline: FakePipelineAPI):
    pipeline.source_delay = 0.2
    async with worker(compute) as endpoint:
        pipeline.upgrade_answers = [(503, {"Retry-After": "5"})]
        jobs = [await endpoint.load_from(f"https://images.example/{n}.jpg") for n in range(2)]
        results = await asyncio.wait_for(asyncio.gather(*(predictions(job) for job in jobs)), 2)
    assert all(r == [prediction(0), prediction(1)] for r in results)
    assert len(pipeline.sockets) == 1, "the second job went on the open socket instead of waiting 5 s"


async def test_after_the_pipeline_api_refused_another_socket_the_next_jobs_do_not_ask_again_at_once(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.source_delay = 0.05
    async with worker(compute) as endpoint:
        pipeline.upgrade_answers = [(503, {}), (503, {}), (503, {})]
        jobs = [await endpoint.load_from(f"https://images.example/{n}.jpg") for n in range(8)]
        results = await asyncio.wait_for(asyncio.gather(*(predictions(job) for job in jobs)), 5)
    assert all(r == [prediction(0), prediction(1)] for r in results)
    assert len(pipeline.upgrade_answers) == 2
    assert len(pipeline.sockets) == 1


async def test_a_camera_gets_a_socket_of_its_own_and_no_image_of_a_batch_queues_behind_it(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.source_delay = 0.05
    async with worker(compute) as endpoint:
        live = await endpoint.load_from("rtsp://camera.example/stream")
        assert await live.predict() == prediction(0)
        jobs = [await endpoint.load_from(f"https://images.example/{n}.jpg") for n in range(8)]
        results = await asyncio.wait_for(asyncio.gather(*(predictions(job) for job in jobs)), 5)
        await live.cancel()
    assert all(r == [prediction(0), prediction(1)] for r in results)
    assert [s["url"] for s in pipeline.sockets[0].sources] == ["rtsp://camera.example/stream"]
    assert len(pipeline.sockets) == 1 + settings.pipeline_sockets


async def test_a_source_refused_for_another_reason_takes_no_room_on_the_socket(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI, one_socket: None):
    pipeline.refusals = ["invalid_source"]
    async with worker(compute) as endpoint:
        with pytest.raises(PipelineCommandException):
            await predictions(await endpoint.load_from("https://images.example/a.jpg"))
        held = pipeline_backend(endpoint)._sockets[0].held
    assert held == set()


async def test_a_job_waiting_for_room_goes_on_whichever_socket_frees_first(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "pipeline_sockets", 2)
    pipeline.queue_full_at = 1
    async with worker(compute) as endpoint:
        pipeline.source_delay = 1.5
        slow = await endpoint.load_from("https://images.example/slow.jpg")
        await asyncio.sleep(0.05)
        pipeline.source_delay = 0.1
        quick = await endpoint.load_from("https://images.example/quick.jpg")
        waiting = await endpoint.load_from("https://images.example/waiting.jpg")
        result = await asyncio.wait_for(predictions(waiting), 1)
        await asyncio.gather(predictions(slow), predictions(quick))
    assert result == [prediction(0), prediction(1)]


async def test_sockets_the_pipeline_api_closes_together_are_reopened_once(compute: FakeComputeAPI,
                                                                         pipeline: FakePipelineAPI):
    pipeline.source_delay = 0.2
    async with worker(compute) as endpoint:
        jobs = [await endpoint.load_from(f"https://images.example/{n}.jpg") for n in range(8)]
        await asyncio.wait_for(asyncio.gather(*(predictions(job) for job in jobs)), 5)
        backend = pipeline_backend(endpoint)
        await asyncio.gather(*(run.close(1001, "shutting_down") for run in pipeline.runs))
        await asyncio.wait_for(_until(lambda: len(backend._open_sockets()) == 1), 5)
    assert backend._reconnects == 1


async def _until(condition: Callable[[], bool]):
    while not condition():
        await asyncio.sleep(0.01)


# 8. Credential


async def test_an_access_token_is_sent_as_given_on_the_upgrade(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute, api_key=None, access_token="a user token"):
        pass
    assert pipeline.sockets[0].authorization == "Bearer a user token"
    assert compute.exchanges == []


async def test_the_api_key_is_exchanged_and_never_reaches_the_pipeline_api(compute: FakeComputeAPI,
                                                                         pipeline: FakePipelineAPI):
    async with worker(compute):
        pass
    assert compute.exchanges == ["Bearer the api key"]
    assert pipeline.sockets[0].authorization == "Bearer minted-1"


async def test_a_401_on_the_upgrade_exchanges_the_api_key_again(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.upgrade_answers = [(401, {})]
    async with worker(compute):
        pass
    assert pipeline.sockets[0].authorization == "Bearer minted-2"


async def test_a_token_about_to_expire_is_exchanged_before_the_next_upgrade(pipeline: FakePipelineAPI):
    pipeline.idle_after_done = True
    async with FakeComputeAPI(pipeline.url, expires_in=30) as compute:
        async with worker(compute) as endpoint:
            await predictions(await endpoint.load_from("https://images.example/a.jpg"))
            await asyncio.sleep(0.05)
            await predictions(await endpoint.load_from("https://images.example/b.jpg"))
    assert [s.authorization for s in pipeline.sockets] == ["Bearer minted-2", "Bearer minted-3"]


# The sync wrapper


def test_the_sync_worker_runs_on_the_socket(tmp_path: Path):
    async def serve(ready: asyncio.Queue, stop: asyncio.Event):
        async with FakePipelineAPI() as pipeline, FakeComputeAPI(pipeline.url) as compute:
            await ready.put(compute.url)
            await stop.wait()

    loop = asyncio.new_event_loop()
    ready: asyncio.Queue = asyncio.Queue()
    stop = asyncio.Event()
    thread = threading.Thread(target=loop.run_until_complete, args=(serve(ready, stop),), daemon=True)
    thread.start()
    url = asyncio.run_coroutine_threadsafe(ready.get(), loop).result(5)
    try:
        with EyePopSdk.sync_worker(eyepop_url=url, api_key="k", is_pipeline_mode=True, pop=PERSON) as endpoint:
            job = endpoint.load_from("https://images.example/a.jpg")
            assert job.predict() == prediction(0)
            assert job.predict() == prediction(1)
            assert job.predict() is None
    finally:
        loop.call_soon_threadsafe(stop.set)
        thread.join(5)


# Compute units


async def test_a_jobs_milli_compute_units_are_its_sources_total(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.usages = [300, 650]
    pipeline.milli_compute_units = 700
    async with worker(compute) as endpoint:
        job = await endpoint.load_from("https://images.example/a.jpg")
        assert await predictions(job) == [prediction(0), prediction(1)]
        assert job.milli_compute_units == 700


async def test_a_usage_is_the_total_while_the_end_reports_none(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.usages = [300]
    async with worker(compute) as endpoint:
        job = await endpoint.load_from("https://images.example/a.jpg")
        await predictions(job)
        assert job.milli_compute_units == 300


async def test_a_job_without_usage_has_no_milli_compute_units(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        job = await endpoint.load_from("https://images.example/a.jpg")
        await predictions(job)
        assert job.milli_compute_units is None


async def test_a_failed_job_keeps_what_its_calls_used(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    pipeline.milli_compute_units = 40
    async with worker(compute) as endpoint:
        job = await endpoint.load_from("https://images.example/bad.jpg")
        with pytest.raises(PipelineSourceException):
            await predictions(job)
        assert job.milli_compute_units == 40



# 10. Reads by mediaId (spec 025)

PERSON_BOX = {"classLabel": "person", "x": 10.4, "y": 20.0, "width": 30.2, "height": 40.0}


async def test_a_recording_reads_from_the_pipeline_api_by_its_media_id(compute: FakeComputeAPI,
                                                                       pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        job = await endpoint.load_from("https://images.example/a.jpg", media_cache_seconds=600)
        first = (await predictions(job))[0]
        media_id = job.media_id
        assert media_id is not None

        assert await endpoint.media_range(media_id) == (1_000, 9_000)
        assert await endpoint.media_frame(media_id, 5_000, bbox=(1, 2, 3, 4), max_width=160, max_height=120,
                                          wait_ms=500) == pipeline.media_frame
        await endpoint.media_frame(media_id, 5_000, png=True)
        assert await job.media_frame(first, PERSON_BOX) == pipeline.media_frame
        with pytest.raises(ValueError, match="no box"):
            await job.media_frame(first, first["objects"][0])

    reads = pipeline.media_reads
    assert [(r.media_id, r.read) for r in reads] == [(media_id, "range"), (media_id, "frame"), (media_id, "frame"),
                                                     (media_id, "frame")]
    assert {r.authorization for r in reads} == {"Bearer minted-1"}, "the token the socket sends"
    assert reads[1].query == {"timestamp": "5000", "bbox": "1,2,3,4", "maxWidth": "160", "maxHeight": "120",
                              "wait": "500"}
    assert reads[1].accept == "image/jpeg" and reads[2].accept == "image/png"
    # the prediction's timestamp, and the smallest box of whole pixels that holds the object's
    assert reads[3].query == {"timestamp": str(first["timestamp"]), "bbox": "10,20,31,40"}


DATASET_STATUS = {
    "mediaId": "v1.media-of-a", "datasetUuid": "06b22d20-3f8f-776b-8000-6951157417ea", "annotate": True,
    "popName": "sdk-py", "credential": "caller", "startedAt": "2026-12-15T10:00:00Z", "endedAt": None,
    "lastSeenAt": "2026-12-15T10:03:00Z", "coveredNs": 42000000000, "lostFlushes": 0,
    "chunks": {"pending": 2, "done": 5, "dropped": 3}, "drops": {"media_expired": 2, "dataset_refused": 1},
    "assets": 5, "bytesUploaded": 5242880,
}


async def test_a_dataset_recordings_status_reads_from_the_pipeline_api(compute: FakeComputeAPI,
                                                                       pipeline: FakePipelineAPI):
    pipeline.dataset_status = DATASET_STATUS
    async with worker(compute) as endpoint:
        status = await endpoint.dataset_status("v1.media-of-a")
    assert isinstance(status, DatasetStatus)
    assert (status.media_id, status.dataset_uuid, status.annotate, status.pop_name, status.credential) == (
        "v1.media-of-a", "06b22d20-3f8f-776b-8000-6951157417ea", True, "sdk-py", "caller")
    assert status.ended_at is None and status.started_at.isoformat() == "2026-12-15T10:00:00+00:00"
    assert (status.covered_ns, status.lost_flushes, status.assets, status.bytes_uploaded) == (
        42000000000, 0, 5, 5242880)
    assert (status.chunks.pending, status.chunks.done, status.chunks.dropped) == (2, 5, 3)
    assert status.drops == {"media_expired": 2, "dataset_refused": 1}
    read = pipeline.media_reads[0]
    assert (read.media_id, read.read, read.accept, read.query) == ("v1.media-of-a", "dataset", "application/json", {})
    assert read.authorization == "Bearer minted-1"


async def test_a_dataset_recording_not_found_raises_with_its_reason(compute: FakeComputeAPI,
                                                                    pipeline: FakePipelineAPI):
    body = json.dumps({"error": "not found", "reason": "dataset_recording_not_found", "message": "none"}).encode()
    pipeline.media_answers = [(404, {}, body)]
    async with worker(compute) as endpoint:
        with pytest.raises(MediaReadException) as raised:
            await endpoint.dataset_status("v1.media-of-a")
    assert (raised.value.status, raised.value.reason) == (404, "dataset_recording_not_found")


@pytest.mark.parametrize("answer", [
    (200, {}, b"<html>a proxy's page</html>"),
    (200, {}, json.dumps({"mediaId": "v1.media-of-a"}).encode()),
])
async def test_a_status_answer_that_is_not_one_raises_a_media_read_exception(compute: FakeComputeAPI,
                                                                             pipeline: FakePipelineAPI,
                                                                             answer: tuple):
    pipeline.media_answers = [answer]
    async with worker(compute) as endpoint:
        with pytest.raises(MediaReadException, match="not a dataset status") as raised:
            await endpoint.dataset_status("v1.media-of-a")
    assert (raised.value.status, raised.value.error) == (200, "invalid_answer")
    assert raised.value.__cause__ is not None


async def test_a_clip_streams_with_its_bounds_and_units(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        async with await endpoint.media_clip("v1.a-recording", 2_000, 4_000) as clip:
            assert (clip.start_ns, clip.end_ns, clip.milli_compute_units) == (2_000, 4_000, 12)
            assert b"".join([chunk async for chunk in clip]) == pipeline.media_clip
        clip = await endpoint.media_clip("v1.a-recording", 2_000, 4_000, mode="keyframe", wait_ms=0)
        assert await clip.read() == pipeline.media_clip
    assert pipeline.media_reads[0].query == {"start": "2000", "end": "4000", "mode": "exact"}
    assert pipeline.media_reads[1].query == {"start": "2000", "end": "4000", "mode": "keyframe", "wait": "0"}


async def test_a_moment_not_cached_yet_is_asked_again_after_retry_after(compute: FakeComputeAPI,
                                                                        pipeline: FakePipelineAPI):
    not_yet = json.dumps({"error": "not yet", "reason": "media_not_yet_available", "message": "wait"}).encode()
    pipeline.media_answers = [(425, {"Retry-After": "0"}, not_yet)]
    async with worker(compute) as endpoint:
        assert await endpoint.media_frame("v1.a-recording", 5_000) == pipeline.media_frame
    assert len(pipeline.media_reads) == 2


async def test_a_moment_still_missing_at_the_deadline_raises(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                             monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "max_retry_time_secs", 0.0)
    not_yet = json.dumps({"error": "not yet", "reason": "media_not_yet_available", "message": "wait"}).encode()
    pipeline.media_answers = [(425, {"Retry-After": "1"}, not_yet)]
    async with worker(compute) as endpoint:
        with pytest.raises(MediaReadException) as raised:
            await endpoint.media_frame("v1.a-recording", 5_000)
    assert (raised.value.status, raised.value.reason, raised.value.retry_after) == (425, "media_not_yet_available", 1.0)
    assert len(pipeline.media_reads) == 1


async def test_a_retry_is_bounded_by_what_is_left_of_the_budget(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                                  monkeypatch: pytest.MonkeyPatch):
    # the retry after a 425 hangs: it is given up when the budget runs out, and the 425 is raised
    monkeypatch.setattr(settings, "max_retry_time_secs", 1.0)
    not_yet = json.dumps({"error": "not yet", "reason": "media_not_yet_available", "message": "wait"}).encode()
    pipeline.media_answers = [(425, {"Retry-After": "0"}, not_yet)]
    pipeline.media_stalls = [0.0, 30.0]
    async with worker(compute) as endpoint:
        started = asyncio.get_running_loop().time()
        with pytest.raises(MediaReadException) as raised:
            await endpoint.media_frame("v1.a-recording", 5_000)
        elapsed = asyncio.get_running_loop().time() - started
    assert (raised.value.status, raised.value.reason) == (425, "media_not_yet_available")
    assert len(pipeline.media_reads) == 2
    assert 0.9 <= elapsed < 5.0, elapsed


async def test_an_accepted_clip_streams_past_the_budget(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                        monkeypatch: pytest.MonkeyPatch):
    # only the answer's headers are bounded: the clip it starts is read for as long as it streams
    monkeypatch.setattr(settings, "max_retry_time_secs", 1.0)
    not_yet = json.dumps({"error": "not yet", "reason": "media_not_yet_available", "message": "wait"}).encode()
    pipeline.media_answers = [(425, {"Retry-After": "0"}, not_yet)]
    pipeline.media_clip_chunk_delay = 0.2
    async with worker(compute) as endpoint:
        started = asyncio.get_running_loop().time()
        clip = await endpoint.media_clip("v1.a-recording", 2_000, 4_000)
        assert await clip.read() == pipeline.media_clip
        assert asyncio.get_running_loop().time() - started > 1.0
    assert len(pipeline.media_reads) == 2


@pytest.mark.parametrize("refusal", [
    {"error": "overloaded", "message": "at capacity"},
    {"error": "service unavailable", "reason": "overloaded", "message": "at capacity"},
])
async def test_a_read_refused_overloaded_is_asked_again_after_retry_after(compute: FakeComputeAPI,
                                                                         pipeline: FakePipelineAPI,
                                                                         refusal: dict):
    # reads pass the pipeline API's limiter as sockets do: a 503 overloaded is retried as a 425 is
    pipeline.media_answers = [(503, {"Retry-After": "0"}, json.dumps(refusal).encode())]
    async with worker(compute) as endpoint:
        assert await endpoint.media_range("v1.a-recording") == (1_000, 9_000)
    assert len(pipeline.media_reads) == 2


async def test_a_read_still_overloaded_at_the_deadline_raises(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                              monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "max_retry_time_secs", 1.0)
    overloaded = json.dumps({"error": "overloaded", "reason": "overloaded", "message": "at capacity"}).encode()
    pipeline.media_answers = [(503, {"Retry-After": "0"}, overloaded), (503, {"Retry-After": "5"}, overloaded)]
    async with worker(compute) as endpoint:
        with pytest.raises(MediaReadException) as raised:
            await endpoint.media_frame("v1.a-recording", 5_000)
    assert (raised.value.status, raised.value.reason, raised.value.retry_after) == (503, "overloaded", 5.0)
    assert len(pipeline.media_reads) == 2


@pytest.mark.parametrize(("status", "reason"), [
    (400, "invalid_media_id"), (403, "no_account"), (404, "stream_not_found"), (410, "media_expired"),
    (503, "media_cache_not_configured"),
])
async def test_a_refused_read_raises_with_the_answers_reason(compute: FakeComputeAPI, pipeline: FakePipelineAPI,
                                                             status: int, reason: str):
    body = json.dumps({"error": "refused", "reason": reason, "message": "the answer's message"}).encode()
    pipeline.media_answers = [(status, {}, body)]
    async with worker(compute) as endpoint:
        with pytest.raises(MediaReadException) as raised:
            await endpoint.media_range("v1.a-recording")
    assert (raised.value.status, raised.value.error, raised.value.reason, raised.value.message) == (
        status, "refused", reason, "the answer's message")
    assert len(pipeline.media_reads) == 1, "only a 425 is asked again"


async def test_a_read_answered_401_exchanges_the_api_key_once_more(compute: FakeComputeAPI,
                                                                   pipeline: FakePipelineAPI):
    pipeline.media_answers = [(401, {}, b'{"error": "unauthorized"}')]
    async with worker(compute) as endpoint:
        assert await endpoint.media_range("v1.a-recording") == (1_000, 9_000)
    assert [r.authorization for r in pipeline.media_reads] == ["Bearer minted-1", "Bearer minted-2"]


# paced and realTime (eyepop-pipeline#480, eyepop-instance#856)


class _CameraStream:
    """A stream that says it is sent as captured, as eyepop.relay.RtspRelayStream does."""

    real_time = True

    def __init__(self, *pieces: bytes):
        self.pieces = pieces

    async def __aiter__(self):
        for piece in self.pieces:
            yield piece


def _all_sources(pipeline: FakePipelineAPI) -> list[dict]:
    """Every setSource, on whichever socket, in the order the fake took them.

    Not grouped by socket: a live source holds its socket, and the next one can open a new socket before the
    cancelled one's ends, so socket order is not upload order.
    """
    return pipeline.set_sources


def _pieces(*pieces: bytes):
    async def gen():
        for piece in pieces:
            yield piece
    return gen()


async def test_a_live_stream_upload_is_not_paced(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    """Not paced, it says realTime, so that a pipeline API from before eyepop-instance#856 does not pace it either."""
    async with worker(compute) as endpoint:
        live = await endpoint.upload_stream(_pieces(b"ts ", b"bytes"), "video/mp2t", is_live=True)
        assert await live.predict() == prediction(0)
        await live.cancel()
    source = pipeline.sockets[0].sources[0]
    assert (source["live"], source["realTime"]) == (True, True)
    assert "paced" not in source


async def test_a_live_upload_marked_real_time_is_not_paced(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        live = await endpoint.upload_stream(_pieces(b"ts ", b"bytes"), "video/mp2t", is_live=True, real_time=True)
        assert await live.predict() == prediction(0)
        await live.cancel()
    source = pipeline.sockets[0].sources[0]
    assert (source["live"], source["realTime"]) == (True, True)
    assert "paced" not in source


async def test_a_live_stream_upload_paced_says_so(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        paced = await endpoint.upload_stream(_pieces(b"recorded"), "video/mp2t", is_live=True, paced=True)
        assert await paced.predict() == prediction(0)
        await paced.cancel()
        legacy = await endpoint.upload_stream(_CameraStream(b"ts"), "video/mp2t", is_live=True, real_time=False)
        assert await legacy.predict() == prediction(0)
        await legacy.cancel()
    for source in _all_sources(pipeline):
        assert source["paced"] is True
        assert "realTime" not in source


async def test_a_live_file_upload_is_paced(compute: FakeComputeAPI, pipeline: FakePipelineAPI, tmp_path):
    recording = tmp_path / "recording.ts"
    recording.write_bytes(b"recorded")
    async with worker(compute) as endpoint:
        paced = await endpoint.upload(str(recording), is_live=True)
        assert await paced.predict() == prediction(0)
        await paced.cancel()
        unpaced = await endpoint.upload(str(recording), is_live=True, paced=False)
        assert await unpaced.predict() == prediction(0)
        await unpaced.cancel()
        await predictions(await endpoint.upload(str(recording)))
    paced_source, unpaced_source, file_source = _all_sources(pipeline)
    assert paced_source["paced"] is True and "realTime" not in paced_source
    assert unpaced_source["realTime"] is True and "paced" not in unpaced_source
    assert "paced" not in file_source and "realTime" not in file_source and "live" not in file_source


async def test_a_stream_that_says_it_is_real_time_is_not_paced(compute: FakeComputeAPI,
                                                               pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        live = await endpoint.upload_stream(_CameraStream(b"ts ", b"bytes"), "video/mp2t", is_live=True)
        assert await live.predict() == prediction(0)
        await live.cancel()
        await predictions(await endpoint.upload_stream(_CameraStream(b"ts"), "video/mp2t"))
    live_source, file_source = _all_sources(pipeline)
    assert live_source["realTime"] is True and "paced" not in live_source
    assert "realTime" not in file_source and "live" not in file_source and "paced" not in file_source


async def test_real_time_without_is_live_raises(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    async with worker(compute) as endpoint:
        with pytest.raises(ValueError, match="is_live"):
            await endpoint.upload_stream(_pieces(b"x"), "video/mp2t", real_time=True)
    assert pipeline.sockets == [] or pipeline.sockets[0].sources == []


async def test_paced_without_is_live_raises(compute: FakeComputeAPI, pipeline: FakePipelineAPI, tmp_path):
    recording = tmp_path / "recording.ts"
    recording.write_bytes(b"recorded")
    async with worker(compute) as endpoint:
        with pytest.raises(ValueError, match="is_live"):
            await endpoint.upload_stream(_pieces(b"x"), "video/mp2t", paced=True)
        with pytest.raises(ValueError, match="is_live"):
            await endpoint.upload(str(recording), paced=True)
    assert pipeline.sockets == [] or pipeline.sockets[0].sources == []


async def test_paced_and_real_time_with_the_same_value_raise(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    """real_time=True means unpaced and real_time=False paced: the same value for both contradicts itself."""
    async with worker(compute) as endpoint:
        for same in (True, False):
            with pytest.raises(ValueError, match="contradict"):
                await endpoint.upload_stream(_pieces(b"x"), "video/mp2t", is_live=True, paced=same, real_time=same)
    assert pipeline.sockets == [] or pipeline.sockets[0].sources == []


async def test_an_older_pipeline_api_gets_the_live_upload_again_without_real_time(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI, caplog: pytest.LogCaptureFixture):
    pipeline.knows_real_time = False
    with caplog.at_level(logging.WARNING, logger="eyepop"):
        async with worker(compute) as endpoint:
            first = await endpoint.upload_stream(_pieces(b"first ", b"camera"), "video/mp2t", is_live=True)
            assert await first.predict() == prediction(0)
            await first.cancel()
            second = await endpoint.upload_stream(_pieces(b"second"), "video/mp2t", is_live=True, real_time=True)
            assert await second.predict() == prediction(0)
            await second.cancel()
    refused, first_sent, second_sent = _all_sources(pipeline)
    assert refused["realTime"] is True
    assert "realTime" not in first_sent and "realTime" not in second_sent
    # nothing of the caller's stream was read into the refused source
    media = {id_: m for socket in pipeline.sockets for id_, m in socket.media.items()}
    assert refused["id"] not in media
    assert media[first_sent["id"]] == {None: b"first camera"}
    assert media[second_sent["id"]] == {None: b"second"}
    warned = [r for r in caplog.records if "does not take realTime" in r.getMessage()]
    assert len(warned) == 1


async def test_live_uploads_refused_together_for_real_time_each_go_again(compute: FakeComputeAPI,
                                                                         pipeline: FakePipelineAPI,
                                                                         caplog: pytest.LogCaptureFixture):
    pipeline.knows_real_time = False
    with caplog.at_level(logging.WARNING, logger="eyepop"):
        async with worker(compute) as endpoint:
            jobs = [await endpoint.upload_stream(_pieces(b"cam %d" % n), "video/mp2t", is_live=True)
                    for n in range(2)]
            for job in jobs:
                assert await job.predict() == prediction(0)
                await job.cancel()
    sent = [s for s in _all_sources(pipeline) if "realTime" not in s]
    assert len(sent) == 2
    assert len([r for r in caplog.records if "does not take realTime" in r.getMessage()]) == 1


async def test_an_older_pipeline_api_gets_the_paced_upload_again_without_paced(
        compute: FakeComputeAPI, pipeline: FakePipelineAPI, caplog: pytest.LogCaptureFixture):
    """A pipeline API from before eyepop-instance#856 paces every live upload, so the upload goes on paced without it."""
    pipeline.knows_paced = False
    with caplog.at_level(logging.WARNING, logger="eyepop"):
        async with worker(compute) as endpoint:
            first = await endpoint.upload_stream(_pieces(b"first ", b"recording"), "video/mp2t", is_live=True,
                                                 paced=True)
            assert await first.predict() == prediction(0)
            await first.cancel()
            second = await endpoint.upload_stream(_pieces(b"second"), "video/mp2t", is_live=True, paced=True)
            assert await second.predict() == prediction(0)
            await second.cancel()
            unpaced = await endpoint.upload_stream(_pieces(b"camera"), "video/mp2t", is_live=True)
            assert await unpaced.predict() == prediction(0)
            await unpaced.cancel()
    refused, first_sent, second_sent, unpaced_sent = _all_sources(pipeline)
    assert refused["paced"] is True
    for source in (first_sent, second_sent):
        assert "paced" not in source and "realTime" not in source
    assert unpaced_sent["realTime"] is True
    # nothing of the caller's stream was read into the refused source
    media = {id_: m for socket in pipeline.sockets for id_, m in socket.media.items()}
    assert refused["id"] not in media
    assert media[first_sent["id"]] == {None: b"first recording"}
    assert media[second_sent["id"]] == {None: b"second"}
    warned = [r for r in caplog.records if "does not take paced" in r.getMessage()]
    assert len(warned) == 1


async def test_live_uploads_refused_together_for_paced_each_go_again(compute: FakeComputeAPI,
                                                                     pipeline: FakePipelineAPI,
                                                                     caplog: pytest.LogCaptureFixture):
    pipeline.knows_paced = False
    with caplog.at_level(logging.WARNING, logger="eyepop"):
        async with worker(compute) as endpoint:
            jobs = [await endpoint.upload_stream(_pieces(b"rec %d" % n), "video/mp2t", is_live=True, paced=True)
                    for n in range(2)]
            for job in jobs:
                assert await job.predict() == prediction(0)
                await job.cancel()
    sent = [s for s in _all_sources(pipeline) if "paced" not in s]
    assert len(sent) == 2
    assert len([r for r in caplog.records if "does not take paced" in r.getMessage()]) == 1


async def test_another_invalid_request_on_a_real_time_upload_still_raises(compute: FakeComputeAPI,
                                                                          pipeline: FakePipelineAPI):
    pipeline.refusals = ["invalid_request"]
    async with worker(compute) as endpoint:
        job = await endpoint.upload_stream(_pieces(b"x"), "video/mp2t", is_live=True, real_time=True)
        with pytest.raises(PipelineCommandException):
            await job.predict()
    assert len(pipeline.sockets[0].sources) == 1


async def test_another_invalid_request_on_a_paced_upload_still_raises(compute: FakeComputeAPI,
                                                                      pipeline: FakePipelineAPI):
    pipeline.refusals = ["invalid_request"]
    async with worker(compute) as endpoint:
        job = await endpoint.upload_stream(_pieces(b"x"), "video/mp2t", is_live=True, paced=True)
        with pytest.raises(PipelineCommandException):
            await job.predict()
    assert len(pipeline.sockets[0].sources) == 1


def test_only_a_single_live_upload_takes_paced_or_real_time():
    from eyepop.worker.pipeline_backend import _set_source_command
    upload = _UploadSource(lambda: io.BytesIO(b""), "video/mp2t")
    unpaced = WorkerSource(uploads=[upload], is_live=True)
    paced = WorkerSource(uploads=[upload], is_live=True, paced=True)
    assert _set_source_command("a", unpaced)["realTime"] is True
    assert "paced" not in _set_source_command("a", unpaced)
    assert "realTime" not in _set_source_command("a", unpaced, real_time=False)
    assert _set_source_command("a", paced)["paced"] is True
    assert "realTime" not in _set_source_command("a", paced)
    assert "paced" not in _set_source_command("a", paced, paced=False)
    assert "realTime" not in _set_source_command("a", paced, paced=False)
    for source in (WorkerSource(uploads=[upload]),
                   WorkerSource(uploads=[upload, upload], group=True, is_live=True),
                   WorkerSource(uploads=[upload, upload], group=True, is_live=True, paced=True),
                   WorkerSource(urls=["rtsp://cam"], is_live=True),
                   WorkerSource(urls=["https://example.com/a.mp4"], is_live=True, paced=True)):
        command = _set_source_command("a", source)
        assert "realTime" not in command and "paced" not in command


def test_the_relay_stream_says_it_is_real_time():
    from eyepop.relay import RtspRelayStream
    assert RtspRelayStream.real_time is True


@pytest.mark.parametrize("is_pipeline_mode", [True, False])
def test_a_worker_endpoint_takes_no_dataset_uuid(is_pipeline_mode: bool):
    # SDK-35: never officially supported, and a worker session's datasetUuid wrote nothing
    with pytest.raises(TypeError, match="dataset_uuid"):
        EyePopSdk.async_worker(is_pipeline_mode=is_pipeline_mode, api_key="k", dataset_uuid="a-dataset")  # pyright: ignore[reportCallIssue]
