"""Relayed ad-hoc pipelines (eyepop-instance ADR-0034, spec 026): an on-premise instance runs the pop in the cloud."""
import asyncio
import io
import json
from types import MethodType

import aiohttp
import pytest
from aioresponses import CallbackResult, aioresponses

from eyepop import EyePopSdk
from eyepop.worker.dataset import DatasetRecording
from eyepop.worker.outputs import MqttTarget, Output, WebhookTarget
from eyepop.worker.session_backend import SessionBackend
from eyepop.worker.worker_endpoint import WorkerEndpoint
from eyepop.worker.worker_jobs import WorkerSource, _UploadSource
from eyepop.worker.worker_types import InferenceComponent, Pop, PredictionVersion

LOCAL = "http://127.0.0.1:8080"
PERSON = Pop(components=[InferenceComponent(ability="eyepop.person:latest")])
VEHICLE = Pop(components=[InferenceComponent(ability="eyepop.vehicle:latest")])
HOOK = "https://hooks.example.com/eyepop"
DATASET_UUID = "06b22d203f8f776b80006951157417ea"


@pytest.fixture(autouse=True)
def no_environment(monkeypatch: pytest.MonkeyPatch):
    for name in ("EYEPOP_URL", "EYEPOP_API_KEY", "EYEPOP_SECRET_KEY", "EYEPOP_ACCESS_TOKEN", "EYEPOP_POP_ID",
                 "EYEPOP_SESSION_UUID", "EYEPOP_PIPELINE_MODE", "EYEPOP_LOCAL_MODE", "EYEPOP_ENV"):
        monkeypatch.delenv(name, raising=False)


def relayed(**options) -> WorkerEndpoint:
    options.setdefault("pop", PERSON)
    endpoint = EyePopSdk.async_worker(is_local_mode=True, relay=True, **options)
    assert isinstance(endpoint.backend, SessionBackend)
    return endpoint


# Where relay is taken


def test_relay_is_refused_against_a_cloud_endpoint():
    with pytest.raises(ValueError, match="relay is for an on-premise instance"):
        EyePopSdk.async_worker(api_key="k", relay=True)
    with pytest.raises(ValueError, match="relay is for an on-premise instance"):
        EyePopSdk.async_worker(api_key="k", is_pipeline_mode=False, relay=True)
    with pytest.raises(ValueError, match="the pipeline API already runs in the cloud"):
        EyePopSdk.async_worker(is_local_mode=True, is_pipeline_mode=True, relay=True)
    with pytest.raises(ValueError, match="relay is for an on-premise instance"):
        EyePopSdk.sync_worker(api_key="k", relay=True)


def test_relay_in_local_mode_is_a_session_on_the_instance():
    endpoint = relayed()
    assert endpoint.relay is True
    assert endpoint.backend.relay is True
    # the session is only looked up, so the instance does not start a local pipeline of the pop
    assert endpoint.compute_ctx is not None and endpoint.compute_ctx.pop is None


# What a relayed source takes


def test_a_relayed_source_asks_for_prediction_version_4():
    endpoint = relayed()
    source = WorkerSource(urls=["https://videos.example/a.mp4"])
    endpoint.backend.accept(source)
    assert source.version == PredictionVersion.V4
    endpoint.backend.accept(WorkerSource(urls=["https://videos.example/a.mp4"], version=PredictionVersion.V4))


def test_a_relayed_source_asking_for_another_version_is_refused():
    endpoint = relayed()
    with pytest.raises(ValueError, match="prediction version 4 only, not 3"):
        endpoint.backend.accept(WorkerSource(urls=["https://videos.example/a.mp4"], version=PredictionVersion.V3))


def test_a_relayed_source_records_nothing_and_needs_a_pop():
    endpoint = relayed()
    with pytest.raises(ValueError, match="media_cache_seconds is not taken on a relayed pipeline"):
        endpoint.backend.accept(WorkerSource(urls=["rtsp://camera/stream"], media_cache_seconds=60))
    without_pop = relayed(pop=None)
    with pytest.raises(ValueError, match="a relayed pipeline needs a pop"):
        without_pop.backend.accept(WorkerSource(urls=["rtsp://camera/stream"]))


def test_a_relayed_source_takes_a_dataset_but_a_group_does_not():
    # the instance records a relayed source to a dataset as its own sources (AIW-229); no group is recorded
    endpoint = relayed()
    endpoint.backend.accept(WorkerSource(urls=["rtsp://camera/stream"], dataset=DatasetRecording(uuid=DATASET_UUID)))
    with pytest.raises(ValueError, match="dataset is not taken for a group"):
        endpoint.backend.accept(WorkerSource(urls=["https://images.example/a.jpg", "https://images.example/b.jpg"],
                                             group=True, dataset=DatasetRecording(uuid=DATASET_UUID)))


def test_a_relayed_sources_outputs_follow_the_clouds_rules():
    endpoint = relayed()
    endpoint.backend.accept(WorkerSource(urls=["rtsp://camera/stream"], outputs=[
        Output(name="crm", type="webhook", webhook=WebhookTarget(url=HOOK), events=["stream.status_changed"])]))
    with pytest.raises(ValueError, match="webhooks only"):
        endpoint.backend.accept(WorkerSource(urls=["rtsp://camera/stream"], outputs=[
            Output(name="m", type="mqtt", mqtt=MqttTarget(brokerUrl="tcp://broker:1883"))]))
    with pytest.raises(ValueError, match="is not delivered here"):
        endpoint.backend.accept(WorkerSource(urls=["rtsp://camera/stream"], outputs=[
            Output(name="crm", type="webhook", webhook=WebhookTarget(url=HOOK), events=["track.ended"])]))


def test_a_session_that_is_not_relayed_keeps_its_default_version():
    endpoint = EyePopSdk.async_worker(is_local_mode=True, pop=PERSON)
    source = WorkerSource(urls=["https://videos.example/a.mp4"])
    endpoint.backend.accept(source)
    assert source.version is None
    assert source.version_or_default() == PredictionVersion.V3


# The relayed pipeline on the instance


def instance_session(mock: aioresponses):
    mock.get(f"{LOCAL}/v1/sessions", status=200, repeat=True, body=json.dumps([{
        "session_uuid": "local",
        "session_endpoint": LOCAL,
        "access_token": "<local access token>",
        "pipelines": [],
        "session_status": "running",
    }]))


async def test_a_relayed_endpoint_creates_its_pipeline_with_relay_and_sends_version_4():
    with aioresponses() as mock:
        await _test_a_relayed_endpoint_creates_its_pipeline_with_relay_and_sends_version_4(mock)


async def _test_a_relayed_endpoint_creates_its_pipeline_with_relay_and_sends_version_4(mock: aioresponses):
    instance_session(mock)
    creates: list[dict] = []
    sources: list[dict] = []

    def create(url, **kwargs) -> CallbackResult:
        creates.append(kwargs["json"])
        return CallbackResult(status=200, body=json.dumps({"id": f"relayed-{len(creates)}"}))

    def set_source(url, **kwargs) -> CallbackResult:
        sources.append(json.loads(kwargs["data"]))
        return CallbackResult(status=200, body=json.dumps(
            {"backlog": True, "source_id": "s", "timestamp": 0, "source_width": 640, "source_height": 480}))

    mock.post(f"{LOCAL}/pipelines", callback=create, repeat=True)
    mock.patch(f"{LOCAL}/pipelines/relayed-1/source?mode=queue&processing=sync", callback=set_source)
    mock.delete(f"{LOCAL}/pipelines/relayed-1", status=204)

    endpoint = relayed()
    try:
        await endpoint.connect()
        job = await endpoint.load_from("https://videos.example/a.mp4", outputs=[
            Output(name="crm", type="webhook", webhook=WebhookTarget(url=HOOK))])
        result = await job.predict()
        assert result is not None and result["backlog"] is True
    finally:
        await endpoint.disconnect()

    assert len(creates) == 1
    assert creates[0]["relay"] is True
    assert creates[0]["pop"] == PERSON.model_dump()
    assert sources[0]["version"] == 4
    assert sources[0]["outputs"] == [{"name": "crm", "type": "webhook", "webhook": {"url": HOOK}}]
    # never the local session create, which would resolve the pop on the instance
    assert not [key for key in mock.requests if key[0] == "POST" and "/v1/sessions" in str(key[1])]
    assert ("DELETE", f"{LOCAL}/pipelines/relayed-1") in [(k[0], str(k[1])) for k in mock.requests]


async def test_set_pop_on_a_relayed_endpoint_starts_another_relayed_pipeline():
    with aioresponses() as mock:
        await _test_set_pop_on_a_relayed_endpoint_starts_another_relayed_pipeline(mock)


async def _test_set_pop_on_a_relayed_endpoint_starts_another_relayed_pipeline(mock: aioresponses):
    instance_session(mock)
    creates: list[dict] = []
    deleted: list[str] = []

    def create(url, **kwargs) -> CallbackResult:
        creates.append(kwargs["json"])
        return CallbackResult(status=200, body=json.dumps({"id": f"relayed-{len(creates)}"}))

    def delete(url, **kwargs) -> CallbackResult:
        deleted.append(str(url).rsplit("/", 1)[1])
        return CallbackResult(status=204)

    mock.post(f"{LOCAL}/pipelines", callback=create, repeat=True)
    for pipeline_id in ("relayed-1", "relayed-2"):
        mock.delete(f"{LOCAL}/pipelines/{pipeline_id}", callback=delete)

    endpoint = relayed()
    try:
        await endpoint.connect()
        await endpoint.set_pop(PERSON)
        await endpoint.set_pop(VEHICLE)
    finally:
        await endpoint.disconnect()

    assert [c["pop"] for c in creates] == [PERSON.model_dump(), VEHICLE.model_dump()]
    assert all(c["relay"] is True for c in creates)
    assert deleted == ["relayed-1", "relayed-2"]
    # a relayed pipeline's pop does not change in place
    assert not [key for key in mock.requests if key[0] == "PATCH"]


async def test_an_upload_on_a_relayed_endpoint_sends_version_4():
    endpoint = relayed()
    source = WorkerSource(uploads=[_UploadSource(lambda: io.BytesIO(b"x"), "video/mp4")])
    endpoint.backend.accept(source)
    assert source.version == PredictionVersion.V4


# Replacing a relayed pipeline's pop


def stubbed_backend() -> tuple[WorkerEndpoint, SessionBackend, list, list]:
    """A relayed endpoint whose pipeline creates and deletes are recorded instead of sent."""
    endpoint = relayed()
    backend = endpoint.backend
    assert isinstance(backend, SessionBackend)
    backend.worker_config = {"session_endpoint": LOCAL, "pipeline_id": "", "endpoints": []}
    endpoint.client_session = object()  # type: ignore[assignment]
    created: list[tuple[str, Pop | None]] = []
    deleted: list[str] = []

    async def create(self):
        await asyncio.sleep(0.01)
        pipeline_id = f"relayed-{len(created) + 1}"
        created.append((pipeline_id, self.endpoint.pop))
        self.worker_config["pipeline_id"] = pipeline_id
        self._owns_pipeline_id = True
        return {"id": pipeline_id}

    async def delete(self, base_url, pipeline_id, timeout=None):
        deleted.append(pipeline_id)

    backend._create_pipeline = MethodType(create, backend)  # type: ignore[method-assign]
    backend._delete_pipeline = MethodType(delete, backend)  # type: ignore[method-assign]
    return endpoint, backend, created, deleted


async def test_set_pop_waits_for_a_create_in_flight_and_replaces_its_pipeline():
    endpoint, backend, created, deleted = stubbed_backend()
    in_flight = asyncio.create_task(backend._ensure_pipeline_started())
    await asyncio.sleep(0)  # the create for the first pop holds the lock
    await backend.set_pop(VEHICLE)
    await in_flight
    assert created == [("relayed-1", PERSON), ("relayed-2", VEHICLE)]
    assert deleted == ["relayed-1"]
    assert backend.worker_config is not None and backend.worker_config["pipeline_id"] == "relayed-2"
    assert endpoint.pop == VEHICLE


async def test_a_stop_that_fails_keeps_the_old_pipeline_and_its_pop():
    endpoint, backend, created, _ = stubbed_backend()
    await backend._ensure_pipeline_started()

    async def refuse(self, base_url, pipeline_id, timeout=None):
        raise aiohttp.ClientResponseError(None, (), status=500)  # type: ignore[arg-type]

    backend._delete_pipeline = MethodType(refuse, backend)  # type: ignore[method-assign]
    with pytest.raises(aiohttp.ClientResponseError):
        await backend.set_pop(VEHICLE)
    assert endpoint.pop == PERSON
    assert backend.worker_config is not None and backend.worker_config["pipeline_id"] == "relayed-1"
    assert backend._owns_pipeline_id
    assert created == [("relayed-1", PERSON)]


async def test_a_stop_that_is_cancelled_keeps_the_old_pipeline_and_its_pop():
    endpoint, backend, _, _ = stubbed_backend()
    await backend._ensure_pipeline_started()

    async def hang(self, base_url, pipeline_id, timeout=None):
        await asyncio.Event().wait()

    backend._delete_pipeline = MethodType(hang, backend)  # type: ignore[method-assign]
    replacing = asyncio.create_task(backend.set_pop(VEHICLE))
    await asyncio.sleep(0.01)
    replacing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await replacing
    assert endpoint.pop == PERSON
    assert backend.worker_config is not None and backend.worker_config["pipeline_id"] == "relayed-1"


async def test_a_pipeline_already_gone_is_replaced():
    endpoint, backend, created, _ = stubbed_backend()
    await backend._ensure_pipeline_started()

    async def gone(self, base_url, pipeline_id, timeout=None):
        raise aiohttp.ClientResponseError(None, (), status=404)  # type: ignore[arg-type]

    backend._delete_pipeline = MethodType(gone, backend)  # type: ignore[method-assign]
    await backend.set_pop(VEHICLE)
    assert created[-1] == ("relayed-2", VEHICLE)
    assert endpoint.pop == VEHICLE
