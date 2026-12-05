"""Source outputs and the caller's events (eyepop-instance ADR-0035, spec 027)."""
import io
import json
import time
from collections.abc import AsyncIterator

import pytest
from aioresponses import CallbackResult, aioresponses
from pydantic import ValidationError

from eyepop import EyePopSdk
from eyepop.data.types.prediction import Prediction
from eyepop.worker.outputs import (
    CLOUD_OUTPUT_TYPES,
    DatasetTarget,
    MqttTarget,
    Output,
    OutputBatch,
    OutputEvent,
    OutputFormat,
    OutputRetry,
    WebhookTarget,
)
from eyepop.worker.pipeline_backend import _set_source_command
from eyepop.worker.session_backend import _asset_body, _url_body
from eyepop.worker.worker_jobs import WorkerSource, _UploadSource
from eyepop.worker.worker_types import InferenceComponent, Pop
from tests.worker.base_endpoint_test import BaseEndpointTest
from tests.worker.pipeline_fakes import FakeComputeAPI, FakePipelineAPI

HOOK = "https://hooks.example.com/eyepop"


def webhook(name: str = "crm", **options) -> Output:
    return Output(name=name, type="webhook", webhook=WebhookTarget(url=HOOK), **options)


# The models


def test_a_webhook_output_is_sent_in_camel_case():
    output = Output(
        name="crm", type="webhook",
        webhook=WebhookTarget(url=HOOK, timeout="5s", headers={"Authorization": "Bearer x"}),
        events=[OutputEvent.PREDICTION_SELECTED, OutputEvent.STREAM_STATUS_CHANGED],
        format=OutputFormat.ENVELOPE_ONLY,
        queue=500,
        batch=OutputBatch(maxEvents=10, maxDelay="2s"),
        retry=OutputRetry(initialBackoff="500ms", maxBackoff="30s", giveUpAfter="1h"),
    )
    assert output.wire() == {
        "name": "crm", "type": "webhook",
        "events": ["prediction.selected", "stream.status_changed"],
        "format": "envelopeOnly", "queue": 500,
        "webhook": {"url": HOOK, "timeout": "5s", "headers": {"Authorization": "Bearer x"}},
        "batch": {"maxEvents": 10, "maxDelay": "2s"},
        "retry": {"initialBackoff": "500ms", "maxBackoff": "30s", "giveUpAfter": "1h"},
    }
    assert webhook().wire() == {"name": "crm", "type": "webhook", "webhook": {"url": HOOK}}


def test_an_output_is_also_taken_as_a_dict():
    output = Output.model_validate({"name": "crm", "type": "webhook", "webhook": {"url": HOOK},
                                    "batch": {"maxEvents": 5}})
    assert output.batch == OutputBatch(maxEvents=5)


@pytest.mark.parametrize("options, message", [
    ({"events": ["prediction.made", "prediction.tracked"]}, "prediction.made already holds"),
    ({"name": " "}, "name is required"),
    ({"queue": 100_001}, "less than or equal"),
    ({"queue": -1}, "greater than or equal"),
    ({"batch": {"maxEvents": 0}}, "greater than or equal"),
    ({"batch": {"maxEvents": 1001}}, "less than or equal"),
    ({"batch": {"maxEvents": 1, "maxDelay": "61s"}}, "at most 60s"),
    ({"batch": {"maxEvents": 1, "maxDelay": "soon"}}, "is not a duration"),
    ({"retry": {"giveUpAfter": "61m"}}, "at most 1h"),
    ({"retry": {"initialBackoff": "0s"}}, "must be above 0"),
    ({"retry": {"initialBackoff": "2s", "maxBackoff": "1s"}}, "at least retry.initialBackoff"),
    # the server's default maxBackoff is 60s
    ({"retry": {"initialBackoff": "2m"}}, "at least retry.initialBackoff"),
    ({"format": "compact"}, "format"),
])
def test_an_output_the_server_refuses_is_refused(options: dict, message: str):
    fields = {"name": "crm", "type": "webhook", "webhook": {"url": HOOK}, **options}
    with pytest.raises(ValidationError, match=message):
        Output.model_validate(fields)


@pytest.mark.parametrize("url, message", [
    ("ftp://hooks.example.com/x", "http or https"),
    ("https:///path", "has no host"),
    ("", "required"),
])
def test_a_webhook_url_must_be_http_with_a_host(url: str, message: str):
    with pytest.raises(ValidationError, match=message):
        WebhookTarget(url=url)


def test_a_webhook_output_needs_its_webhook_and_batch_is_for_webhook_and_stdout():
    with pytest.raises(ValidationError, match="webhook.url is required"):
        Output(name="crm", type="webhook")
    with pytest.raises(ValidationError, match="batch is for webhook and stdout"):
        Output(name="m", type="mqtt", mqtt=MqttTarget(brokerUrl="tcp://broker:1883"),
               batch=OutputBatch(maxEvents=2))
    assert Output(name="s", type="stdout", batch=OutputBatch(maxEvents=2)).wire()["batch"] == {"maxEvents": 2}


# Dataset outputs (ADR-0037)

DATASET = "4f1c0d1e-0000-4000-8000-000000000001"


def dataset(name: str = "ds", events: list[str] | None = None, **target) -> Output:
    return Output(name=name, type="dataset", dataset=DatasetTarget(dataset_uuid=DATASET, **target),
                  events=events if events is not None else [OutputEvent.PREDICTION_TRACKED])


def test_a_dataset_output_is_sent_in_camel_case():
    output = dataset(events=["prediction.selected", "stream.status_changed"], partition="train",
                     tags=["site:berlin"], max_assets_per_minute=2, annotation_source="people-counter")
    assert output.wire() == {
        "name": "ds", "type": "dataset", "events": ["prediction.selected", "stream.status_changed"],
        "dataset": {"datasetUuid": DATASET, "mode": "image", "partition": "train", "tags": ["site:berlin"],
                    "maxAssetsPerMinute": 2, "annotationSource": "people-counter"},
    }
    assert dataset().wire()["dataset"] == {"datasetUuid": DATASET, "mode": "image"}
    assert "dataset" in CLOUD_OUTPUT_TYPES


def test_a_dataset_output_is_also_taken_as_a_dict_in_either_spelling():
    camel = Output.model_validate({"name": "ds", "type": "dataset", "events": ["prediction.tracked"],
                                   "dataset": {"datasetUuid": DATASET, "maxAssetsPerMinute": 3,
                                               "annotationSource": "people"}})
    snake = Output.model_validate({"name": "ds", "type": "dataset", "events": ["prediction.tracked"],
                                   "dataset": {"dataset_uuid": DATASET, "max_assets_per_minute": 3,
                                               "annotation_source": "people"}})
    assert camel == snake == dataset(max_assets_per_minute=3, annotation_source="people")


@pytest.mark.parametrize("fields, message", [
    ({"dataset": {"datasetUuid": " "}}, "dataset.datasetUuid is required"),
    ({"dataset": None}, "dataset.datasetUuid is required for a dataset output"),
    ({"dataset": {"datasetUuid": DATASET, "mode": "video"}}, "video mode is not supported yet"),
    ({"dataset": {"datasetUuid": DATASET, "mode": "clip"}}, "mode"),
    ({"dataset": {"datasetUuid": DATASET, "maxAssetsPerMinute": 7}}, "less than or equal to 6"),
    ({"dataset": {"datasetUuid": DATASET, "maxAssetsPerMinute": 0}}, "greater than or equal to 1"),
    ({"dataset": {"datasetUuid": DATASET, "tags": [""]}}, r"dataset.tags\[0\] is empty"),
    ({"dataset": {"datasetUuid": DATASET, "tags": ["x" * 129]}}, "longer than 128 bytes"),
    ({"dataset": {"datasetUuid": DATASET, "tags": [str(i) for i in range(33)]}}, "at most 32 tags"),
    ({"dataset": {"datasetUuid": DATASET, "annotationSource": ""}}, "dataset.annotationSource is empty"),
    ({"dataset": {"datasetUuid": DATASET, "annotationSource": "x" * 129}}, "at most 128 characters"),
    ({"dataset": {"datasetUuid": DATASET, "annotationSource": "people/counter"}}, "takes no '/'"),
    ({"dataset": {"datasetUuid": DATASET, "annotationSource": "people\ncounter"}}, "no control characters"),
    ({"dataset": {"datasetUuid": DATASET, "annotationSource": "people\x7fcounter"}}, "no control characters"),
    ({"events": ["prediction.made"]}, "image mode takes prediction.tracked or prediction.selected"),
    ({"batch": {"maxEvents": 2}}, "batch is not taken by a dataset output"),
])
def test_a_dataset_output_the_server_refuses_is_refused(fields: dict, message: str):
    output = {"name": "ds", "type": "dataset", "events": ["prediction.tracked"],
              "dataset": {"datasetUuid": DATASET}, **fields}
    with pytest.raises(ValidationError, match=message):
        Output.model_validate(output)


def test_an_annotation_source_is_counted_in_characters():
    assert DatasetTarget(dataset_uuid=DATASET, annotation_source="é" * 128).annotation_source == "é" * 128


def test_a_dataset_tag_is_counted_in_bytes():
    DatasetTarget(dataset_uuid=DATASET, tags=["é" * 64])
    with pytest.raises(ValidationError, match="longer than 128 bytes"):
        DatasetTarget(dataset_uuid=DATASET, tags=["é" * 65])


def test_a_go_duration_is_taken_as_go_spells_it():
    for value in ("45m30s", "1.5s", "250ms", "10us", "5µs"):
        assert OutputRetry(giveUpAfter=value).giveUpAfter == value


def test_a_prediction_of_a_backlog_says_so():
    prediction = Prediction.model_validate({"backlog": True, "source_width": 640, "source_height": 480})
    assert prediction.backlog is True
    assert Prediction(source_width=1, source_height=1).backlog is None


# Pipeline mode: setSource carries them, with the cloud's rules


def test_set_source_carries_outputs_and_events():
    command = _set_source_command("s", WorkerSource(
        urls=["rtsp://camera/stream"], outputs=[webhook()], events=["prediction.tracked"]))
    assert command["outputs"] == [{"name": "crm", "type": "webhook", "webhook": {"url": HOOK}}]
    assert command["events"] == ["prediction.tracked"]
    bare = _set_source_command("s", WorkerSource(urls=["rtsp://camera/stream"]))
    assert "outputs" not in bare and "events" not in bare


@pytest.fixture
async def pipeline() -> AsyncIterator[FakePipelineAPI]:
    async with FakePipelineAPI() as fake:
        yield fake


@pytest.fixture
async def compute(pipeline: FakePipelineAPI) -> AsyncIterator[FakeComputeAPI]:
    async with FakeComputeAPI(pipeline.url) as fake:
        yield fake


@pytest.fixture(autouse=True)
def no_environment(monkeypatch: pytest.MonkeyPatch):
    for name in ("EYEPOP_URL", "EYEPOP_API_KEY", "EYEPOP_SECRET_KEY", "EYEPOP_ACCESS_TOKEN", "EYEPOP_POP_ID",
                 "EYEPOP_SESSION_UUID", "EYEPOP_PIPELINE_MODE", "EYEPOP_LOCAL_MODE", "EYEPOP_ENV"):
        monkeypatch.delenv(name, raising=False)


def pipeline_worker(compute: FakeComputeAPI):
    return EyePopSdk.async_worker(eyepop_url=compute.url, is_pipeline_mode=True, api_key="the api key",
                                  pop=Pop(components=[InferenceComponent(ability="eyepop.person:latest")]))


async def test_an_upload_and_a_url_carry_outputs_in_pipeline_mode(compute: FakeComputeAPI,
                                                                   pipeline: FakePipelineAPI):
    async with pipeline_worker(compute) as endpoint:
        upload = await endpoint.upload_stream(io.BytesIO(b"jpeg"), "image/jpeg", outputs=[webhook()],
                                              events=[OutputEvent.PREDICTION_MADE])
        while await upload.predict() is not None:
            pass
        url = await endpoint.load_from("https://videos.example/a.mp4",
                                       outputs=[{"name": "crm", "type": "webhook", "webhook": {"url": HOOK}}])
        while await url.predict() is not None:
            pass
    first, second = pipeline.sockets[0].sources
    assert first["outputs"] == second["outputs"] == [{"name": "crm", "type": "webhook", "webhook": {"url": HOOK}}]
    assert first["events"] == ["prediction.made"]
    assert "events" not in second


@pytest.mark.parametrize("source, message", [
    (WorkerSource(urls=["rtsp://c/s"], outputs=[Output(name="m", type="mqtt",
                                                       mqtt=MqttTarget(brokerUrl="tcp://b:1883"))]),
     "webhooks and datasets only"),
    (WorkerSource(urls=["rtsp://c/s"], outputs=[Output(name="s", type="stdout")]), "webhooks and datasets only"),
    (WorkerSource(urls=["rtsp://c/s"], outputs=[webhook(events=["track.started"])]), "is not delivered here"),
    (WorkerSource(urls=["rtsp://c/s"], outputs=[webhook(), webhook()]), "is also the name of outputs[0]"),
    (WorkerSource(urls=["rtsp://c/s"], events=["stream.status_changed"]), "is not a prediction event"),
    (WorkerSource(urls=["rtsp://c/s"], events=["prediction.made", "prediction.tracked"]),
     "prediction.made already holds"),
    (WorkerSource(urls=["https://i/a.jpg", "https://i/b.jpg"], group=True, events=["prediction.tracked"]),
     "must take prediction.made"),
    (WorkerSource(uploads=[_UploadSource(lambda: io.BytesIO(b"x"), "image/png")], events=["prediction.selected"]),
     "must take prediction.made"),
])
async def test_pipeline_mode_refuses_what_the_pipeline_api_refuses(compute: FakeComputeAPI, source: WorkerSource,
                                                                   message: str):
    endpoint = pipeline_worker(compute)
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        endpoint.backend.accept(source)


def video_upload(**options) -> WorkerSource:
    return WorkerSource(uploads=[_UploadSource(lambda: io.BytesIO(b"x"), "video/mp4")], **options)


def image_upload(**options) -> WorkerSource:
    return WorkerSource(uploads=[_UploadSource(lambda: io.BytesIO(b"x"), "image/jpeg")], **options)


@pytest.mark.parametrize("source, message", [
    (WorkerSource(urls=["rtsp://c/s"], outputs=[dataset(events=[])]), "must name its events"),
    (WorkerSource(urls=["https://v/a.mp4"], is_live=True, outputs=[dataset(events=[])]), "must name its events"),
    (video_upload(outputs=[dataset(events=[])]), "must name its events"),
    (WorkerSource(urls=["rtsp://c/s"], outputs=[dataset(events=["stream.status_changed"])]),
     "must name its events"),
    (WorkerSource(urls=["https://i/a.jpg", "https://i/b.jpg"], group=True, outputs=[dataset()]),
     "not supported on a group yet"),
    (WorkerSource(urls=["rtsp://c/s"], outputs=[dataset(), dataset()]), "is also the name of outputs[0]"),
])
async def test_pipeline_mode_refuses_a_dataset_output_the_source_cannot_take(compute: FakeComputeAPI,
                                                                             source: WorkerSource, message: str):
    endpoint = pipeline_worker(compute)
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        endpoint.backend.accept(source)


async def test_pipeline_mode_takes_a_dataset_output(compute: FakeComputeAPI, pipeline: FakePipelineAPI):
    endpoint = pipeline_worker(compute)
    for source in (
            WorkerSource(urls=["rtsp://c/s"], outputs=[dataset(events=["prediction.selected"])]),
            video_upload(outputs=[dataset(), webhook()]),
            # A still image needs no events, and a url whose kind only the server finds out is left to it.
            image_upload(outputs=[dataset(events=[])]),
            WorkerSource(urls=["https://i/a.jpg"], outputs=[dataset(events=[])]),
            WorkerSource(asset_uuid="a", outputs=[dataset(events=[])]),
    ):
        endpoint.backend.accept(source)
    async with endpoint:
        job = await endpoint.load_from("https://videos.example/a.mp4", outputs=[dataset(tags=["site:berlin"])])
        while await job.predict() is not None:
            pass
    assert pipeline.sockets[0].sources[0]["outputs"] == [{
        "name": "ds", "type": "dataset", "events": ["prediction.tracked"],
        "dataset": {"datasetUuid": DATASET, "mode": "image", "tags": ["site:berlin"]},
    }]


async def test_a_video_upload_may_ask_for_tracked_predictions_only(compute: FakeComputeAPI):
    endpoint = pipeline_worker(compute)
    endpoint.backend.accept(WorkerSource(uploads=[_UploadSource(lambda: io.BytesIO(b"x"), "video/mp4")],
                                         events=["prediction.tracked"]))


# A session: url and asset sources carry them top-level; an upload takes neither


def test_session_url_and_asset_bodies_carry_outputs_and_events_top_level():
    single = _url_body(WorkerSource(urls=["rtsp://camera/stream"], outputs=[webhook()],
                                    events=["prediction.selected"]))
    assert single["outputs"] == [{"name": "crm", "type": "webhook", "webhook": {"url": HOOK}}]
    assert single["events"] == ["prediction.selected"]
    group = _url_body(WorkerSource(urls=["https://i/a.jpg", "https://i/b.jpg"], group=True, outputs=[webhook()]))
    assert group["sourceType"] == "GROUP"
    assert group["outputs"] == single["outputs"]
    assert all("outputs" not in member for member in group["sources"])
    asset = _asset_body(WorkerSource(asset_uuid="a", outputs=[webhook()], events=["prediction.made"]))
    assert asset["outputs"] == single["outputs"] and asset["events"] == ["prediction.made"]
    bare = _url_body(WorkerSource(urls=["rtsp://camera/stream"]))
    assert "outputs" not in bare and "events" not in bare


class TestSessionOutputs(BaseEndpointTest):
    test_url = "rtsp://camera.example/stream"

    def _setup_worker(self, mock: aioresponses):
        self.setup_base_mock(mock)
        mock.post(f'{self.test_eyepop_url}/authentication/token', status=200, body=json.dumps(
            {'expires_in': 1000 * 1000, 'token_type': 'Bearer', 'access_token': self.test_access_token}))
        mock.get(f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}',
                 body=json.dumps({'pop': Pop(components=[]).model_dump()}))

    @aioresponses()
    def test_load_from_sends_outputs_and_events(self, mock: aioresponses):
        self._setup_worker(mock)
        sent: list[dict] = []

        def load_from(url, **kwargs) -> CallbackResult:
            sent.append(json.loads(kwargs['data']))
            return CallbackResult(status=200, body=json.dumps(
                {'source_id': 's', 'seconds': 0, 'system_timestamp': time.time_ns()}))

        with EyePopSdk.sync_worker(eyepop_url=self.test_eyepop_url, secret_key=self.test_eyepop_secret_key,
                                   pop_id=self.test_eyepop_pop_id, is_pipeline_mode=False) as endpoint:
            mock.patch(f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}/source?mode=queue&processing=sync',
                       callback=load_from)
            endpoint.load_from(self.test_url, outputs=[webhook()],
                               events=[OutputEvent.PREDICTION_TRACKED, OutputEvent.PREDICTION_SELECTED]).predict()

        self.assertEqual(sent[-1]['outputs'], [{"name": "crm", "type": "webhook", "webhook": {"url": HOOK}}])
        self.assertEqual(sent[-1]['events'], ["prediction.tracked", "prediction.selected"])

    def test_an_upload_takes_no_outputs_or_events_on_a_session(self):
        endpoint = EyePopSdk.async_worker(eyepop_url=self.test_eyepop_url, secret_key=self.test_eyepop_secret_key,
                                          pop_id=self.test_eyepop_pop_id, is_pipeline_mode=False)
        for source in (
                WorkerSource(uploads=[_UploadSource(lambda: io.BytesIO(b"x"), "video/mp4")], outputs=[webhook()]),
                WorkerSource(uploads=[_UploadSource(lambda: io.BytesIO(b"x"), "video/mp4")],
                             events=["prediction.made"]),
        ):
            with self.assertRaisesRegex(ValueError, "not taken for an upload on an instance session"):
                endpoint.backend.accept(source)

    def test_an_instance_session_takes_a_dataset_output_on_a_url_but_not_a_group(self):
        endpoint = EyePopSdk.async_worker(eyepop_url=self.test_eyepop_url, secret_key=self.test_eyepop_secret_key,
                                          pop_id=self.test_eyepop_pop_id, is_pipeline_mode=False)
        endpoint.backend.accept(WorkerSource(urls=[self.test_url], outputs=[dataset()]))
        with self.assertRaisesRegex(ValueError, "must name its events"):
            endpoint.backend.accept(WorkerSource(urls=[self.test_url], outputs=[dataset(events=[])]))
        with self.assertRaisesRegex(ValueError, "must name its events"):
            endpoint.backend.accept(WorkerSource(urls=[self.test_url],
                                                 outputs=[dataset(events=["stream.status_changed"])]))
        endpoint.backend.accept(WorkerSource(urls=[self.test_url], outputs=[
            dataset(events=["stream.status_changed", "prediction.selected"])]))
        with self.assertRaisesRegex(ValueError, "not supported on a group yet"):
            endpoint.backend.accept(WorkerSource(urls=["https://i/a.jpg", "https://i/b.jpg"], group=True,
                                                 outputs=[dataset()]))

    def test_an_instance_session_takes_mqtt_and_nats_outputs(self):
        endpoint = EyePopSdk.async_worker(eyepop_url=self.test_eyepop_url, secret_key=self.test_eyepop_secret_key,
                                          pop_id=self.test_eyepop_pop_id, is_pipeline_mode=False)
        endpoint.backend.accept(WorkerSource(urls=[self.test_url], outputs=[
            Output(name="m", type="mqtt", mqtt=MqttTarget(brokerUrl="tcp://broker:1883")),
            Output.model_validate({"name": "n", "type": "nats", "nats": {"url": "nats://nats:4222"}}),
        ]))
