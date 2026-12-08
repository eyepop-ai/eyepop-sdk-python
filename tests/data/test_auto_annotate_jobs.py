"""Auto-annotate jobs on the data endpoint, against a mocked Dataset API."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, cast
from urllib.parse import quote_plus, unquote

import pytest
import websockets
from aioresponses import CallbackResult, aioresponses
from yarl import URL

from eyepop import EyePopSdk
from eyepop.data.data_endpoint import DataEndpoint
from eyepop.data.data_errors import TOKEN_VALIDITY_TOO_SHORT, DataApiError
from eyepop.data.data_types import (
    AutoAnnotateJobCreate,
    AutoAnnotateJobFilter,
    AutoAnnotateJobItemStatus,
    AutoAnnotateJobStatus,
    AutoAnnotateJobStopReason,
    AutoAnnotateParams,
    ChangeEvent,
    ChangeType,
)

EYEPOP_URL = "http://example.test"
DATA_URL = "http://example-data.test"
ACCOUNT = "test_account_uuid"
SECRET_KEY = "test secret key"
DATASET = "dataset_uuid"
JOB = "job_uuid"
SOURCE = '{"auto_annotate": "eyepop/person:latest", "auto_annotate_params": null}'


def _job(status: AutoAnnotateJobStatus = AutoAnnotateJobStatus.queued, **changes: Any) -> dict[str, Any]:
    return {
        "uuid": JOB,
        "dataset_uuid": DATASET,
        "dataset_version": 1,
        "initial_dataset_version": 1,
        "auto_annotate": "eyepop/person:latest",
        "auto_annotate_params": None,
        "source_model_uuid": None,
        "annotation_source": SOURCE,
        "filter": {"skip_annotated": True, "exclude_ground_truth": False, "exclude_user_reviewed": False},
        "sort": {"field": "review_priority", "order": "desc"},
        "max_assets": 10,
        "max_milli_compute_units": None,
        "status": status,
        "stop_reason": None,
        "last_error": None,
        "total_assets": 10,
        "succeeded_assets": 0,
        "failed_assets": 0,
        "skipped_assets": 0,
        "pending_assets": 10,
        "consumed_milli_compute_units": 0,
        "created_at": "2026-12-07T00:00:00Z",
        "updated_at": "2026-12-07T00:00:00Z",
        "started_at": None,
        "finished_at": None,
        "heartbeat_at": None,
        **changes,
    }


def _issue_tokens(mock: aioresponses, *tokens: str) -> None:
    for token in tokens:
        mock.post(
            f"{EYEPOP_URL}/authentication/token",
            payload={"expires_in": 3600, "token_type": "Bearer", "access_token": token},
        )


def _requests(mock: aioresponses, method: str, url: str) -> list[Any]:
    return mock.requests.get((method, URL(url)), [])


@pytest.fixture
def mock() -> aioresponses:
    with aioresponses() as mocked:
        mocked.get(
            f"{EYEPOP_URL}/configs?account_uuid={ACCOUNT}",
            payload={"dataset_api_url": DATA_URL},
            repeat=True,
        )
        yield mocked


@pytest.fixture
async def endpoint(mock: aioresponses) -> AsyncIterator[DataEndpoint]:
    _issue_tokens(mock, "token")
    async with EyePopSdk.async_data(eyepop_url=EYEPOP_URL, secret_key=SECRET_KEY, account_id=ACCOUNT) as data:
        yield data


async def test_create_sends_the_job_and_returns_it(mock: aioresponses, endpoint: DataEndpoint):
    url = f"{DATA_URL}/datasets/{DATASET}/auto-annotate-jobs?dataset_version=2"
    mock.post(url, status=201, payload=_job())
    create = AutoAnnotateJobCreate(
        auto_annotate="eyepop/person:latest",
        auto_annotate_params=AutoAnnotateParams(confidence_threshold=0.5),
        filter=AutoAnnotateJobFilter(partitions=["train"]),
        max_assets=10,
    )

    job = await endpoint.create_auto_annotate_job(DATASET, create, dataset_version=2)

    assert (job.uuid, job.status, job.annotation_source) == (JOB, AutoAnnotateJobStatus.queued, SOURCE)
    [request] = _requests(mock, "POST", url)
    assert json.loads(request.kwargs["data"]) == {
        "auto_annotate": "eyepop/person:latest",
        "auto_annotate_params": {"confidence_threshold": 0.5, "task": "object_detection"},
        "filter": {
            "partitions": ["train"],
            "skip_annotated": True,
            "exclude_ground_truth": False,
            "exclude_user_reviewed": False,
        },
        "max_assets": 10,
    }
    assert request.kwargs["headers"]["Content-Type"] == "application/json"


async def test_list_jobs_sends_the_page_and_status(mock: aioresponses, endpoint: DataEndpoint):
    url = (
        f"{DATA_URL}/datasets/{DATASET}/auto-annotate-jobs"
        "?limit=5&offset=10&sort=updated_at&order=asc&status=running"
    )
    mock.get(url, payload={"items": [_job(AutoAnnotateJobStatus.running)], "total": 11, "limit": 5, "offset": 10})

    page = await endpoint.list_auto_annotate_jobs(
        DATASET, status=AutoAnnotateJobStatus.running, limit=5, offset=10, sort="updated_at", order="asc"
    )

    assert (page.total, page.limit, page.offset) == (11, 5, 10)
    assert [job.status for job in page.items] == [AutoAnnotateJobStatus.running]


async def test_get_stop_resume_and_delete_address_the_job(mock: aioresponses, endpoint: DataEndpoint):
    job_url = f"{DATA_URL}/auto-annotate-jobs/{JOB}"
    mock.get(job_url, payload=_job(AutoAnnotateJobStatus.running))
    mock.post(
        f"{job_url}/stop",
        status=202,
        payload=_job(AutoAnnotateJobStatus.stopping, stop_reason="user_requested"),
    )
    mock.post(f"{job_url}/resume", status=202, payload=_job(AutoAnnotateJobStatus.queued))
    mock.delete(job_url, status=204)

    assert (await endpoint.get_auto_annotate_job(JOB)).status == AutoAnnotateJobStatus.running
    stopping = await endpoint.stop_auto_annotate_job(JOB)
    assert (stopping.status, stopping.stop_reason) == (
        AutoAnnotateJobStatus.stopping,
        AutoAnnotateJobStopReason.user_requested,
    )
    assert (await endpoint.resume_auto_annotate_job(JOB)).status == AutoAnnotateJobStatus.queued
    await endpoint.delete_auto_annotate_job(JOB)

    assert len(_requests(mock, "DELETE", job_url)) == 1


async def test_list_items_sends_the_page_and_status(mock: aioresponses, endpoint: DataEndpoint):
    url = f"{DATA_URL}/auto-annotate-jobs/{JOB}/items?limit=100&offset=0&status=failed"
    item = {
        "ordinal": 3,
        "asset_uuid": "asset",
        "status": "failed",
        "attempts": 2,
        "milli_compute_units": 1,
        "error": "boom",
        "updated_at": None,
    }
    mock.get(url, payload={"items": [item], "total": 1, "limit": 100, "offset": 0})

    page = await endpoint.list_auto_annotate_job_items(JOB, status=AutoAnnotateJobItemStatus.failed)

    assert [(i.ordinal, i.status, i.error) for i in page.items] == [(3, AutoAnnotateJobItemStatus.failed, "boom")]


async def test_an_error_answer_raises_a_data_api_error_with_its_code(mock: aioresponses, endpoint: DataEndpoint):
    mock.post(
        f"{DATA_URL}/auto-annotate-jobs/{JOB}/resume",
        status=403,
        payload={"detail": {"code": "job_token_refused"}},
    )
    mock.get(f"{DATA_URL}/auto-annotate-jobs/{JOB}", status=404, payload={"detail": "not found"}, repeat=True)

    with pytest.raises(DataApiError) as refused:
        await endpoint.resume_auto_annotate_job(JOB)
    with pytest.raises(DataApiError) as missing:
        await endpoint.get_auto_annotate_job(JOB)

    assert (refused.value.status, refused.value.code) == (403, "job_token_refused")
    assert (missing.value.status, missing.value.code, missing.value.detail) == (404, None, "not found")


async def test_a_token_too_short_for_the_job_is_refreshed_once_and_retried(mock: aioresponses):
    url = f"{DATA_URL}/datasets/{DATASET}/auto-annotate-jobs"
    _issue_tokens(mock, "short", "fresh")

    def create(_url: URL, **kwargs: Any) -> CallbackResult:
        if kwargs["headers"]["Authorization"] == "Bearer fresh":
            return CallbackResult(status=201, payload=_job())
        return CallbackResult(status=401, payload={"detail": {"code": TOKEN_VALIDITY_TOO_SHORT}})

    mock.post(url, callback=create, repeat=True)

    async with EyePopSdk.async_data(eyepop_url=EYEPOP_URL, secret_key=SECRET_KEY, account_id=ACCOUNT) as data:
        job = await data.create_auto_annotate_job(DATASET, AutoAnnotateJobCreate(auto_annotate="eyepop/person:latest"))

    assert job.uuid == JOB
    assert len(_requests(mock, "POST", url)) == 2


async def test_a_token_still_too_short_after_the_refresh_raises_with_the_validity(mock: aioresponses):
    url = f"{DATA_URL}/auto-annotate-jobs/{JOB}/resume"
    _issue_tokens(mock, "short", "still short")
    detail = {"code": TOKEN_VALIDITY_TOO_SHORT, "expires_in_s": 60, "required_s": 900}
    mock.post(url, status=401, payload={"detail": detail}, repeat=True)

    async with EyePopSdk.async_data(eyepop_url=EYEPOP_URL, secret_key=SECRET_KEY, account_id=ACCOUNT) as data:
        with pytest.raises(DataApiError) as refused:
            await data.resume_auto_annotate_job(JOB)

    assert (refused.value.status, refused.value.code, refused.value.detail) == (401, TOKEN_VALIDITY_TOO_SHORT, detail)
    assert len(_requests(mock, "POST", url)) == 2


async def test_get_asset_sends_one_encoded_include_source_per_source(mock: aioresponses, endpoint: DataEndpoint):
    other = '{"auto_annotate": "ep_model"}'
    url = (
        f"{DATA_URL}/assets/asset?include_annotations=true"
        f"&include_source={quote_plus(SOURCE)}&include_source={quote_plus(other)}"
    )
    mock.get(URL(url, encoded=True), payload={"uuid": "asset", "mime_type": "image/jpeg"})

    asset = await endpoint.get_asset("asset", include_annotations=True, include_sources=[SOURCE, other])

    assert asset.uuid == "asset"
    [requested] = [url for method, url in mock.requests if method == "GET" and url.path == "/assets/asset"]
    # aioresponses records the query sorted, and encoded once more than aiohttp sends it.
    sent = unquote(requested.raw_query_string).split("&")
    assert sorted(sent) == sorted([
        "include_annotations=true",
        f"include_source={quote_plus(SOURCE)}",
        f"include_source={quote_plus(other)}",
    ])


async def test_wait_polls_until_the_job_is_finished(mock: aioresponses, endpoint: DataEndpoint):
    url = f"{DATA_URL}/auto-annotate-jobs/{JOB}"
    mock.get(url, payload=_job(AutoAnnotateJobStatus.running))
    mock.get(url, payload=_job(AutoAnnotateJobStatus.running))
    mock.get(url, payload=_job(AutoAnnotateJobStatus.completed, succeeded_assets=10, pending_assets=0))

    job = await endpoint.wait_for_auto_annotate_job(JOB, timeout=5, poll_interval=0.01)

    assert (job.status, job.succeeded_assets) == (AutoAnnotateJobStatus.completed, 10)
    assert len(_requests(mock, "GET", url)) == 3


async def test_wait_times_out_when_the_job_does_not_finish(mock: aioresponses, endpoint: DataEndpoint):
    mock.get(f"{DATA_URL}/auto-annotate-jobs/{JOB}", payload=_job(AutoAnnotateJobStatus.running), repeat=True)

    with pytest.raises(TimeoutError):
        await endpoint.wait_for_auto_annotate_job(JOB, timeout=0.1, poll_interval=0.01)


async def test_wait_fetches_the_job_again_on_its_change_event(mock: aioresponses, endpoint: DataEndpoint):
    url = f"{DATA_URL}/auto-annotate-jobs/{JOB}"
    mock.get(url, payload=_job(AutoAnnotateJobStatus.running))
    mock.get(url, payload=_job(AutoAnnotateJobStatus.stopped, stop_reason="budget_exhausted"))
    endpoint.disable_ws = False

    waiting = asyncio.create_task(endpoint.wait_for_auto_annotate_job(JOB, timeout=5, poll_interval=60))
    while DATASET not in endpoint.dataset_uuid_to_event_handlers:
        await asyncio.sleep(0.01)
    await endpoint._dispatch_change_event(_event(auto_annotate_job_uuid="another job"))
    await asyncio.sleep(0.01)
    assert not waiting.done()
    await endpoint._dispatch_change_event(_event(auto_annotate_job_uuid=JOB))
    job = await waiting

    assert job.stop_reason == AutoAnnotateJobStopReason.budget_exhausted
    assert DATASET not in endpoint.dataset_uuid_to_event_handlers


class _ClosedSocket:
    """An events socket the server closed: sending raises, reading ends at once."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, message: str) -> None:
        raise websockets.ConnectionClosedOK(None, None)

    async def close(self) -> None:
        pass

    def __aiter__(self) -> "_ClosedSocket":
        return self

    async def __anext__(self) -> str:
        raise StopAsyncIteration


async def test_wait_polls_when_the_events_socket_was_closed(mock: aioresponses, endpoint: DataEndpoint):
    url = f"{DATA_URL}/auto-annotate-jobs/{JOB}"
    mock.get(url, payload=_job(AutoAnnotateJobStatus.running))
    mock.get(url, payload=_job(AutoAnnotateJobStatus.completed))
    endpoint.disable_ws = False
    endpoint.ws = cast(Any, _ClosedSocket())

    job = await endpoint.wait_for_auto_annotate_job(JOB, timeout=5, poll_interval=0.01)

    assert job.status == AutoAnnotateJobStatus.completed
    assert endpoint.dataset_uuid_to_event_handlers == {}
    endpoint.ws = None


async def test_a_server_close_of_the_events_socket_reconnects(endpoint: DataEndpoint, monkeypatch: pytest.MonkeyPatch):
    reconnected = asyncio.Event()

    async def reconnect() -> None:
        reconnected.set()

    monkeypatch.setattr(endpoint, "_reconnect_ws", reconnect)
    monkeypatch.setattr("eyepop.data.data_endpoint.WS_INITIAL_RECONNECT_DELAY", 0.01)
    socket = cast(Any, _ClosedSocket())
    endpoint.ws = socket
    endpoint.ws_current_reconnect_delay = None

    await endpoint._ws_reader(socket)
    await asyncio.wait_for(reconnected.wait(), 5)

    assert endpoint.ws is None


async def test_disconnecting_cancels_a_pending_reconnect(mock: aioresponses, monkeypatch: pytest.MonkeyPatch):
    reconnects: list[None] = []
    _issue_tokens(mock, "token")
    endpoint = EyePopSdk.async_data(eyepop_url=EYEPOP_URL, secret_key=SECRET_KEY, account_id=ACCOUNT)
    await endpoint.connect()

    async def reconnect() -> None:
        reconnects.append(None)

    monkeypatch.setattr(endpoint, "_reconnect_ws", reconnect)
    monkeypatch.setattr("eyepop.data.data_endpoint.WS_INITIAL_RECONNECT_DELAY", 0.2)
    socket = cast(Any, _ClosedSocket())
    endpoint.ws = socket
    endpoint.ws_current_reconnect_delay = None
    reader = asyncio.create_task(endpoint._ws_reader(socket))
    endpoint.ws_tasks.add(reader)  # type: ignore [attr-defined]
    await asyncio.sleep(0.05)

    await endpoint.disconnect()
    await asyncio.sleep(0.3)

    assert reader.cancelled()
    assert reconnects == []


class _StalledSocket:
    """A new events socket whose first send never completes."""

    def __init__(self) -> None:
        self.closed = False
        self.sending = asyncio.Event()

    async def send(self, message: str) -> None:
        self.sending.set()
        await asyncio.Event().wait()

    async def close(self) -> None:
        self.closed = True


async def test_a_reconnect_cancelled_during_setup_closes_its_socket(
    endpoint: DataEndpoint, monkeypatch: pytest.MonkeyPatch
):
    socket = _StalledSocket()

    async def connect(uri: str) -> _StalledSocket:
        return socket

    monkeypatch.setattr("websockets.asyncio.client.connect", connect)
    reconnect = asyncio.create_task(endpoint._reconnect_ws())
    await asyncio.wait_for(socket.sending.wait(), 5)

    reconnect.cancel()
    await asyncio.gather(reconnect, return_exceptions=True)

    assert socket.closed
    assert endpoint.ws is None


async def test_job_events_reach_account_and_dataset_handlers(endpoint: DataEndpoint):
    endpoint.disable_ws = False
    received: list[tuple[str, str | None]] = []

    async def on_account(event: ChangeEvent) -> None:
        received.append(("account", event.auto_annotate_job_uuid))

    async def on_dataset(event: ChangeEvent) -> None:
        received.append(("dataset", event.auto_annotate_job_uuid))

    await endpoint.add_account_event_handler(on_account)
    await endpoint.add_dataset_event_handler(DATASET, on_dataset)
    await endpoint._dispatch_change_event(_event(auto_annotate_job_uuid=JOB))

    assert received == [("account", JOB), ("dataset", JOB)]


async def test_the_legacy_auto_annotate_call_is_deprecated(mock: aioresponses, endpoint: DataEndpoint):
    mock.post(f"{DATA_URL}/datasets/{DATASET}/auto_annotate?", status=204)

    with pytest.deprecated_call():
        await endpoint.auto_annotate_dataset_version(DATASET)


def _event(**fields: Any) -> ChangeEvent:
    return ChangeEvent.model_validate({
        "change_type": ChangeType.auto_annotate_job_modified,
        "account_uuid": ACCOUNT,
        "dataset_uuid": DATASET,
        "dataset_version": 1,
        "asset_uuid": None,
        "mdl_uuid": None,
        "workflow_id": None,
        "message": None,
        "workflow_task_name": None,
        **fields,
    })


async def test_an_api_key_endpoint_runs_jobs_with_a_token_for_its_account(mock: aioresponses):
    """A job runs with a token minted for the dataset's account, so the key's token must name it."""
    mock.post(
        f"{EYEPOP_URL}/v1/auth/authenticate?account_uuid={ACCOUNT}",
        payload={"access_token": "token-for-account", "expires_at": "2099-01-01T00:00:00Z", "expires_in": 86400},
    )
    mock.get(f"{EYEPOP_URL}/v1/configs?account_uuid={ACCOUNT}", payload={"dataset_api_url": DATA_URL}, repeat=True)
    url = f"{DATA_URL}/datasets/{DATASET}/auto-annotate-jobs"
    mock.post(url, status=201, payload=_job())

    async with EyePopSdk.async_data(eyepop_url=EYEPOP_URL, api_key="test-api-key", account_id=ACCOUNT) as data:
        await data.create_auto_annotate_job(DATASET, AutoAnnotateJobCreate(auto_annotate="eyepop/person:latest"))

    [request] = _requests(mock, "POST", url)
    assert request.kwargs["headers"]["Authorization"] == "Bearer token-for-account"
