import asyncio
import json
import warnings
from asyncio import StreamReader
from typing import Any, AsyncIterable, BinaryIO, Callable, Mapping, Sequence
from urllib.parse import quote_plus, urlencode, urljoin

import aiohttp
import websockets
from pydantic import TypeAdapter
from pydantic.tools import parse_obj_as
from websockets.asyncio.client import ClientConnection

from eyepop.client_session import ClientSession
from eyepop.data.arrow.schema import MIME_TYPE_APACHE_ARROW_FILE_VERSIONED
from eyepop.data.data_errors import data_api_errors
from eyepop.data.data_jobs import DataJob, EvaluateJob, InferJob, _ImportFromJob, _UploadStreamJob
from eyepop.data.data_types import (
    APPLICATION_JSON,
    AliasResolution,
    AnnotationInclusionMode,
    ArgoWorkflowPhase,
    ArtifactType,
    Asset,
    AssetImport,
    AssetInclusionMode,
    AssetUrlType,
    AutoAnnotate,
    AutoAnnotateJob,
    AutoAnnotateJobCreate,
    AutoAnnotateJobItem,
    AutoAnnotateJobItemStatus,
    AutoAnnotateJobStatus,
    ChangeEvent,
    ChangeType,
    CreateWorkflowBody,
    CreateWorkflowResponse,
    Dataset,
    DatasetAutoAnnotate,
    DatasetAutoAnnotateCreate,
    DatasetAutoAnnotateUpdate,
    DatasetCreate,
    DatasetSourceGroup,
    DatasetTimeline,
    DatasetUpdate,
    DownloadResponse,
    EvaluateRequest,
    EventHandler,
    ExportedBy,
    ExportedUrlResponse,
    InferRequest,
    ListWorkflowItem,
    Model,
    ModelAlias,
    ModelAliasCreate,
    ModelAliasUpdate,
    ModelCreate,
    ModelExportFormat,
    ModelTrainingAuditRecord,
    ModelTrainingEvent,
    ModelTrainingProgress,
    ModelUpdate,
    Page,
    Prediction,
    QcAiHubExportParams,
    Roi,
    SourceGrouping,
    TimelineClock,
    TimelineSegmentUrls,
    TranscodeMode,
    UserReview,
    VlmAbilityCreate,
    VlmAbilityGroupCreate,
    VlmAbilityGroupResponse,
    VlmAbilityGroupUpdate,
    VlmAbilityResponse,
    VlmAbilityUpdate,
)
from eyepop.data.types.vlm import VLM_MODEL_WORKER_RELEASES, AutoPromptConfig, AutoTask
from eyepop.endpoint import Endpoint, log_requests
from eyepop.settings import settings

WS_INITIAL_RECONNECT_DELAY = 1.0
WS_MAX_RECONNECT_DELAY = 60.0


def _warn_if_worker_release(fields: VlmAbilityCreate | VlmAbilityUpdate, stacklevel: int) -> None:
    """Warns the caller who set the deprecated `worker_release` of a VLM ability.

    The warning is the client's, not the model's: the Dataset API validates the same models.
    """
    if fields.__dict__.get("worker_release") is not None:
        warnings.warn("worker_release is deprecated, set model to a VlmModel instead",
                      DeprecationWarning, stacklevel=stacklevel + 1)


def _vlm_ability_body(fields: VlmAbilityCreate | VlmAbilityUpdate, exclude_none: bool) -> str:
    """The JSON a VLM ability create or update sends.

    Transition shim, removed in the next major version: with `model` set, the body also names the
    model's worker release, so a Dataset API that still requires `worker_release` accepts it.
    """
    body = fields.model_dump(mode="json", exclude_unset=True, exclude_none=exclude_none)
    if fields.model is not None and body.get("worker_release") is None:
        body["worker_release"] = VLM_MODEL_WORKER_RELEASES[fields.model]
    return json.dumps(body)


def _variant_query(variant: Mapping[str, str | list[str]] | None) -> str:
    if not variant:
        return ""
    return "&".join(
        f"variant={quote_plus(f'{key}={value}')}"
        for key, values in variant.items()
        for value in (values if isinstance(values, list) else [values])
    )


class DataClientSession(ClientSession):
    def __init__(self, delegee: ClientSession, base_url: str):
        self.delegee = delegee
        self.base_url = base_url

    async def request_with_retry(self, method: str, url: str, accept: str | None = None, data: Any = None,
                                 content_type: str | None = None,
                                 timeout: aiohttp.ClientTimeout | None = None,
                                 extra_headers: dict[str, str] | None = None) -> aiohttp.ClientResponse:
        url = urljoin(self.base_url, url)
        return await self.delegee.request_with_retry(method, url, accept, data, content_type, timeout, extra_headers)


class DataEndpoint(Endpoint):
    """Endpoint to the EyePop.ai Data API."""
    account_uuid: str | None
    dataset_api_url: str | None
    vlm_api_url: str | None

    disable_ws: bool
    ws: ClientConnection | None
    ws_tasks = set[asyncio.Task]
    ws_current_reconnect_delay: float | None
    account_event_handlers: set[EventHandler]
    dataset_uuid_to_event_handlers: dict[str, set[EventHandler]]

    def __init__(
            self,
            secret_key: str | None,
            access_token: str | None,
            eyepop_url: str,
            account_id: str | None,
            job_queue_length: int,
            request_tracer_max_buffer: int,
            disable_ws: bool = True,
            api_key: str | None = None
    ):
        super().__init__(
            secret_key=secret_key,
            access_token=access_token,
            eyepop_url=eyepop_url,
            api_key=api_key,
            job_queue_length=job_queue_length,
            request_tracer_max_buffer=request_tracer_max_buffer
        )
        self.account_uuid = account_id
        if self.compute_ctx is not None:
            self.compute_ctx.account_uuid = account_id
        self.dataset_api_url = None

        self.disable_ws = disable_ws
        self.ws = None
        self.ws_tasks = set() # type: ignore
        self.ws_current_reconnect_delay = None
        self.account_event_handlers = set()
        self.dataset_uuid_to_event_handlers = dict()

        self.add_retry_handler(404, self._retry_404)

    async def _retry_404(self, status_code: int, failed_attempts: int) -> bool:
        if failed_attempts > 1:
            return False
        else:
            log_requests.debug('after 404, about to retry with fresh config')
            self.dataset_api_url = None
            return True

    async def _disconnect(self, timeout: float | None = None):
        pending = [task for task in self.ws_tasks if task is not asyncio.current_task()]  # type: ignore [attr-defined]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await self._ws_disconnect()

    async def _reconnect(self):
        if self.dataset_api_url is not None:
            return
        self.dataset_api_url = settings.default_data_url
        if self.compute_ctx is not None:
            if self.account_uuid:
                config_url = f'{self.eyepop_url}/v1/configs?account_uuid={self.account_uuid}'
            else:
                config_url = f'{self.eyepop_url}/v1/configs'
        else:
            if self.account_uuid:
                config_url = f'{self.eyepop_url}/configs?account_uuid={self.account_uuid}'
            else:
                config_url = f'{self.eyepop_url}/configs'
        async with await self.request_with_retry("GET", config_url) as resp:
            public_config = await resp.json()
        data_url = public_config.get('dataset_api_url', None)
        if data_url is not None:
            self.dataset_api_url = data_url
        vlm_url = public_config.get('vlm_api_url', None)
        if vlm_url is not None:
            self.vlm_api_url = vlm_url
        if not self.disable_ws:
            await self._reconnect_ws()

    async def _reconnect_ws(self):
        await self._ws_disconnect()
        ws_url = urljoin(urljoin(
            self.eyepop_url, self.dataset_api_url
        ).rstrip('/'),'events').replace(
            "https://", "wss://"
        ).replace(
            "http://", "ws://"
        )

        log_requests.debug("before ws connect: %s", ws_url)
        ws = await websockets.asyncio.client.connect(uri=ws_url)  # type: ignore[attr-defined]
        log_requests.debug("after ws connect: %s", ws_url)
        try:
            await self._ws_authorize_and_subscribe(ws)
        except BaseException:
            # until self.ws owns it, a failed or cancelled setup must not leak the connection
            await ws.close()
            raise

        self.ws_current_reconnect_delay = WS_INITIAL_RECONNECT_DELAY
        ws_reader_task = asyncio.create_task(self._ws_reader(ws))

        self.ws = ws
        self.ws_tasks.add(ws_reader_task) # type: ignore
        ws_reader_task.add_done_callback(self.ws_tasks.discard) # type: ignore [arg-type]

    async def _ws_authorize_and_subscribe(self, ws: ClientConnection) -> None:
        authorization_header = await self._authorization_header()
        if authorization_header is not None:
            auth_headers = {'authorization': authorization_header}
            message = json.dumps(auth_headers)
            await ws.send(message)
            log_requests.debug("ws send: %s", message)
        if self.account_uuid is not None:
            message = json.dumps({
                "subscribe" : {
                    "account_uuid": self.account_uuid
                }
            })
            await ws.send(message)
            log_requests.debug("ws send: %s", message)
        for dataset_uuid in self.dataset_uuid_to_event_handlers:
            message = json.dumps({
                "subscribe" : {
                    "dataset_uuid": dataset_uuid
                }
            })
            await ws.send(message)
            log_requests.debug("ws send: %s", message)

    async def _ws_disconnect(self):
        ws = self.ws
        self.ws = None
        self.ws_reader_task = None
        if ws is not None:
            await ws.close()

    async def _ws_reader(self, ws: ClientConnection):
        try:
            async for message in ws:
                log_requests.debug("ws received %s", message)
                try:
                    data = json.loads(message)
                    if "change_type" in data:
                        change_event = ChangeEvent(**data)
                        await self._dispatch_change_event(change_event)
                except Exception as e:
                    log_requests.exception(e)
        except websockets.ConnectionClosed:
            pass
        else:
            if self.ws is not ws:
                # closed by _ws_disconnect, not by the server
                return
        log_requests.debug("ws disconnected")
        await self._ws_disconnect()
        if self.ws_current_reconnect_delay is None:
            self.ws_current_reconnect_delay = WS_INITIAL_RECONNECT_DELAY
        elif self.ws_current_reconnect_delay < WS_MAX_RECONNECT_DELAY:
            self.ws_current_reconnect_delay *= 1.5
        await asyncio.sleep(self.ws_current_reconnect_delay)
        ws_reconnect_task = asyncio.create_task(self._reconnect_ws())
        self.ws_tasks.add(ws_reconnect_task) # type: ignore
        ws_reconnect_task.add_done_callback(self.ws_tasks.discard) # type: ignore [arg-type]

    async def _ws_send_subscription(self, message: dict[str, Any]) -> None:
        """Send a (un)subscribe message if the events socket is up.

        A socket the server closed is skipped: the reconnect subscribes every registered dataset again.
        """
        ws = self.ws
        if ws is None:
            return
        text = json.dumps(message)
        try:
            await ws.send(text)
        except websockets.ConnectionClosed:
            log_requests.debug("ws closed, not sent: %s", text)
            return
        log_requests.debug("ws send: %s", text)

    account_event_types = {
        ChangeType.dataset_added,
        ChangeType.dataset_modified,
        ChangeType.dataset_removed,
        ChangeType.dataset_version_modified,
        ChangeType.workflow_started,
        ChangeType.workflow_succeeded,
        ChangeType.workflow_failed,
        ChangeType.workflow_task_started,
        ChangeType.workflow_task_succeeded,
        ChangeType.workflow_task_failed,
        ChangeType.auto_annotate_job_modified,
    }
    dataset_event_handlers = {
        ChangeType.dataset_added,
        ChangeType.dataset_modified,
        ChangeType.dataset_removed,
        ChangeType.dataset_version_modified,
        ChangeType.asset_added,
        ChangeType.asset_removed,
        ChangeType.asset_status_modified,
        ChangeType.asset_annotation_modified,
        ChangeType.model_added,
        ChangeType.model_modified,
        ChangeType.model_removed,
        ChangeType.model_status_modified,
        ChangeType.model_progress,
        ChangeType.auto_annotate_job_modified,
    }

    async def _dispatch_change_event(self, change_event: ChangeEvent) -> None:
        if change_event.change_type in self.account_event_types:
            account_event_handlers = self.account_event_handlers.copy()
            for handler in account_event_handlers:
                await handler(change_event)
        if change_event.change_type in self.dataset_event_handlers:
            dataset_uuid = change_event.dataset_uuid
            if dataset_uuid is not None:
                event_handlers = self.dataset_uuid_to_event_handlers.get(dataset_uuid, None)
                if event_handlers is not None:
                    event_handlers = event_handlers.copy()
                    for handler in event_handlers:
                        await handler(change_event)

    async def data_base_url(self) -> str:
        if self.dataset_api_url is None:
            await self._reconnect()
        if self.dataset_api_url is None:
            raise ValueError("dataset api url not set")
        return urljoin(self.eyepop_url, self.dataset_api_url).rstrip("/")

    async def vlm_base_url(self) -> str:
        if self.vlm_api_url is None:
            await self._reconnect()
        if self.vlm_api_url is None:
            raise ValueError("vlm_api_url not set")
        return urljoin(self.eyepop_url, self.vlm_api_url).rstrip("/")

    """ Event handlers """
    async def add_account_event_handler(self, event_handler: EventHandler):
        if self.disable_ws:
            raise ValueError("event handlers disabled, create endpoint with disable_ws=False "
                             "to register event handlers")
        self.account_event_handlers.add(event_handler)

    async def remove_account_event_handler(self, event_handler: EventHandler):
        self.account_event_handlers.discard(event_handler)

    async def add_dataset_event_handler(self, dataset_uuid: str, event_handler: EventHandler):
        if self.disable_ws:
            raise ValueError("event handlers disabled, create endpoint with disable_ws=False "
                             "to register event handlers")
        event_handlers = self.dataset_uuid_to_event_handlers.get(dataset_uuid, None)
        if event_handlers is None:
            event_handlers = set()
            self.dataset_uuid_to_event_handlers[dataset_uuid] = event_handlers
            await self._ws_send_subscription({"subscribe": {"dataset_uuid": dataset_uuid}})

        event_handlers.add(event_handler)

    async def remove_dataset_event_handler(self, dataset_uuid: str, event_handler: EventHandler):
        event_handlers = self.dataset_uuid_to_event_handlers.get(dataset_uuid, None)
        if event_handlers is not None:
            event_handlers.discard(event_handler)
            if len(event_handlers) == 0:
                del self.dataset_uuid_to_event_handlers[dataset_uuid]
                await self._ws_send_subscription({"unsubscribe": {"dataset_uuid": dataset_uuid}})

    async def remove_all_dataset_event_handlers(self, dataset_uuid: str):
        event_handlers = self.dataset_uuid_to_event_handlers.get(dataset_uuid, None)
        if event_handlers is not None:
            del self.dataset_uuid_to_event_handlers[dataset_uuid]
            await self._ws_send_subscription({"unsubscribe": {"dataset_uuid": dataset_uuid}})

    """ Model methods """

    async def list_datasets(
            self,
            include_hero_asset: bool = False,
            modifiable_version_only: bool | None = None,
            account_uuid: str | None = None,
    ) -> list[Dataset]:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Listing datasets requires an account uuid")
        modifiable_version_only_query = f'&modifiable_version_only={modifiable_version_only}' if modifiable_version_only is not None else ''
        get_url = f'{await self.data_base_url()}/datasets?account_uuid={account_uuid}&include_hero_asset={include_hero_asset}{modifiable_version_only_query}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return TypeAdapter(list[Dataset]).validate_python(await resp.json())   # type: ignore [no-any-return]

    async def create_dataset(self, dataset: DatasetCreate, account_uuid: str | None = None) -> Dataset:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Creating a dataset requires an account uuid")
        post_url = f'{await self.data_base_url()}/datasets?account_uuid={account_uuid}'
        async with await self.request_with_retry("POST", post_url, content_type=APPLICATION_JSON,
                                                 data=dataset.model_dump_json(exclude_unset=True)) as resp:
            return TypeAdapter(Dataset).validate_python(await resp.json()) # type: ignore [no-any-return]

    async def get_dataset(
            self,
            dataset_uuid: str,
            dataset_version: int | None = None,
            include_stats: bool = False,
            modifiable_version_only: bool | None = None
    ) -> Dataset:
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        modifiable_version_only_query = f'&modifiable_version_only={modifiable_version_only}' if modifiable_version_only is not None else ''
        get_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}?include_stats={include_stats}{version_query}{modifiable_version_only_query}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return TypeAdapter(Dataset).validate_python(await resp.json()) # type: ignore [no-any-return]

    async def update_dataset(self, dataset_uuid: str, dataset: DatasetUpdate, start_auto_annotate: bool = True) -> Dataset:
        patch_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}?start_auto_annotate={start_auto_annotate}'
        log_requests.debug('update_dataset: %s', dataset.model_dump_json())
        async with await self.request_with_retry("PATCH", patch_url, content_type=APPLICATION_JSON,
                                                 data=dataset.model_dump_json(exclude_unset=True, exclude_none=True)) as resp:
            return TypeAdapter(Dataset).validate_python(await resp.json()) # type: ignore [no-any-return]

    async def delete_dataset(self, dataset_uuid: str) -> None:
        delete_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}'
        async with await self.request_with_retry("DELETE", delete_url):
            return

    async def analyze_dataset_version(self, dataset_uuid: str, dataset_version: int | None = None) -> None:
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        post_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}/analyze?{version_query}'
        async with await self.request_with_retry("POST", post_url):
            return

    async def auto_annotate_dataset_version(self, dataset_uuid: str, dataset_version: int | None = None, max_assets: int | None = None) -> None:
        """Deprecated: use `create_auto_annotate_job`, a job you can watch, stop and resume."""
        warnings.warn("auto_annotate_dataset_version is deprecated, use create_auto_annotate_job instead",
                      DeprecationWarning, stacklevel=2)
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        max_assets_query = f'&max_assets={max_assets}' if max_assets is not None else ''
        post_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}/auto_annotate?{version_query}{max_assets_query}'
        async with await self.request_with_retry("POST", post_url):
            return

    """ Auto-annotate jobs """

    async def create_auto_annotate_job(
            self,
            dataset_uuid: str,
            create: AutoAnnotateJobCreate,
            dataset_version: int | None = None,
    ) -> AutoAnnotateJob:
        """Create a job annotating the dataset's modifiable version, or `dataset_version` when it is modifiable.

        A token that expires too soon for the job is answered 401 `token_validity_too_short`: an endpoint
        with an API key refreshes its token once and retries, otherwise `DataApiError` is raised.
        """
        version_query = f'?dataset_version={dataset_version}' if dataset_version is not None else ''
        post_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}/auto-annotate-jobs{version_query}'
        async with data_api_errors():
            async with await self.request_with_retry(
                    "POST", post_url, data=create.model_dump_json(exclude_none=True),
                    content_type=APPLICATION_JSON) as resp:
                return AutoAnnotateJob.model_validate(await resp.json())

    async def list_auto_annotate_jobs(
            self,
            dataset_uuid: str,
            status: AutoAnnotateJobStatus | None = None,
            limit: int = 100,
            offset: int = 0,
            sort: str = "created_at",
            order: str = "desc",
    ) -> Page[AutoAnnotateJob]:
        """One page of the dataset's jobs; `sort` is `created_at` or `updated_at`, `order` `asc` or `desc`."""
        query = {"limit": limit, "offset": offset, "sort": sort, "order": order}
        if status is not None:
            query["status"] = str(status)
        get_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}/auto-annotate-jobs?{urlencode(query)}'
        async with data_api_errors():
            async with await self.request_with_retry("GET", get_url) as resp:
                return Page[AutoAnnotateJob].model_validate(await resp.json())

    async def get_auto_annotate_job(self, job_uuid: str) -> AutoAnnotateJob:
        get_url = f'{await self.data_base_url()}/auto-annotate-jobs/{job_uuid}'
        async with data_api_errors():
            async with await self.request_with_retry("GET", get_url) as resp:
                return AutoAnnotateJob.model_validate(await resp.json())

    async def list_auto_annotate_job_items(
            self,
            job_uuid: str,
            status: AutoAnnotateJobItemStatus | None = None,
            limit: int = 100,
            offset: int = 0,
    ) -> Page[AutoAnnotateJobItem]:
        """One page of the job's assets in processing order, e.g. `status=failed` with their errors."""
        query: dict[str, str | int] = {"limit": limit, "offset": offset}
        if status is not None:
            query["status"] = str(status)
        get_url = f'{await self.data_base_url()}/auto-annotate-jobs/{job_uuid}/items?{urlencode(query)}'
        async with data_api_errors():
            async with await self.request_with_retry("GET", get_url) as resp:
                return Page[AutoAnnotateJobItem].model_validate(await resp.json())

    async def stop_auto_annotate_job(self, job_uuid: str) -> AutoAnnotateJob:
        """Ask the job to stop; it ends `stopped` once its in-flight assets are done."""
        post_url = f'{await self.data_base_url()}/auto-annotate-jobs/{job_uuid}/stop'
        async with data_api_errors():
            async with await self.request_with_retry("POST", post_url) as resp:
                return AutoAnnotateJob.model_validate(await resp.json())

    async def resume_auto_annotate_job(self, job_uuid: str) -> AutoAnnotateJob:
        """Resume a stopped job with this endpoint's token; refreshed and retried like on create."""
        post_url = f'{await self.data_base_url()}/auto-annotate-jobs/{job_uuid}/resume'
        async with data_api_errors():
            async with await self.request_with_retry("POST", post_url) as resp:
                return AutoAnnotateJob.model_validate(await resp.json())

    async def delete_auto_annotate_job(self, job_uuid: str) -> None:
        """Delete a finished job's record; the annotations it wrote stay."""
        delete_url = f'{await self.data_base_url()}/auto-annotate-jobs/{job_uuid}'
        async with data_api_errors():
            async with await self.request_with_retry("DELETE", delete_url):
                return

    async def wait_for_auto_annotate_job(
            self,
            job_uuid: str,
            timeout: float | None = None,
            poll_interval: float = 30.0,
    ) -> AutoAnnotateJob:
        """Return the job once it is `completed`, `stopped` or `failed`.

        With events enabled (`disable_ws=False`) the job is fetched again on each of its change events,
        and every `poll_interval` seconds in case one was lost; without, it is polled.

        Raises:
            TimeoutError: the job did not finish within `timeout` seconds.
        """
        async with asyncio.timeout(timeout):
            job = await self.get_auto_annotate_job(job_uuid)
            if job.is_finished:
                return job
            changed = asyncio.Event()

            async def on_change(event: ChangeEvent) -> None:
                if event.auto_annotate_job_uuid == job_uuid:
                    changed.set()

            dataset_uuid = job.dataset_uuid
            try:
                if not self.disable_ws:
                    await self.add_dataset_event_handler(dataset_uuid, on_change)
                while True:
                    try:
                        await asyncio.wait_for(changed.wait(), poll_interval)
                    except TimeoutError:
                        pass
                    changed.clear()
                    job = await self.get_auto_annotate_job(job_uuid)
                    if job.is_finished:
                        return job
            finally:
                if not self.disable_ws:
                    await self.remove_dataset_event_handler(dataset_uuid, on_change)

    async def freeze_dataset_version(self, dataset_uuid: str, dataset_version: int | None = None) -> Dataset:
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        post_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}/freeze?{version_query}'
        async with await self.request_with_retry("POST", post_url) as resp:
            return parse_obj_as(Dataset, await resp.json())  # type: ignore [no-any-return]

    async def delete_dataset_version(self, dataset_uuid: str, dataset_version: int) -> Dataset:
        delete_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}/versions?dataset_version={dataset_version}'
        async with await self.request_with_retry("DELETE", delete_url) as resp:
            return parse_obj_as(Dataset, await resp.json())  # type: ignore [no-any-return]

    async def delete_annotations(
            self,
            dataset_uuid: str,
            dataset_version: int,
            user_reviews: Sequence[UserReview] = (UserReview.unknown,)
    ) -> None:
        user_reviews_query = ""
        for user_review in user_reviews:
            user_reviews_query += f"&user_review={user_review}"
        delete_url = (f'{await self.data_base_url()}/datasets/{dataset_uuid}/annotations'
                    f'?dataset_version={dataset_version}{user_reviews_query}')
        async with await self.request_with_retry("DELETE", delete_url):
            return

    async def create_dataset_auto_annotate(
            self,
            auto_annotate_create: DatasetAutoAnnotateCreate,
            dataset_uuid: str,
            dataset_version: int | None = None,
    ):
        version_query = f'dataset_version={dataset_version}&' if dataset_version is not None else ''
        post_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}/auto_annotates?{version_query}'
        async with await self.request_with_retry("POST", post_url, content_type=APPLICATION_JSON,
                                                 data=auto_annotate_create.model_dump_json(exclude_unset=True)):
            return

    async def update_dataset_auto_annotate(
            self,
            auto_annotate_update: DatasetAutoAnnotateUpdate,
            dataset_uuid: str,
            auto_annotate: AutoAnnotate,
            source: str,
            dataset_version: int | None = None,
    ):
        version_query = f'dataset_version={dataset_version}&' if dataset_version is not None else ''
        patch_url = (f'{await self.data_base_url()}/datasets/{dataset_uuid}/auto_annotates?'
                     f'auto_annotate={auto_annotate}&'
                     f'source={quote_plus(source)}&'
                     f'{version_query}')
        async with await self.request_with_retry("PATCH", patch_url, content_type=APPLICATION_JSON,
                                                 data=auto_annotate_update.model_dump_json(exclude_unset=True)):
            return


    async def list_dataset_auto_annotates(
            self,
            dataset_uuid: str,
            dataset_version: int | None = None,
            auto_annotate: AutoAnnotate | None = None,
            source: str | None = None,
    ) -> Sequence[DatasetAutoAnnotate]:
        version_query = f'dataset_version={dataset_version}&' if dataset_version is not None else ''
        auto_annotate_query = f'auto_annotate={auto_annotate}&' if auto_annotate is not None else ''
        source_query = f'source={quote_plus(source)}&' if source is not None else ''
        get_url = f'{await self.data_base_url()}/datasets/{dataset_uuid}/auto_annotates?{version_query}{auto_annotate_query}{source_query}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return TypeAdapter(list[DatasetAutoAnnotate]).validate_python(await resp.json()) # type: ignore [no-any-return]

    """ [EXPERIMENTAL] """

    async def evaluate_dataset(
            self,
            evaluate_request: EvaluateRequest,
    ) -> EvaluateJob:
        session = DataClientSession(self, await self.vlm_base_url())

        job = EvaluateJob(
            evaluate_request=evaluate_request,
            session=session,
            callback=self.metrics_collector,
        )
        await self._task_start(job.execute())
        return job

    """" Asset methods """

    async def upload_asset_job(
            self,
            stream: BinaryIO | Callable[[], Any],
            mime_type: str,
            dataset_uuid: str,
            dataset_version: int | None = None,
            external_id: str | None = None,
            sync_transform: bool | None = None,
            no_transform: bool | None = None,
            on_ready: Callable[[DataJob], None] | None = None,
            timeout: aiohttp.ClientTimeout | None = aiohttp.ClientTimeout(total=None, sock_read=600)
    ) -> DataJob:
        session = DataClientSession(self, await self.data_base_url())
        job = _UploadStreamJob(
            stream=stream,
            mime_type=mime_type,
            dataset_uuid=dataset_uuid,
            dataset_version=dataset_version,
            external_id=external_id,
            sync_transform=sync_transform,
            no_transform=no_transform,
            session=session,
            on_ready=on_ready,
            callback=self.metrics_collector,
            timeout=timeout
        )
        await self._task_start(job.execute())
        return job

    async def import_asset_job(
            self,
            asset_import: AssetImport,
            dataset_uuid: str,
            dataset_version: int | None = None,
            external_id: str | None = None,
            partition: str | None = None,
            sync_transform: bool | None = None,
            no_transform: bool | None = None,
            on_ready: Callable[[DataJob], None] | None = None,
            timeout: aiohttp.ClientTimeout | None = aiohttp.ClientTimeout(total=None, sock_read=600)
    ) -> DataJob:
        session = DataClientSession(self, await self.data_base_url())
        job = _ImportFromJob(
            asset_import=asset_import,
            dataset_uuid=dataset_uuid,
            dataset_version=dataset_version,
            external_id=external_id,
            sync_transform=sync_transform,
            no_transform=no_transform,
            session=session,
            partition=partition,
            on_ready=on_ready,
            callback=self.metrics_collector,
            timeout=timeout
        )
        await self._task_start(job.execute())
        return job

    async def list_assets(
            self,
            dataset_uuid: str,
            dataset_version: int | None = None,
            include_annotations: bool = False,
            inclusion_mode: AssetInclusionMode = AssetInclusionMode.annotated_only,
            annotation_inclusion_mode: AnnotationInclusionMode | None = None,
            include_partitions: list[str] | None = None,
            include_auto_annotates: list[AutoAnnotate] | None = None,
            include_sources: list[str] | None = None,
            stream_id: str | None = None,
            source_id: str | None = None,
            captured_at_from_ns: int | None = None,
            captured_at_to_ns: int | None = None,
            include_tags: list[str] | None = None,
    ) -> list[Asset]:
        """The version's assets.

        `stream_id`, `source_id`, `captured_at_from_ns` (inclusive), `captured_at_to_ns` (exclusive) and
        `include_tags` (any of them) select them by their `source_metadata`.
        """
        include_partitions_query = ""
        if include_partitions is not None:
            for include_partition in include_partitions:
                include_partitions_query += f"include_partition={quote_plus(include_partition)}&"
        include_auto_annotates_query = ""
        if include_auto_annotates is not None:
            for include_auto_annotate in include_auto_annotates:
                include_auto_annotates_query += f"include_auto_annotate={include_auto_annotate}&"
        include_sources_query = ""
        if include_sources is not None:
            for include_source in include_sources:
                include_sources_query += f"include_source={quote_plus(include_source)}&"
        get_url = "".join([
            f'{await self.data_base_url()}/assets?dataset_uuid={dataset_uuid}&',
            f'dataset_version={dataset_version}&' if dataset_version is not None else '',
            f'include_annotations={"true" if include_annotations else "false"}&' if include_annotations is not None else '',
            f'inclusion_mode={str(inclusion_mode)}&' if inclusion_mode is not None else '',
            f'annotation_inclusion_mode={str(annotation_inclusion_mode)}&' if annotation_inclusion_mode is not None else '',
            f'{include_partitions_query}',
            f'{include_auto_annotates_query}',
            f'{include_sources_query}',
            _source_filter_query(stream_id, source_id, captured_at_from_ns, captured_at_to_ns, include_tags),
        ])
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(list[Asset], await resp.json()) # type: ignore [no-any-return]

    async def list_dataset_sources(
            self,
            dataset_uuid: str,
            group_by: SourceGrouping | None = None,
            dataset_version: int | None = None,
    ) -> list[DatasetSourceGroup]:
        """The recorded streams, or sources, of a dataset version (its modifiable one by default), the latest capture first.

        Assets without a stream_id or source_id are not listed.
        """
        query: dict[str, str] = {}
        if dataset_version is not None:
            query["dataset_version"] = str(dataset_version)
        if group_by is not None:
            query["group_by"] = str(group_by)
        get_url = f'{await self.data_base_url()}/datasets/{quote_plus(dataset_uuid)}/sources'
        if query:
            get_url += f'?{urlencode(query)}'
        async with data_api_errors():
            async with await self.request_with_retry("GET", get_url) as resp:
                return TypeAdapter(list[DatasetSourceGroup]).validate_python(await resp.json())

    async def get_dataset_timeline(
            self,
            dataset_uuid: str,
            stream_id: str | None = None,
            source_id: str | None = None,
            from_ns: int | None = None,
            to_ns: int | None = None,
            clock: TimelineClock | None = None,
            max_gap_ns: int | None = None,
            limit: int | None = None,
            dataset_version: int | None = None,
    ) -> DatasetTimeline:
        """One stream's or source's assets along one clock; give `stream_id` or `source_id`.

        Chunks are joined into spans, with the gaps between them; chunks recorded twice are set aside, and images
        come back as stills.
        """
        query = _timeline_query(stream_id, source_id, from_ns, to_ns, clock, max_gap_ns, limit, dataset_version)
        get_url = f'{await self.data_base_url()}/datasets/{quote_plus(dataset_uuid)}/timeline?{urlencode(query)}'
        async with data_api_errors():
            async with await self.request_with_retry("GET", get_url) as resp:
                return DatasetTimeline.model_validate(await resp.json())

    async def get_dataset_timeline_playlist(
            self,
            dataset_uuid: str,
            stream_id: str | None = None,
            source_id: str | None = None,
            from_ns: int | None = None,
            to_ns: int | None = None,
            clock: TimelineClock | None = None,
            max_gap_ns: int | None = None,
            limit: int | None = None,
            dataset_version: int | None = None,
            segment_urls: TimelineSegmentUrls | None = None,
    ) -> str:
        """The timeline's MPEG-TS chunks as an HLS VOD playlist.

        With `segment_urls` `proxy`, the default, the segments are URLs of the Dataset API's asset download relative to
        the playlist's URL, fetched with the bearer token; with `signed`, Cloud Storage URLs good for 10 minutes, which
        ffmpeg or any player plays as they are.
        """
        query = _timeline_query(stream_id, source_id, from_ns, to_ns, clock, max_gap_ns, limit, dataset_version)
        if segment_urls is not None:
            query["segment_urls"] = str(segment_urls)
        get_url = f'{await self.data_base_url()}/datasets/{quote_plus(dataset_uuid)}/timeline.m3u8?{urlencode(query)}'
        async with data_api_errors():
            async with await self.request_with_retry("GET", get_url) as resp:
                return await resp.text()

    async def get_asset(self, asset_uuid: str, dataset_uuid: str | None = None,
                        dataset_version: int | None = None, include_annotations: bool = False,
                        include_sources: list[str] | None = None) -> Asset:
        """Get an asset; `include_sources` limits its annotations to those with these sources.

        Pass an auto-annotate job's `annotation_source` with `include_annotations=True` for the annotation
        that job wrote, even when another annotation is the asset's default.
        """
        dataset_query = f'&dataset_uuid={dataset_uuid}' if dataset_uuid is not None else ''
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        sources_query = "".join(f'&include_source={quote_plus(source)}' for source in include_sources or ())
        get_url = f'{await self.data_base_url()}/assets/{asset_uuid}?include_annotations={"true" if include_annotations else "false"}{dataset_query}{version_query}{sources_query}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(Asset, await resp.json()) # type: ignore [no-any-return]

    async def delete_asset(self, asset_uuid: str, dataset_uuid: str | None = None,
                           dataset_version: int | None = None) -> None:
        dataset_query = f'dataset_uuid={dataset_uuid}&' if dataset_uuid is not None else ''
        version_query = f'dataset_version={dataset_version}' if dataset_version is not None else ''
        delete_url = f'{await self.data_base_url()}/assets/{asset_uuid}?{dataset_query}{version_query}'
        async with await self.request_with_retry("DELETE", delete_url):
            return

    async def resurrect_asset(self, asset_uuid: str, dataset_uuid: str, from_dataset_version: int,
                              into_dataset_version: int | None = None) -> None:
        into_version_query = f'&into_dataset_version={into_dataset_version}' if into_dataset_version is not None else ''
        post_url = f'{await self.data_base_url()}/assets/{asset_uuid}/resurrect?dataset_uuid={dataset_uuid}&from_dataset_version={from_dataset_version}{into_version_query}'
        async with await self.request_with_retry("POST", post_url):
            return

    async def update_asset_ground_truth(self, asset_uuid: str, dataset_uuid: str | None = None,
                                        dataset_version: int | None = None,
                                        ground_truth: Sequence[Prediction] | None = None) -> None:
        dataset_query = f'&dataset_uuid={dataset_uuid}' if dataset_uuid is not None else ''
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        patch_url = f'{await self.data_base_url()}/assets/{asset_uuid}/ground_truth?{dataset_query}{version_query}'
        async with await self.request_with_retry("PATCH", patch_url,
                                                 content_type=APPLICATION_JSON if ground_truth else None,
                                                 data=TypeAdapter(Sequence[Prediction]).dump_json(
                                                     ground_truth,
                                                     exclude_unset=True,
                                                     exclude_none=True,
                                                 ) if ground_truth else None):
            return

    async def delete_asset_ground_truth(self, asset_uuid: str, dataset_uuid: str | None = None,
                                        dataset_version: int | None = None) -> None:
        dataset_query = f'&dataset_uuid={dataset_uuid}' if dataset_uuid is not None else ''
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        patch_url = f'{await self.data_base_url()}/assets/{asset_uuid}/ground_truth?{dataset_query}{version_query}'
        async with await self.request_with_retry("DELETE", patch_url):
            return

    async def update_asset_auto_annotation_status(self, asset_uuid: str, auto_annotate: AutoAnnotate,
                                                  user_review: UserReview, approved_threshold: float | None = None,
                                                  dataset_uuid: str | None = None,
                                                  dataset_version: int | None = None) -> None:
        dataset_query = f'&dataset_uuid={dataset_uuid}' if dataset_uuid is not None else ''
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        threshold_query = f'&approved_threshold={approved_threshold}' if approved_threshold is not None else ''
        patch_url = (f'{await self.data_base_url()}/assets/{asset_uuid}/auto_annotations/{auto_annotate}/user_review/'
                     f'{user_review}?{dataset_query}{version_query}{threshold_query}')
        async with await self.request_with_retry("PATCH", patch_url):
            return

    async def download_asset(
            self,
            asset_uuid: str,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
            transcode_mode: TranscodeMode = TranscodeMode.original,
            start_timestamp: int | None = None,
            end_timestamp: int | None = None,
            url_type: AssetUrlType | None = None,
    ) -> StreamReader | DownloadResponse:
        dataset_query = f'&dataset_uuid={dataset_uuid}' if dataset_uuid is not None else ''
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        start_timestamp_query = f'&start_timestamp={start_timestamp}' if start_timestamp is not None else ''
        end_timestamp_query = f'&end_timestamp={end_timestamp}' if end_timestamp is not None else ''
        url_type_query = f'&url_type={url_type}' if url_type is not None else ''
        get_url = (f'{await self.data_base_url()}/assets/{asset_uuid}/download'
                   f'?transcode_mode={transcode_mode}'
                   f'{dataset_query}'
                   f'{version_query}'
                   f'{start_timestamp_query}'
                   f'{end_timestamp_query}'
                   f'{url_type_query}')
        resp = await self.request_with_retry("GET", get_url)
        if 'application/json' in resp.headers.get('Content-Type', ''):
            return parse_obj_as(DownloadResponse, await resp.json()) # type: ignore [no-any-return]
        else:
            return resp.content # type: ignore [no-any-return]

    async def add_asset_annotation(
            self,
            asset_uuid: str,
            predictions: Sequence[Prediction] = (),
            auto_annotate: AutoAnnotate | None = None,
            source: str | None = None,
            user_review: UserReview | None = None,
            approved_threshold: float | None = None,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
    ):
        post_url = "".join([
            f'{await self.data_base_url()}/assets/{asset_uuid}/annotations?',
            f'dataset_uuid={dataset_uuid}&' if dataset_uuid is not None else '',
            f'dataset_version={dataset_version}&' if dataset_version is not None else '',
            f'auto_annotate={str(auto_annotate)}&' if auto_annotate is not None else '',
            f'source={quote_plus(source)}&' if source is not None else '',
            f'user_review={str(user_review)}&' if user_review is not None else '',
            f'approved_threshold={str(approved_threshold)}&' if approved_threshold is not None else '',
        ])

        async with await self.request_with_retry("POST", post_url,
                                                 content_type=APPLICATION_JSON,
                                                 data=TypeAdapter(Sequence[Prediction]).dump_json(
                                                     predictions,
                                                     exclude_unset=True,
                                                     exclude_none=True,
                                                 )):
            return

    async def update_asset_annotation_approval(
            self,
            asset_uuid: str,
            auto_annotate: AutoAnnotate | None = None,
            source: str | None = None,
            user_review: UserReview | None = None,
            approved_threshold: float | None = None,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
    ):
        patch_url = "".join([
            f'{await self.data_base_url()}/assets/{asset_uuid}/annotations?',
            f'dataset_uuid={dataset_uuid}&' if dataset_uuid is not None else '',
            f'dataset_version={dataset_version}&' if dataset_version is not None else '',
            f'auto_annotate={str(auto_annotate)}&' if auto_annotate is not None else '',
            f'source={quote_plus(source)}&' if source is not None else '',
            f'user_review={str(user_review)}&' if user_review is not None else '',
            f'approved_threshold={str(approved_threshold)}&' if approved_threshold is not None else '',
        ])

        async with await self.request_with_retry("PATCH", patch_url):
            return

    async def add_asset_roi(
            self,
            asset_uuid: str,
            roi: Roi,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
    ):
        post_url = "".join([
            f'{await self.data_base_url()}/assets/{asset_uuid}/rois?',
            f'dataset_uuid={dataset_uuid}&' if dataset_uuid is not None else '',
            f'dataset_version={dataset_version}&' if dataset_version is not None else '',
        ])

        async with await self.request_with_retry("POST", post_url,
                                                 content_type=APPLICATION_JSON,
                                                 data=roi.model_dump_json(
                                                     exclude_unset=True,
                                                     exclude_none=True,
                                                 )):
            return

    async def delete_asset_roi(
            self,
            asset_uuid: str,
            name: str,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None
    ) -> None:
        dataset_query = f'&dataset_uuid={dataset_uuid}' if dataset_uuid is not None else ''
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        delete_url = f'{await self.data_base_url()}/assets/{asset_uuid}/rois/{quote_plus(name)}?{dataset_query}{version_query}'
        async with await self.request_with_retry("DELETE", delete_url):
            return

    """ Model methods """

    async def list_models(
            self,
            account_uuid: str | None = None,
    ) -> list[Model]:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Listing models requires an account uuid")
        get_url = f'{await self.data_base_url()}/models?account_uuid={account_uuid}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(list[Model], await resp.json()) # type: ignore [no-any-return]

    async def create_model(self, model: ModelCreate, account_uuid: str | None = None) -> Model:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Creating a model requires an account uuid")
        post_url = f'{await self.data_base_url()}/models?account_uuid={account_uuid}&start_training=False'
        async with await self.request_with_retry("POST", post_url, content_type=APPLICATION_JSON,
                                                 data=model.model_dump_json(exclude_unset=True)) as resp:
            return parse_obj_as(Model, await resp.json()) # type: ignore [no-any-return]

    async def upload_model_artifact(self, model_uuid: str, model_format: ModelExportFormat, artifact_name: str,
                                    stream: BinaryIO, mime_type: str = 'application/octet-stream',
                                    exported_by: ExportedBy = ExportedBy.eyepop,
                                    variant: dict[str, str | list[str]] | None = None) -> None:
        """Upload a model artifact, optionally registering it for one or more export variants.

        A list value in `variant` expands to the cartesian product of all given attributes
        (server-enforced limit of 256 combinations): the binary is stored once and registered
        for every combination. The upload of `model.json`/`ability.json` is the one-shot commit
        that flips all export rows of the variant set to `finished` — it must be called with the
        identical `variant` as the preceding artifact uploads.
        """
        variant_query = _variant_query(variant)
        put_url = (f'{await self.data_base_url()}/models/{model_uuid}/exports/{exported_by}'
                   f'/formats/{model_format}/artifacts/{artifact_name}'
                   f'{f"?{variant_query}" if variant_query else ""}')
        async with await self.request_with_retry("PUT", put_url, data=stream, content_type=mime_type,
                                                 timeout=aiohttp.ClientTimeout(total=None, sock_read=600)):
            return

    async def create_model_from_dataset(self, dataset_uuid: str, dataset_version: int | None, model: ModelCreate, start_training: bool = True) -> Model:
        post_url = f'{await self.data_base_url()}/models?dataset_uuid={dataset_uuid}&dataset_version={dataset_version}&start_training={start_training}'
        async with await self.request_with_retry("POST", post_url, content_type=APPLICATION_JSON,
                                                 data=model.model_dump_json(exclude_unset=True)) as resp:
            return parse_obj_as(Model, await resp.json()) # type: ignore [no-any-return]

    async def get_model(self, model_uuid: str) -> Model:
        get_url = f'{await self.data_base_url()}/models/{model_uuid}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(Model, await resp.json()) # type: ignore [no-any-return]

    async def get_model_progress(self, model_uuid: str) -> ModelTrainingProgress:
        get_url = f'{await self.data_base_url()}/models/{model_uuid}/progress'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(ModelTrainingProgress, await resp.json()) # type: ignore [no-any-return]

    async def update_model(self, model_uuid: str, model: ModelUpdate) -> Model:
        patch_url = f'{await self.data_base_url()}/models/{model_uuid}'
        async with await self.request_with_retry("PATCH", patch_url, content_type=APPLICATION_JSON,
                                                 data=model.model_dump_json(
                                                     exclude_unset=True, exclude_none=True
                                                 )) as resp:
            return parse_obj_as(Model, await resp.json()) # type: ignore [no-any-return]

    async def delete_model(self, model_uuid: str) -> None:
        delete_url = f'{await self.data_base_url()}/models/{model_uuid}'
        async with await self.request_with_retry("DELETE", delete_url):
            return

    async def train_model(self, model_uuid: str) -> Model:
        post_url = f'{await self.data_base_url()}/models/{model_uuid}/train'
        async with await self.request_with_retry("POST", post_url) as resp:
            return parse_obj_as(Model, await resp.json()) # type: ignore [no-any-return]

    async def publish_model(self, model_uuid: str) -> Model:
        post_url = f'{await self.data_base_url()}/models/{model_uuid}/publish'
        async with await self.request_with_retry("POST", post_url) as resp:
            return parse_obj_as(Model, await resp.json()) # type: ignore [no-any-return]

    """ Model aliases methods """

    async def list_model_aliases(
            self,
            account_uuid: str | None = None,
    ) -> list[ModelAlias]:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Listing model aliases requires an account uuid")
        get_url = f'{await self.data_base_url()}/model_aliases?account_uuid={account_uuid}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(list[ModelAlias], await resp.json()) # type: ignore [no-any-return]

    async def create_model_alias(
            self,
            model_alias: ModelAliasCreate,
            dry_run: bool = False,
            account_uuid: str | None = None
    ) -> ModelAlias:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Creating a model alias requires an account uuid")
        post_url = f'{await self.data_base_url()}/model_aliases?account_uuid={account_uuid}&dry_run={dry_run}'
        async with await self.request_with_retry("POST", post_url, content_type=APPLICATION_JSON,
                                                 data=model_alias.model_dump_json(exclude_unset=True)) as resp:
            return parse_obj_as(ModelAlias, await resp.json()) # type: ignore [no-any-return]

    async def get_model_alias(self, name: str) -> ModelAlias:
        get_url = f'{await self.data_base_url()}/model_aliases/{name}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(ModelAlias, await resp.json()) # type: ignore [no-any-return]

    async def delete_model_alias(self, name: str) -> None:
        delete_url = f'{await self.data_base_url()}/model_aliases/{name}'
        async with await self.request_with_retry("DELETE", delete_url):
            return

    async def update_model_alias(self, name: str, model_alias: ModelAliasUpdate) -> ModelAlias:
        patch_url = f'{await self.data_base_url()}/model_aliases/{name}'
        async with await self.request_with_retry("PATCH", patch_url, content_type=APPLICATION_JSON,
                                                 data=model_alias.model_dump_json(
                                                     exclude_unset=True, exclude_none=True
                                                 )) as resp:
            return parse_obj_as(ModelAlias, await resp.json()) # type: ignore [no-any-return]

    async def set_model_alias_tag(self, name: str, tag: str, model_uuid: str) -> None:
        patch_url = f'{await self.data_base_url()}/model_aliases/{name}/{tag}?model_uuid={model_uuid}'
        async with await self.request_with_retry("PATCH", patch_url):
            return

    async def delete_model_alias_tag(self, name: str, tag: str) -> None:
        delete_url = f'{await self.data_base_url()}/model_aliases/{name}/{tag}'
        async with await self.request_with_retry("DELETE", delete_url):
            return

    """ Arrow im and export methods """
    async def export_assets(
            self,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
            asset_uuids: list[str] | None = None,
            model_uuid: str | None = None,
            transcode_mode: TranscodeMode = TranscodeMode.image_original_size,
            asset_url_type: AssetUrlType | None = None,
            inclusion_mode: AssetInclusionMode = AssetInclusionMode.annotated_only,
            annotation_inclusion_mode: AnnotationInclusionMode = AnnotationInclusionMode.all,
            include_external_ids: bool = False,
            freeze_dataset_version: bool | None = None,
            include_partitions: list[str] | None = None,
            include_auto_annotates: list[AutoAnnotate] | None = None,
            include_sources: list[str] | None = None,
    ) -> StreamReader:
        asset_url_type_query = f'asset_url_type={asset_url_type}&' if asset_url_type is not None else ''
        dataset_uuid_query = f'dataset_uuid={dataset_uuid}&' if dataset_uuid is not None else ''
        dataset_version_query = f'dataset_version={dataset_version}&' if dataset_version is not None else ''
        asset_uuids_query = ""
        if asset_uuids is not None:
            for asset_uuid in asset_uuids:
                asset_uuids_query += f"asset_uuid={asset_uuid}&"
        model_uuid_query = f'model_uuid={model_uuid}&' if model_uuid is not None else ''
        freeze_dataset_version_query = f'freeze_dataset_version={freeze_dataset_version}&' if freeze_dataset_version is not None else ''
        include_partitions_query = ""
        if include_partitions is not None:
            for include_partition in include_partitions:
                include_partitions_query += f"include_partition={quote_plus(include_partition)}&"
        include_auto_annotates_query = ""
        if include_auto_annotates is not None:
            for include_auto_annotate in include_auto_annotates:
                include_auto_annotates_query += f"include_auto_annotate={include_auto_annotate}&"
        include_sources_query = ""
        if include_sources is not None:
            for include_source in include_sources:
                include_sources_query += f"include_source={quote_plus(include_source)}&"
        get_url = (f'{await self.data_base_url()}/exports/assets?'
                   f'{dataset_uuid_query}'
                   f'{dataset_version_query}'
                   f'{asset_uuids_query}'
                   f'{model_uuid_query}'
                   f'transcode_mode={transcode_mode}&'
                   f'inclusion_mode={inclusion_mode}&'
                   f'annotation_inclusion_mode={annotation_inclusion_mode}&'
                   f'include_external_ids={"true" if include_external_ids else "false"}&'
                   f'{asset_url_type_query}'
                   f'{freeze_dataset_version_query}'
                   f'{include_partitions_query}'
                   f'{include_auto_annotates_query}'
                   f'{include_sources_query}')

        resp = await self.request_with_retry(
            method="GET",
            url=get_url,
            accept=MIME_TYPE_APACHE_ARROW_FILE_VERSIONED,
            timeout=aiohttp.ClientTimeout(total=None, sock_read=600)
        )
        return resp.content # type: ignore [no-any-return]

    async def import_assets(
            self,
            arrow_stream: BinaryIO | AsyncIterable[bytes],
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
            model_uuid: str | None = None
    ) -> None:
        dataset_uuid_query = f'dataset_uuid={dataset_uuid}&' if dataset_uuid is not None else ''
        dataset_version_query = f'dataset_version={dataset_version}&' if dataset_version is not None else ''
        model_uuid_query = f'model_uuid={model_uuid}&' if model_uuid is not None else ''
        post_url = (f'{await self.data_base_url()}/imports/assets?'
                   f'{dataset_uuid_query}'
                   f'{dataset_version_query}'
                   f'{model_uuid_query}')
        await self.request_with_retry(
            "POST", post_url,
            data=arrow_stream,
            content_type=MIME_TYPE_APACHE_ARROW_FILE_VERSIONED,
            timeout=aiohttp.ClientTimeout(total=None, sock_read=600)
        )

    async def model_training_audits(self, model_uuids: list[str]) -> list[ModelTrainingAuditRecord]:
        model_uuid_query = ""
        for model_uuid in model_uuids:
            model_uuid_query += f"model_uuid={model_uuid}&"
        get_url = f'{await self.data_base_url()}/exports/model_training_audits?{model_uuid_query}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return TypeAdapter(list[ModelTrainingAuditRecord]).validate_python(await resp.json()) # type: ignore [no-any-return]


    async def export_model_urls(self, model_uuids: list[str], model_formats: list[ModelExportFormat], device_name: str | None = None,
                                variant: dict[str, str] | None = None) -> list[ExportedUrlResponse]:
        """Fetch export URLs, optionally for a single specific variant.

        Exports are matched by strict variant equality, falling back to the default variant
        (the export without variant attributes) when no export matches exactly.
        """
        if device_name is not None:
            warnings.warn("device_name is deprecated, use variant={'qualcomm_device_name': ...} instead",
                          DeprecationWarning, stacklevel=2)
        model_uuid_query = ""
        for model_uuid in model_uuids:
            model_uuid_query += f"model_uuid={model_uuid}&"
        model_format_query = ""
        for model_format in model_formats:
            model_format_query += f"model_format={model_format}&"
        device_name_query = f"device_name={quote_plus(device_name)}&" if device_name is not None else ""
        variant_query = _variant_query(variant)
        get_url = f'{await self.data_base_url()}/exports/model_urls?{model_uuid_query}{model_format_query}{device_name_query}{variant_query}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return TypeAdapter(list[ExportedUrlResponse]).validate_python(await resp.json()) # type: ignore [no-any-return]

    async def resolve_aliases(self, aliases: list[str]) -> list[AliasResolution]:
        alias_query = ""
        for alias in aliases:
            alias_query += f"alias={alias}&"
        get_url = f'{await self.data_base_url()}/exports/aliases?{alias_query}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return TypeAdapter(list[AliasResolution]).validate_python(await resp.json()) # type: ignore [no-any-return]

    async def export_model_artifacts(self, model_uuids: list[str], model_formats: list[ModelExportFormat], device_name: str | None = None,
                                     artifact_type: ArtifactType | None = None,
                                     variant: dict[str, str] | None = None) -> StreamReader:
        """Fetch export artifacts, optionally for a single specific variant.

        Exports are matched by strict variant equality, falling back to the default variant
        (the export without variant attributes) when no export matches exactly.
        """
        if device_name is not None:
            warnings.warn("device_name is deprecated, use variant={'qualcomm_device_name': ...} instead",
                          DeprecationWarning, stacklevel=2)
        model_uuid_query = ""
        for model_uuid in model_uuids:
            model_uuid_query += f"model_uuid={model_uuid}&"
        model_format_query = ""
        for model_format in model_formats:
            model_format_query += f"model_format={model_format}&"
        device_name_query = f"device_name={quote_plus(device_name)}&" if device_name is not None else ""
        type_query = f"artifact_type={artifact_type}&" if artifact_type is not None else ""
        variant_query = _variant_query(variant)

        get_url = f'{await self.data_base_url()}/exports/model_artifacts?{model_uuid_query}{model_format_query}{device_name_query}{type_query}{variant_query}'
        resp = await self.request_with_retry("GET", get_url)
        return resp.content  # type: ignore [no-any-return]


    async def model_training_event(self, model_training_event: ModelTrainingEvent, model_uuid: str) -> None:
        post_url = f'{await self.data_base_url()}/models/{model_uuid}/events'
        await self.request_with_retry(
            "POST", post_url,
            data=model_training_event.model_dump_json(exclude_unset=True),
            content_type=APPLICATION_JSON,
        )

    async def qc_ai_hub_model_export(self, model_uuid: str, export_params: list[QcAiHubExportParams]) -> None:
        post_url = f'{await self.data_base_url()}/models/{model_uuid}/exports/qc_ai_hub'
        await self.request_with_retry(
            "POST", post_url,
            data=TypeAdapter(list[QcAiHubExportParams]).dump_json(export_params),
            content_type=APPLICATION_JSON,
        )

    # --- Workflow Endpoints ---
    async def start_workflow(
        self,
        template_name: str,
        workflow_create: CreateWorkflowBody,
        account_uuid: str | None = None,
    ) -> CreateWorkflowResponse:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Starting a workflow requires an account uuid")
        query = f'template_name={template_name}'
        query += f'&account_uuid={account_uuid}'
        post_url = f'{await self.data_base_url()}/workflows?{query}'
        async with await self.request_with_retry(
            "POST", post_url,
            content_type=APPLICATION_JSON,
            data=workflow_create.model_dump_json(exclude_unset=True)
        ) as resp:
            return parse_obj_as(CreateWorkflowResponse, await resp.json()) # type: ignore [no-any-return]

    async def get_workflow(
            self,
            workflow_id: str,
            account_uuid: str | None = None
    ) -> ListWorkflowItem:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Fetching a workflow requires an account uuid")
        get_url = f'{await self.data_base_url()}/workflows/{workflow_id}?account_uuid={account_uuid}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(ListWorkflowItem, await resp.json())  # type: ignore [no-any-return]

    async def list_workflows(
        self,
        dataset_uuid: list[str] | None = None,
        model_uuid: list[str] | None = None,
        phase: list[ArgoWorkflowPhase] | None = None,
        account_uuid: str | None = None
    ) -> list[ListWorkflowItem]:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Fetching a workflow requires an account uuid")
        query = f'account_uuid={account_uuid}'
        if dataset_uuid:
            for uuid in dataset_uuid:
                query += f'&dataset_uuid={uuid}'
        if model_uuid:
            for uuid in model_uuid:
                query += f'&model_uuid={uuid}'
        if phase:
            for p in phase:
                query += f'&phase={p.value}'
        get_url = f'{await self.data_base_url()}/workflows?{query}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(list[ListWorkflowItem], await resp.json()) # type: ignore [no-any-return]

    """ Ad hoc inference Api [EXPERIMENTAL] """

    async def infer_asset(
            self,
            asset_uuid: str,
            infer_request: InferRequest,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
            transcode_mode: TranscodeMode | None = None,
            start_timestamp: int | None = None,
            end_timestamp: int | None = None,
            priority: str | None = None,
    ) -> InferJob:
        dataset_query = f'&dataset_uuid={dataset_uuid}' if dataset_uuid is not None else ''
        version_query = f'&dataset_version={dataset_version}' if dataset_version is not None else ''
        start_timestamp_query = f'&start_timestamp={start_timestamp}' if start_timestamp is not None else ''
        end_timestamp_query = f'&end_timestamp={end_timestamp}' if end_timestamp is not None else ''
        transcode_mode_query = f'&transcode_mode={transcode_mode}' if transcode_mode is not None else ''

        asset_url = (f'ai.eyepop://data/assets/{asset_uuid}?'
                   f'{dataset_query}'
                   f'{version_query}'
                   f'{transcode_mode_query}'
                   f'{start_timestamp_query}'
                   f'{end_timestamp_query}')

        session = DataClientSession(self, await self.vlm_base_url())

        job = InferJob(
            asset_url=asset_url,
            infer_request=infer_request,
            session=session,
            callback=self.metrics_collector,
            priority=priority,
        )
        await self._task_start(job.execute())
        return job

    """ Vlm Ability Management Api """

    async def list_vlm_ability_groups(
            self,
            account_uuid: str | None = None,
    ) -> list[VlmAbilityGroupResponse]:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Listing Vlm Ability Groups requires an account uuid")
        get_url = f'{await self.data_base_url()}/vlm_ability_groups?account_uuid={account_uuid}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(list[VlmAbilityGroupResponse], await resp.json()) # type: ignore [no-any-return]

    async def create_vlm_ability_group(self, create: VlmAbilityGroupCreate, account_uuid: str | None = None) -> VlmAbilityGroupResponse:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Creating Vlm Ability Groups requires an account uuid")
        post_url = f'{await self.data_base_url()}/vlm_ability_groups?account_uuid={account_uuid}'
        async with await self.request_with_retry("POST", post_url, content_type=APPLICATION_JSON,
                                                 data=create.model_dump_json(exclude_unset=True, exclude_none=True)) as resp:
            return parse_obj_as(VlmAbilityGroupResponse, await resp.json()) # type: ignore [no-any-return]

    async def get_vlm_ability_group(self, vlm_ability_group_uuid: str) -> VlmAbilityGroupResponse:
        get_url = f'{await self.data_base_url()}/vlm_ability_groups/{vlm_ability_group_uuid}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(VlmAbilityGroupResponse, await resp.json()) # type: ignore [no-any-return]

    async def update_vlm_ability_group(self, vlm_ability_group_uuid: str, update: VlmAbilityGroupUpdate) -> VlmAbilityGroupResponse:
        patch_url = f'{await self.data_base_url()}/vlm_ability_groups/{vlm_ability_group_uuid}'
        async with await self.request_with_retry("PATCH", patch_url, content_type=APPLICATION_JSON,
                                                 data=update.model_dump_json(exclude_unset=True)) as resp:
            return parse_obj_as(VlmAbilityGroupResponse, await resp.json()) # type: ignore [no-any-return]

    async def delete_vlm_ability_group(self, vlm_ability_group_uuid: str) -> None:
        delete_url = f'{await self.data_base_url()}/vlm_ability_groups/{vlm_ability_group_uuid}'
        async with await self.request_with_retry("DELETE", delete_url):
            return

    async def list_vlm_abilities(
            self,
            account_uuid: str | None = None,
            vlm_ability_group_uuid: str | None = None,
    ) -> list[VlmAbilityResponse]:
        if vlm_ability_group_uuid is None:
            if account_uuid is None:
                account_uuid = self.account_uuid
            if account_uuid is None:
                raise ValueError("Listing Vlm Abilities requires an account uuid")
            get_url = f'{await self.data_base_url()}/vlm_abilities?account_uuid={account_uuid}'
        else:
            get_url = f'{await self.data_base_url()}/vlm_abilities?vlm_ability_group_uuid={vlm_ability_group_uuid}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(list[VlmAbilityResponse], await resp.json()) # type: ignore [no-any-return]

    async def create_vlm_ability(
            self,
            create: VlmAbilityCreate,
            account_uuid: str | None = None,
            vlm_ability_group_uuid: str | None = None,
    ) -> VlmAbilityResponse:
        _warn_if_worker_release(create, stacklevel=2)
        return await self._create_vlm_ability(create, account_uuid, vlm_ability_group_uuid)

    async def _create_vlm_ability(
            self,
            create: VlmAbilityCreate,
            account_uuid: str | None,
            vlm_ability_group_uuid: str | None,
    ) -> VlmAbilityResponse:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Creating Vlm Abilities requires an account uuid")
        group_query = f'&vlm_ability_group_uuid={vlm_ability_group_uuid}' if vlm_ability_group_uuid else ''
        post_url = f'{await self.data_base_url()}/vlm_abilities?account_uuid={account_uuid}{group_query}'
        async with await self.request_with_retry("POST", post_url, content_type=APPLICATION_JSON,
                                                 data=_vlm_ability_body(create, exclude_none=True)) as resp:
            return parse_obj_as(VlmAbilityResponse, await resp.json()) # type: ignore [no-any-return]

    async def refine_vlm_ability(
            self,
            vlm_ability_uuid: str,
            auto_prompt: AutoPromptConfig | None = None,
            auto_task: AutoTask | None = None,
    ) -> VlmAbilityResponse:
        if auto_prompt is not None:
            post_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}/refine'
            async with await self.request_with_retry("POST", post_url, content_type=APPLICATION_JSON,
                                                     data=auto_prompt.model_dump_json(exclude_unset=True, exclude_none=True)) as resp:
                return parse_obj_as(VlmAbilityResponse, await resp.json()) # type: ignore [no-any-return]
        elif auto_task is not None:
            post_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}/refine_task'
            async with await self.request_with_retry("POST", post_url, content_type=APPLICATION_JSON,
                                                     data=auto_task.model_dump_json(exclude_unset=True, exclude_none=True)) as resp:
                return parse_obj_as(VlmAbilityResponse, await resp.json()) # type: ignore [no-any-return]
        else:
            raise ValueError("Refine Vlm Abilities requires an auto_prompt or auto_task parameter")

    async def clone_vlm_ability(
            self,
            vlm_ability_uuid: str,
            account_uuid: str | None = None,
            name: str | None = None,
            default_alias_name: str | None = None,
    ) -> VlmAbilityResponse:
        if account_uuid is None:
            account_uuid = self.account_uuid
        if account_uuid is None:
            raise ValueError("Creating Vlm Abilities requires an account uuid")
        params = {
            account_uuid: account_uuid,
        }
        if name is not None:
            params['name'] = name
        if default_alias_name is not None:
            params['default_alias_name'] = default_alias_name

        post_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}/clone?{urlencode(params)}'
        async with await self.request_with_retry("POST", post_url) as resp:
            return parse_obj_as(VlmAbilityResponse, await resp.json()) # type: ignore [no-any-return]

    async def get_vlm_ability(self, vlm_ability_uuid: str) -> VlmAbilityResponse:
        get_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(VlmAbilityResponse, await resp.json()) # type: ignore [no-any-return]

    async def update_vlm_ability(self, vlm_ability_uuid: str, update: VlmAbilityUpdate) -> VlmAbilityResponse:
        _warn_if_worker_release(update, stacklevel=2)
        return await self._update_vlm_ability(vlm_ability_uuid, update)

    async def _update_vlm_ability(self, vlm_ability_uuid: str, update: VlmAbilityUpdate) -> VlmAbilityResponse:
        patch_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}'
        async with await self.request_with_retry("PATCH", patch_url, content_type=APPLICATION_JSON,
                                                 data=_vlm_ability_body(update, exclude_none=False)) as resp:
            return parse_obj_as(VlmAbilityResponse, await resp.json()) # type: ignore [no-any-return]

    async def delete_vlm_ability(self, vlm_ability_uuid: str) -> None:
        delete_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}'
        async with await self.request_with_retry("DELETE", delete_url):
            return

    async def publish_vlm_ability(
            self,
            vlm_ability_uuid: str,
            alias_name: str | None = None,
            tag_name: str | None = None,
    ) -> VlmAbilityResponse:
        alias_name_query = f'alias_name={alias_name}&' if alias_name else ''
        tag_name_query = f'tag_name={tag_name}&' if tag_name else ''
        post_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}/publish?{alias_name_query}{tag_name_query}'
        async with await self.request_with_retry("POST", post_url) as resp:
            return parse_obj_as(VlmAbilityResponse, await resp.json()) # type: ignore [no-any-return]

    async def add_vlm_ability_alias(
            self,
            vlm_ability_uuid: str,
            alias_name: str,
            tag_name: str | None
    ) -> VlmAbilityResponse:
        post_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}/alias/{alias_name}/tag/{tag_name if tag_name else ""}'
        async with await self.request_with_retry("POST", post_url) as resp:
            return parse_obj_as(VlmAbilityResponse, await resp.json()) # type: ignore [no-any-return]

    async def remove_vlm_ability_alias(
            self,
            vlm_ability_uuid: str,
            alias_name: str,
            tag_name: str,
    ) -> VlmAbilityResponse:
        delete_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}/alias/{alias_name}/tag/{tag_name}'
        async with await self.request_with_retry("DELETE", delete_url) as resp:
            return parse_obj_as(VlmAbilityResponse, await resp.json()) # type: ignore [no-any-return]

    async def list_vlm_ability_evaluations(self, vlm_ability_uuid: str) -> list[DatasetAutoAnnotate]:
        get_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}/evaluations'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(list[DatasetAutoAnnotate], await resp.json()) # type: ignore [no-any-return]

    async def get_vlm_ability_evaluation(self, vlm_ability_uuid: str, source: str) -> DatasetAutoAnnotate:
        get_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}/evaluations/{source}'
        async with await self.request_with_retry("GET", get_url) as resp:
            return parse_obj_as(DatasetAutoAnnotate, await resp.json()) # type: ignore [no-any-return]

    async def start_vlm_ability_evaluation(self, vlm_ability_uuid: str, evaluate_request: EvaluateRequest) -> DatasetAutoAnnotate:
        post_url = f'{await self.data_base_url()}/vlm_abilities/{vlm_ability_uuid}/evaluations'
        async with await self.request_with_retry(
                method="POST",
                url=post_url,
                content_type=APPLICATION_JSON,
                data=evaluate_request.model_dump_json(exclude_none=True)
        ) as resp:
            return parse_obj_as(DatasetAutoAnnotate, await resp.json()) # type: ignore [no-any-return]


def _source_filter_query(
        stream_id: str | None,
        source_id: str | None,
        captured_at_from_ns: int | None,
        captured_at_to_ns: int | None,
        include_tags: list[str] | None,
) -> str:
    """The source_metadata filters of a list of assets, each followed by `&`, as the other members of its query are."""
    pairs: list[tuple[str, str]] = []
    if stream_id is not None:
        pairs.append(("stream_id", stream_id))
    if source_id is not None:
        pairs.append(("source_id", source_id))
    if captured_at_from_ns is not None:
        pairs.append(("captured_at_from_ns", str(captured_at_from_ns)))
    if captured_at_to_ns is not None:
        pairs.append(("captured_at_to_ns", str(captured_at_to_ns)))
    pairs.extend(("include_tag", tag) for tag in include_tags or [])
    return "".join(f"{urlencode([pair])}&" for pair in pairs)


def _timeline_query(
        stream_id: str | None,
        source_id: str | None,
        from_ns: int | None,
        to_ns: int | None,
        clock: TimelineClock | None,
        max_gap_ns: int | None,
        limit: int | None,
        dataset_version: int | None,
) -> dict[str, str]:
    members = {
        "stream_id": stream_id,
        "source_id": source_id,
        "from_ns": from_ns,
        "to_ns": to_ns,
        "clock": clock,
        "max_gap_ns": max_gap_ns,
        "limit": limit,
        "dataset_version": dataset_version,
    }
    return {key: str(value) for key, value in members.items() if value is not None}
