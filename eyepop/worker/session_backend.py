import asyncio
import json
import logging
import time
import warnings
from io import StringIO
from typing import TYPE_CHECKING, Any, AsyncIterable, Callable
from urllib.parse import quote, urlencode, urljoin

import aiohttp
from pydantic import TypeAdapter

from eyepop.compute.api import fetch_session_endpoint
from eyepop.compute.context import ComputeContext
from eyepop.exceptions import (
    ComputeSessionException,
    PopConfigurationException,
    PopNotReachableException,
    PopNotStartedException,
    dataset_refusal,
)
from eyepop.settings import settings
from eyepop.worker.dataset import check_dataset, check_motion_only, motion_only_members
from eyepop.worker.load_balancer import EndpointLoadBalancer
from eyepop.worker.media import MEDIA_READ_TIMEOUT
from eyepop.worker.outputs import check_caller_events, check_outputs
from eyepop.worker.worker_backend import WorkerBackend
from eyepop.worker.worker_jobs import WorkerJob, WorkerSource, _iter_lines, _UploadSource
from eyepop.worker.worker_types import ComponentParams, Pop, PredictionVersion

if TYPE_CHECKING:
    from eyepop.worker.worker_endpoint import WorkerEndpoint

log = logging.getLogger('eyepop')
log_requests = logging.getLogger('eyepop.requests')


class SessionBackend(WorkerBackend):
    """Runs jobs on a worker session: a compute API session, a named pop, or a worker found through its config."""

    def __init__(
            self,
            endpoint: 'WorkerEndpoint',
            pipeline_image: str | None,
            pipeline_version: str | None,
            session_name: str | None,
    ):
        self.endpoint = endpoint
        self.relay = bool(getattr(endpoint, 'relay', False))
        compute_ctx = endpoint.compute_ctx
        if compute_ctx:
            if pipeline_image:
                compute_ctx.pipeline_image = pipeline_image
            if pipeline_version:
                compute_ctx.pipeline_version = pipeline_version
            if session_name:
                compute_ctx.session_name = session_name
            # A relayed pipeline's pop is not resolved on the instance, so the session is only looked up
            # (GET /v1/sessions): a session created with the pop would start a local pipeline of it.
            compute_ctx.pop = endpoint.pop.model_dump() if endpoint.pop is not None and not self.relay else None
            self.is_dev_mode = not bool(endpoint.permanent_session_uuid)
        else:
            self.is_dev_mode = True

        self.worker_config = None
        self.load_balancer = EndpointLoadBalancer([])
        self._owns_pipeline_id = False
        self._pipeline_create_lock = asyncio.Lock()
        self._running: set[WorkerJob] = set()
        self.last_fetch_config_success_time = None
        self.last_fetch_config_error = None
        self.last_fetch_config_error_time = None

        endpoint.add_retry_handler(404, self._retry_404)

    @property
    def compute_ctx(self) -> ComputeContext | None:
        return self.endpoint.compute_ctx

    @compute_ctx.setter
    def compute_ctx(self, compute_ctx: ComputeContext | None):
        self.endpoint.compute_ctx = compute_ctx

    @property
    def client_session(self) -> aiohttp.ClientSession | None:
        return self.endpoint.client_session

    def _is_compute_transient(self) -> bool:
        return self.compute_ctx is not None and self.endpoint.permanent_session_uuid is None

    def _runs_on_instance_pipeline(self) -> bool:
        # An on-premise instance serves one fixed pop and refuses a pipeline of any other,
        # so a local endpoint without a pop of its own runs on the instance's pipeline.
        # A relayed endpoint starts a pipeline of its own.
        return (self.endpoint.is_local_mode and not self.relay
                and self.compute_ctx is not None and self.compute_ctx.pop is None)

    async def _authorization_headers(self) -> dict[str, str]:
        headers = {}
        authorization_header = await self.endpoint._authorization_header()
        if authorization_header is not None:
            headers['Authorization'] = authorization_header
        return headers

    async def _retry_404(self, status_code: int, failed_attempts: int) -> bool:
        if failed_attempts > 1:
            return False
        else:
            log_requests.debug('after 404, about to retry with fresh config')
            self.worker_config = None
            self._owns_pipeline_id = False
            if self._is_compute_transient():
                assert self.compute_ctx is not None
                self.compute_ctx.pipeline_id = ""
                self.compute_ctx.pipeline_owned = False
            return True

    async def disconnect(self, timeout: float | None = None):
        client_timeout = None
        if timeout is not None:
            client_timeout = aiohttp.ClientTimeout(total=timeout)
        deletes_pipeline = (self.is_dev_mode and self.endpoint.pop_id == 'transient'
                            and self._has_pipeline_id()
                            and (not self._is_compute_transient() or self._owns_pipeline_id)
                            and self.client_session is not None)
        if not deletes_pipeline:
            # Deleting the pipeline is what ends a live source. On one that stays, the
            # endpoint would wait on its live jobs forever, so stop them; finite jobs finish.
            for job in [job for job in self._running if job.source.live()]:
                await job.cancel()
        else:
            worker_config = self.worker_config
            assert worker_config is not None and self.client_session is not None
            try:
                await self._delete_pipeline(await self.dev_mode_base_url(), worker_config["pipeline_id"],
                                            client_timeout)
            except Exception as e:
                log.exception(e, exc_info=True)
            finally:
                worker_config.pop("pipeline_id", None)
                self._owns_pipeline_id = False
                if self.compute_ctx:
                    self.compute_ctx.pipeline_id = ""
                    self.compute_ctx.pipeline_owned = False

    async def connect(self):
        # Narrow Optional[ClientSession] — connect is only called after the endpoint's connect()
        assert self.client_session is not None
        if self.worker_config is not None:
            return

        if self.last_fetch_config_error_time is not None and self.last_fetch_config_error_time > time.time() - settings.min_config_reconnect_secs:
            if self.last_fetch_config_error is not None:
                raise self.last_fetch_config_error
            raise aiohttp.ClientConnectionError()

        if self.last_fetch_config_success_time is not None and self.last_fetch_config_success_time > time.time() - settings.min_config_reconnect_secs:
            raise aiohttp.ClientConnectionError()

        if self.compute_ctx:
            # The instance's pipeline is re-read on every connect: the one this endpoint
            # knew may be gone, and the endpoint cannot create one in its place.
            if not self.compute_ctx.session_endpoint or self._runs_on_instance_pipeline():
                log_requests.debug("Fetching compute API session")
                self.compute_ctx = await fetch_session_endpoint(
                    compute_ctx=self.compute_ctx,
                    client_session=self.client_session,
                    permanent_session_uuid=self.endpoint.permanent_session_uuid,
                    is_local_mode=self.endpoint.is_local_mode,
                )
                self.endpoint.eyepop_url = self.compute_ctx.session_endpoint
                log_requests.debug(f"Compute session ready: {self.compute_ctx.session_endpoint}")

            pipeline_id = self.compute_ctx.pipeline_id
            self._owns_pipeline_id = bool(pipeline_id and self.compute_ctx.pipeline_owned)
            if self._is_compute_transient() and not self._owns_pipeline_id and not self._runs_on_instance_pipeline():
                pipeline_id = ""

            self.worker_config = {
                "session_endpoint": self.compute_ctx.session_endpoint,
                "pipeline_id": pipeline_id,
                "endpoints": [],
            }

            self.last_fetch_config_success_time = time.time()
            self.last_fetch_config_error = None
            self.last_fetch_config_error_time = None
        else:
            if self.endpoint.pop_id == 'transient':
                config_url = f'{self.endpoint.eyepop_url}/workers/config'
            else:
                config_url = f'{self.endpoint.eyepop_url}/pops/{self.endpoint.pop_id}/config?auto_start={self.endpoint.auto_start}'
            headers = await self._authorization_headers()
            try:
                async with self.client_session.get(config_url, headers=headers) as response:
                    self.worker_config = await response.json()
                self.last_fetch_config_success_time = time.time()
                self.last_fetch_config_error = None
                self.last_fetch_config_error_time = None
            except aiohttp.ClientResponseError as e:
                if e.status != 401:
                    self.last_fetch_config_error = e
                    self.last_fetch_config_error_time = time.time()
                    raise e
                else:
                    self.endpoint.token = None
                    self.endpoint.expire_token_time = None
                    headers = await self._authorization_headers()
                    async with self.client_session.get(config_url, headers=headers) as retried_response:
                        self.worker_config = await retried_response.json()
            except aiohttp.ClientConnectionError as e:
                self.last_fetch_config_error = e
                self.last_fetch_config_error_time = time.time()
                raise e

        if self.compute_ctx:
            log_requests.debug(f'Compute session: {self.compute_ctx.session_uuid}')

        if self.worker_config.get('status') == 'active_prod':
            self.is_dev_mode = False

        if (self.is_dev_mode and self.endpoint.stop_jobs and self._has_pipeline_id()
                and (not self._is_compute_transient() or self._owns_pipeline_id)):
            stop_jobs_url = f'{await self.dev_mode_pipeline_base_url()}/source?mode=preempt&processing=sync'
            body = {'sourceType': 'NONE'}
            headers = await self._authorization_headers()
            async with self.client_session.patch(stop_jobs_url, headers=headers, json=body) as response:
                pass

        if self.is_dev_mode and self.endpoint.pop is None and self._has_pipeline_id():
            get_url = await self.dev_mode_pipeline_base_url()
            headers = await self._authorization_headers()
            async with self.client_session.get(get_url, headers=headers) as response:
                response_json = await response.json()
                pop_as_dict = response_json.get('pop')
                # an on-premise instance reports its pipeline's pop without components
                if pop_as_dict is None or pop_as_dict.get('components') is None:
                    self.endpoint.pop = None
                else:
                    self.endpoint.pop = Pop(**pop_as_dict)
            log.debug('current pop is %s', self.endpoint.pop)

        self._configure_load_balancer()

    async def session(self) -> dict | None:
        session = await self.endpoint.access_session()
        if session is None:
            return None
        session['popId'] = self.endpoint.pop_id
        if self.worker_config:
            if 'session_endpoint' in self.worker_config:
                session['baseUrl'] = self.worker_config['session_endpoint']
            elif 'base_url' in self.worker_config:
                session['baseUrl'] = self.worker_config['base_url']
            session['pipelineId'] = self.worker_config.get('pipeline_id')
        return session

    async def set_pop(self, pop: Pop):
        if not self.is_dev_mode:
            raise PopConfigurationException(self.endpoint.pop_id, 'set_pop not supported in production mode')
        if self.relay:
            return await self._set_pop_on_relayed(pop)
        self.endpoint.pop = pop
        if self.compute_ctx:
            self.compute_ctx.pop = pop.model_dump()
        if self.client_session is None:
            return {"pop": pop.model_dump()}
        if self._is_compute_transient():
            return await self._set_pop_on_compute_transient(pop)
        if self.worker_config is None:
            await self.connect()
        if self.is_dev_mode and not self._has_pipeline_id():
            return await self._ensure_pipeline_started()
        response = await self.pipeline_patch('pop', content_type='application/json',
                                             data=pop.model_dump_json())
        return response

    async def _set_pop_on_relayed(self, pop: Pop):
        """Stop the endpoint's relayed pipeline and start another with the new pop.

        A relayed pipeline's pop does not change: the instance refuses PATCH pop on it. The replacement
        holds the create lock, so a create in flight for the old pop finishes first and its pipeline is
        the one stopped. The endpoint's pop changes only once the old pipeline is stopped: a stop that
        fails, or is cancelled, raises and leaves the old pipeline and its pop as they were, so
        `disconnect()` still stops it. A create that fails puts the old pop back; the next job then
        starts a pipeline of it.
        """
        if self.client_session is None:
            self.endpoint.pop = pop
            return {"pop": pop.model_dump()}
        if self.worker_config is None:
            await self.connect()
        async with self._pipeline_create_lock:
            worker_config = self.worker_config
            assert worker_config is not None
            old_pipeline_id = worker_config.get("pipeline_id") if self._owns_pipeline_id else None
            if old_pipeline_id:
                try:
                    await self._delete_pipeline(await self.dev_mode_base_url(), old_pipeline_id)
                except aiohttp.ClientResponseError as e:
                    if e.status != 404:  # a 404 is a pipeline already gone
                        raise
                worker_config["pipeline_id"] = ""
                self._owns_pipeline_id = False
                if self.compute_ctx:
                    self.compute_ctx.pipeline_id = ""
                    self.compute_ctx.pipeline_owned = False
            previous, self.endpoint.pop = self.endpoint.pop, pop
            try:
                return await self._create_pipeline()
            except BaseException:
                self.endpoint.pop = previous
                raise

    async def _delete_pipeline(self, base_url: str, pipeline_id: str,
                               timeout: aiohttp.ClientTimeout | None = None) -> None:
        assert self.client_session is not None
        headers = await self._authorization_headers()
        async with self.client_session.delete(f'{base_url}/pipelines/{pipeline_id}', headers=headers,
                                              timeout=timeout):
            pass

    async def _set_pop_on_compute_transient(self, pop: Pop):
        assert self.compute_ctx is not None
        assert self.client_session is not None

        # The session gives the new pop a pipeline of its own, so the pipeline this
        # endpoint created for the old pop is stopped first: left running, it would keep
        # its models loaded on the session's accelerator for as long as the session lives.
        if self._owns_pipeline_id and self.worker_config is not None and self.worker_config.get("pipeline_id"):
            try:
                await self._delete_pipeline(await self.dev_mode_base_url(), self.worker_config["pipeline_id"])
            except Exception as e:
                log.warning("could not stop the pipeline of the previous pop: %s", e)
            self.worker_config["pipeline_id"] = ""
            self._owns_pipeline_id = False

        self.compute_ctx.pop = pop.model_dump()
        self.compute_ctx.pipeline_id = ""
        self.compute_ctx.pipeline_owned = False
        self.compute_ctx = await fetch_session_endpoint(
            compute_ctx=self.compute_ctx,
            client_session=self.client_session,
            permanent_session_uuid=None,
        )
        self.endpoint.eyepop_url = self.compute_ctx.session_endpoint

        pipeline_id = self.compute_ctx.pipeline_id if self.compute_ctx.pipeline_owned else ""

        if self.worker_config is None:
            self.worker_config = {
                "session_endpoint": self.compute_ctx.session_endpoint,
                "pipeline_id": pipeline_id,
                "endpoints": [],
            }
        else:
            self.worker_config["session_endpoint"] = self.compute_ctx.session_endpoint
            self.worker_config["pipeline_id"] = pipeline_id

        self._owns_pipeline_id = bool(pipeline_id)
        if not self._has_pipeline_id():
            raise ComputeSessionException(
                "Compute transient session did not return an owned pipeline",
                session_uuid=self.compute_ctx.session_uuid,
            )

        self._configure_load_balancer()
        return {
            "session_uuid": self.compute_ctx.session_uuid,
            "session_endpoint": self.compute_ctx.session_endpoint,
            "pipeline_id": self.compute_ctx.pipeline_id,
        }

    async def dev_mode_pipeline_base_url(self) -> str:
        # Was `else: pass` which made return type str | None — raise explicitly instead
        if not self.is_dev_mode:
            raise PopNotStartedException(pop_id=self.endpoint.pop_id)
        base_url = await self.dev_mode_base_url()
        if self.worker_config is None:
            raise PopNotStartedException(pop_id=self.endpoint.pop_id)
        if not self._has_pipeline_id():
            await self._ensure_pipeline_started()
        return f'{base_url}/pipelines/{self.worker_config["pipeline_id"]}'

    async def dev_mode_base_url(self) -> str:
        if self.worker_config is None:
            await self.connect()
        if self.worker_config is None:
            raise PopNotStartedException(pop_id=self.endpoint.pop_id)
        if 'session_endpoint' in self.worker_config:
            return self.worker_config['session_endpoint'].rstrip("/")
        return urljoin(self.endpoint.eyepop_url, self.worker_config['base_url']).rstrip("/")

    def _has_pipeline_id(self) -> bool:
        return self.worker_config is not None and bool(self.worker_config.get('pipeline_id'))

    def _pipeline_create_body(self) -> dict[str, Any]:
        body = {
            "pop": self.endpoint.pop.model_dump() if self.endpoint.pop else {},
            "source": {
                "sourceType": "NONE"
            },
            "idleTimeoutSeconds": 300,
            "logging": ["out_meta"],
            "videoOutput": "no_output",
        }
        if self.relay:
            # ADR-0034 (relayed ad-hoc pipelines): the instance runs the pop in the cloud
            body["relay"] = True
        return body

    async def _ensure_pipeline_started(self) -> dict[str, Any] | None:
        if self._has_pipeline_id():
            return None
        async with self._pipeline_create_lock:
            if self._has_pipeline_id():
                return None
            return await self._create_pipeline()

    async def _create_pipeline(self) -> dict[str, Any]:
        assert self.client_session is not None
        if self.worker_config is None:
            await self.connect()
        if self.worker_config is None:
            raise PopNotStartedException(pop_id=self.endpoint.pop_id)

        if self.relay and self.endpoint.pop is None:
            raise ValueError(_RELAY_NEEDS_A_POP)
        start_pipeline_url = f'{await self.dev_mode_base_url()}/pipelines'
        headers = await self._authorization_headers()

        async with self.client_session.post(
                start_pipeline_url,
                headers=headers,
                json=self._pipeline_create_body(),
        ) as response:
            response.raise_for_status()
            response_json = await response.json()

        self.worker_config['pipeline_id'] = response_json['id']
        self._owns_pipeline_id = True
        if self.compute_ctx:
            self.compute_ctx.pipeline_uuid = response_json['id']
            self.compute_ctx.pipeline_id = response_json['id']
            self.compute_ctx.pipeline_owned = True
            log.debug(f"Created pipeline with ID: {response_json['id']}")

        self._configure_load_balancer()
        return response_json

    def _configure_load_balancer(self):
        if self.worker_config is None:
            return

        if self.is_dev_mode:
            if not self._has_pipeline_id():
                self.load_balancer = EndpointLoadBalancer([])
                return
            if 'session_endpoint' in self.worker_config:
                base_url = self.worker_config['session_endpoint'].rstrip("/")
            else:
                base_url = urljoin(self.endpoint.eyepop_url, self.worker_config['base_url']).rstrip("/")
            endpoint = {'base_url': base_url, 'pipeline_id': self.worker_config['pipeline_id']}
            self.load_balancer = EndpointLoadBalancer([endpoint])
            log.debug(f"Initialized load balancer with endpoint: {endpoint}")
        else:
            if 'session_endpoint' in self.worker_config:
                base_url = self.worker_config['session_endpoint'].rstrip("/")
                endpoint = {'base_url': base_url, 'pipeline_id': self.worker_config['pipeline_id']}
                self.load_balancer = EndpointLoadBalancer([endpoint])
                log.debug(f"Initialized load balancer with endpoint: {endpoint}")
            else:
                self.load_balancer = EndpointLoadBalancer(self.worker_config['endpoints'])
                log.debug(f"Initialized load balancer with endpoints: {self.worker_config['endpoints']}")

    #
    # The worker session's pipeline routes.
    # Return types changed from _RequestContextManager to ClientResponse — these methods
    # await the request and return the response directly, not a context manager.
    #

    async def pipeline_get(self, url_path_and_query: str, accept: str | None = None,
                           timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientResponse:
        return await self._pipeline_request_with_retry('GET', url_path_and_query, accept=accept, timeout=timeout)

    async def pipeline_post(self, url_path_and_query: str, accept: str | None = None, open_data: Callable | None = None,
                            content_type: str | None = None,
                            timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientResponse:
        return await self._pipeline_request_with_retry('POST', url_path_and_query, accept=accept, open_data=open_data,
                                                       content_type=content_type, timeout=timeout)

    async def pipeline_patch(self, url_path_and_query: str, accept: str | None = None, data: Any = None,
                             content_type: str | None = None,
                             timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientResponse:
        def open_data():
            if isinstance(data, str):
                return StringIO(data)
            else:
                return data

        return await self._pipeline_request_with_retry('PATCH', url_path_and_query, accept=accept, open_data=open_data,
                                                       content_type=content_type, timeout=timeout)

    async def pipeline_delete(self, url_path_and_query: str,
                              timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientResponse:
        return await self._pipeline_request_with_retry('DELETE', url_path_and_query, timeout=timeout)

    async def _pipeline_request_with_retry(self, method: str, url_path_and_query: str, accept: str | None = None,
                                           open_data: Callable | None = None, content_type: str | None = None,
                                           timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientResponse:
        # Narrow Optional[ClientSession] for all .request() calls below
        assert self.client_session is not None
        if self.last_fetch_config_success_time is not None and self.last_fetch_config_success_time < time.time() - settings.force_refresh_config_secs:
            self.worker_config = None

        failed_attempts = 0
        retried_re_config = False
        start_time = time.time()

        while time.time() - start_time < settings.max_retry_time_secs:
            if self.worker_config is None:
                await self.connect()
            if self.is_dev_mode and not self._has_pipeline_id():
                await self._ensure_pipeline_started()

            entry = self.load_balancer.next_entry(settings.max_retry_time_secs + 1)
            log.debug(f"Load balancer entry: {entry}")
            if entry is None:
                if not retried_re_config:
                    # pipeline might have just shut down
                    log_requests.debug('no healthy endpoints, about to retry with fresh config')
                    self.worker_config = None
                    retried_re_config = True
                    continue
                else:
                    raise PopNotReachableException(self.endpoint.pop_id, self.load_balancer.get_debug_status())

            url = f'{entry.base_url}/pipelines/{entry.pipeline_id}/{url_path_and_query}'

            headers = await self._authorization_headers()
            if accept is not None:
                headers['Accept'] = accept
            if content_type is not None:
                headers['Content-Type'] = content_type
            try:
                if open_data is not None:
                    data = open_data()
                    if isinstance(data, StringIO):
                        response = await self.client_session.request(method, url, headers=headers,
                                                                     data=data.getvalue(), timeout=timeout)
                    elif isinstance(data, AsyncIterable):
                        async def data_streamer(_data: AsyncIterable):
                            async for chunk in _data:
                                yield chunk
                        response = await self.client_session.request(method, url, headers=headers, data=data_streamer(data),
                                                                     timeout=timeout)
                    else:
                        response = await self.client_session.request(method, url, headers=headers, data=data,
                                                                     timeout=timeout)
                else:
                    response = await self.client_session.request(method, url, headers=headers, timeout=timeout)

                entry.mark_success()

                return response
            except aiohttp.ClientResponseError as e:
                if e.status == 404:
                    # in load balanced configuration, we overwrite the standard 404 handler
                    entry.mark_error()
                else:
                    failed_attempts += 1
                    if e.status not in self.endpoint.retry_handlers:
                        log_requests.exception('unexpected error: %s', e)
                        raise e
                    if _final_dataset_refusal(e):
                        raise e
                    if not await self.endpoint.retry_handlers[e.status](e.status, failed_attempts):
                        log_requests.exception('unexpected error')
                        raise e
            except aiohttp.ClientConnectionError:
                entry.mark_error()
            except Exception as e:
                log_requests.exception('unexpected error')
                raise e

        raise PopNotReachableException(self.endpoint.pop_id, [])

    #
    # Recordings by mediaId, on the session's instance
    #

    async def _instance_base_url(self) -> str:
        """The instance's own root, where `/media/{mediaId}` is, not under a pipeline."""
        if self.worker_config is None:
            await self.connect()
        config: dict[str, Any] | None = self.worker_config
        if config is None:
            raise PopNotStartedException(pop_id=self.endpoint.pop_id)
        if config.get('session_endpoint') or config.get('base_url'):
            return await self.dev_mode_base_url()
        entry = self.load_balancer.next_entry(settings.max_retry_time_secs + 1)
        if entry is None:
            raise PopNotReachableException(self.endpoint.pop_id, self.load_balancer.get_debug_status())
        base_url: str = entry.base_url
        return base_url.rstrip("/")

    async def media_get(self, media_id: str, read: str, params: dict[str, Any],
                        accept: str) -> aiohttp.ClientResponse:
        if self.client_session is None:
            raise PopNotStartedException(pop_id=self.endpoint.pop_id)
        url = f'{await self._instance_base_url()}/media/{quote(media_id, safe="")}/{read}'
        failed_attempts = 0
        while True:
            headers = await self._authorization_headers()
            headers['Accept'] = accept
            log_requests.debug('before GET %s', url)
            response = await self.client_session.get(url, params=params, headers=headers, raise_for_status=False,
                                                     timeout=MEDIA_READ_TIMEOUT)
            retry_401 = self.endpoint.retry_handlers.get(401)
            if response.status == 401 and retry_401 is not None and failed_attempts == 0:
                # once more with a fresh token, as the pipeline routes do
                failed_attempts += 1
                if await retry_401(401, failed_attempts):
                    response.release()
                    continue
            return response

    #
    # Jobs
    #

    def accept(self, source: WorkerSource):
        """Refuse what the instance refuses or what cannot be sent, and warn about what has no effect.

        An upload has no source definition on an instance's routes, so it takes no outputs and no events.
        A relayed pipeline answers in prediction version 4 only, records nothing to the media cache and
        delivers outputs with the cloud's rules (webhooks, the four events the cloud delivers). An upload
        that asks for a motion member, which a session's upload routes do not take, is
        warned about, and its motion members are not checked.
        A source's `dataset` is checked as check_dataset checks it; the instance refuses what it cannot honour,
        raised as DatasetRecordingException for a dataset code (`dataset_not_configured` where it keeps no
        dataset recordings).

        Warned here, when the job is submitted, so that the warning names the caller's line and is given
        once per call, not from the job's task on each attempt.
        """
        check_dataset(source.dataset, asset=source.asset_uuid is not None,
                      media_cache_seconds=source.media_cache_seconds)
        if source.group or not source.uploads:
            # A single upload takes none of the motion members and is warned about below
            check_motion_only(source)
        if source.uploads and (source.outputs or source.events is not None):
            raise ValueError('outputs and events are not taken for an upload on an instance session: its upload '
                             'route has no source definition. Set them on a url or an asset source '
                             '(load_from, load_from_group, load_asset), or use pipeline mode')
        if source.events is not None:
            check_caller_events(source.events, source.still())
        if source.outputs:
            check_outputs(source.outputs, cloud=self.relay)
        if self.relay:
            if self.endpoint.pop is None:
                raise ValueError(_RELAY_NEEDS_A_POP)
            if source.version is None:
                source.version = PredictionVersion.V4
            elif source.version != PredictionVersion.V4:
                raise ValueError(f'a relayed pipeline answers in prediction version 4 only, not {int(source.version)}')
            if source.media_cache_seconds is not None:
                raise ValueError('media_cache_seconds is not taken on a relayed pipeline: it records nothing to the '
                                 'media cache')
        if source.uploads and (source.record_motion_only is not None or source.motion_pre_roll is not None
                               or source.motion_post_roll is not None):
            warnings.warn('record_motion_only, motion_pre_roll and motion_post_roll are '
                          'not taken by a session for an upload, and have no effect; they apply to a url or an '
                          'asset', UserWarning, stacklevel=4)

    async def run(self, job: WorkerJob):
        source = job.source
        self._running.add(job)
        try:
            if source.uploads:
                await self._run_upload(job, source)
            elif source.asset_uuid is not None:
                await self._run_patch(job, _asset_body(source))
            else:
                await self._run_patch(job, _url_body(source))
        except aiohttp.ClientResponseError as e:
            refusal = dataset_refusal(e.status, e.message) if source.dataset is not None else None
            if refusal is not None:
                raise refusal from e
            raise
        finally:
            self._running.discard(job)

    async def _run_patch(self, job: WorkerJob, body: dict[str, Any]):
        job.set_response(await self.pipeline_patch('source?mode=queue&processing=sync',
                                                   accept='application/jsonl',
                                                   data=json.dumps(body),
                                                   content_type='application/json',
                                                   timeout=aiohttp.ClientTimeout(total=None, sock_read=600)))
        await _read_response(job)

    async def _run_upload(self, job: WorkerJob, source: WorkerSource):
        """Uploads one or more media items as a single source.

        A single item is posted as a raw body (or multipart when
        params/roi/fps are present, or full-duplex for video). Two or more items are
        posted together as one multipart request with an ordered 'file' part each -
        an image group (server SOURCE_GROUP): one inference unit, one prediction
        stream, member order preserved.
        """
        uploads = source.uploads
        query_params: dict[str, Any] = {
            "mode": "queue",
        }
        if source.video_mode is not None:
            query_params['videoMode'] = source.video_mode.value
        if source.is_live is not None:
            query_params["isLive"] = source.is_live
        if source.is_live and source.paced:
            # a live upload is not paced unless it says so; an older instance ignores it and paces
            # every live upload
            query_params["paced"] = True
        query_params['version'] = source.version_or_default()
        if source.motion_detect is not None:
            query_params.update(source.motion_detect.model_dump(exclude_none=True))
        if source.media_cache_seconds is not None:
            query_params['mediaCacheSeconds'] = source.media_cache_seconds
        if source.media_cache_reencode is not None:
            query_params['mediaCacheReencode'] = source.media_cache_reencode
        if source.recording_quality is not None:
            query_params['recordingQuality'] = source.recording_quality.value

        # A single item with no extra parts can stream its raw body; anything
        # else (extra parts, or a multi-item image group) is sent as multipart.
        single_source = uploads[0] if len(uploads) == 1 else None
        no_extra_parts = (source.component_params is None and source.roi is None
                          and source.fps is None and source.camera is None
                          and source.target_resolution is None and source.dataset is None)
        # Full duplex is only used for a single video upload; an image group is
        # always posted as one sync multipart request.
        needs_full_duplex = (
            single_source is not None
            and single_source.mime_type is not None
            and single_source.mime_type.startswith("video/")
        )
        timeout = aiohttp.ClientTimeout(total=None, sock_read=600)

        def open_mp_writer():
            return _multipart(source)

        if needs_full_duplex:
            response = await self.pipeline_post('prepareSource?timeout=600s', accept='application/jsonl',
                                                timeout=timeout)
            job.set_response(response)
            # Read first event to get the prepared source id and then use
            # two HTTP connections to simulate ful duplex HTTP.
            source_id = None
            line = await response.content.readline()
            if line:
                json_response = json.loads(line)
                event = json_response.get('event', None)
                if event is not None:
                    if event.get('type', None) == 'prepared':
                        source_id = event.get('source_id', None)
            if source_id is None:
                raise ValueError("did not get a prepared sourceId to simulate full duplex")
            query_params['processing'] = 'async'
            query_params['sourceId'] = source_id
            upload_url = f'source?{urlencode(query_params)}'
            if single_source is not None and no_extra_parts:
                upload_coro = self.pipeline_post(upload_url, accept='application/jsonl',
                                                 open_data=single_source.open_stream,
                                                 content_type=single_source.mime_type, timeout=timeout)
            else:
                upload_coro = self.pipeline_post(upload_url, accept='application/jsonl',
                                                 open_data=open_mp_writer, timeout=timeout)
            await asyncio.gather(upload_coro, _read_response(job))
        else:
            query_params['processing'] = 'sync'
            upload_url = f'source?{urlencode(query_params)}'
            if single_source is not None and no_extra_parts:
                job.set_response(await self.pipeline_post(upload_url, accept='application/jsonl',
                                                          open_data=single_source.open_stream,
                                                          content_type=single_source.mime_type, timeout=timeout))
            else:
                job.set_response(await self.pipeline_post(upload_url, accept='application/jsonl',
                                                          open_data=open_mp_writer, timeout=timeout))
            await _read_response(job)


async def _read_response(job: WorkerJob) -> bool:
    got_results = False
    response = job._response
    if response is not None:
        try:
            job.callback.first_result(job)
            async for line in _iter_lines(response.content):
                # TODO aiohttp should do do this internally
                for trace in response._traces:
                    await trace.send_response_chunk_received(
                        response.method, response.url, line
                    )
                if not got_results:
                    got_results = True
                prediction = json.loads(line)
                # the recording's mediaId and the pipeline's warnings, as they arrive
                job.note_event(prediction)
                await job.push_message(prediction)
        finally:
            response.close()
    return got_results


def _multipart(source: WorkerSource) -> aiohttp.MultipartWriter:
    mp_writer = aiohttp.MultipartWriter('form-data')
    if source.component_params is not None:
        component_params_part = mp_writer.append_json(
            TypeAdapter(list[ComponentParams]).dump_python(source.component_params))
        component_params_part.set_content_disposition(
            'form-data', name='params', filename='blob')
    if source.roi is not None:
        roi_part = mp_writer.append_json(source.roi.model_dump(exclude_none=True))
        roi_part.set_content_disposition('form-data', name='roi', filename='blob')
    if source.fps is not None:
        fps_part = mp_writer.append_json(source.fps)
        fps_part.set_content_disposition('form-data', name='fps', filename='blob')
    if source.camera is not None:
        camera_part = mp_writer.append_json(source.camera.model_dump(exclude_none=True))
        camera_part.set_content_disposition('form-data', name='camera', filename='blob')
    if source.target_resolution is not None:
        target_part = mp_writer.append_json(source.target_resolution.model_dump())
        target_part.set_content_disposition('form-data', name='targetResolution', filename='blob')
    if source.dataset is not None:
        dataset_part = mp_writer.append_json(source.dataset.wire())
        dataset_part.set_content_disposition('form-data', name='dataset', filename='blob')

    for upload in source.uploads:
        file_part = _file_part(mp_writer, upload)
        file_part.set_content_disposition('form-data', name='file', filename='blob')
    return mp_writer


def _file_part(mp_writer: aiohttp.MultipartWriter, upload: _UploadSource):
    if upload.mime_type is not None:
        return mp_writer.append(upload.open_stream(), {'Content-Type': upload.mime_type})
    return mp_writer.append(upload.open_stream())


def _url_body(source: WorkerSource) -> dict[str, Any]:
    """A single URL is a normal `URL` source; two or more form one `GROUP` source, member order preserved."""
    if not source.urls:
        raise ValueError("load_from requires at least one url")
    if len(source.urls) == 1:
        # Single URL: unchanged body (field order preserved for compatibility).
        body: dict[str, Any] = {
            "sourceType": "URL",
            "url": source.urls[0],
            "version": source.version_or_default(),
        }
        if source.motion_detect is not None:
            body.update(source.motion_detect.model_dump(exclude_none=True))
        if source.component_params is not None:
            body['params'] = TypeAdapter(list[ComponentParams]).dump_python(source.component_params)
        if source.roi is not None:
            body['roi'] = source.roi.model_dump(exclude_none=True)
        if source.fps is not None:
            body['fps'] = source.fps
        if source.target_resolution is not None:
            body['targetResolution'] = source.target_resolution.model_dump()
        if source.camera is not None:
            body['camera'] = source.camera.model_dump(exclude_none=True)
        if source.capture is not None:
            body['capture'] = source.capture.model_dump(exclude_none=True)
        if source.media_cache_seconds is not None:
            body['mediaCacheSeconds'] = source.media_cache_seconds
        if source.media_cache_reencode is not None:
            body['mediaCacheReencode'] = source.media_cache_reencode
        if source.recording_quality is not None:
            body['recordingQuality'] = source.recording_quality.value
        body.update(motion_only_members(source))
        if source.dataset is not None:
            body['dataset'] = source.dataset.wire()
        if source.rtsp_force_non_compliant_url is not None:
            body['rtspForceNonCompliantUrl'] = source.rtsp_force_non_compliant_url
        _add_outputs(body, source)
        return body
    # Two or more URLs: one image group (no video/motion/fps).
    body = {
        "sourceType": "GROUP",
        "sources": [{"sourceType": "URL", "url": location} for location in source.urls],
        "version": source.version_or_default(),
    }
    if source.component_params is not None:
        body['params'] = TypeAdapter(list[ComponentParams]).dump_python(source.component_params)
    if source.roi is not None:
        body['roi'] = source.roi.model_dump(exclude_none=True)
    if source.camera is not None:
        body['camera'] = source.camera.model_dump(exclude_none=True)
    if source.target_resolution is not None:
        body['targetResolution'] = source.target_resolution.model_dump()
    if source.media_cache_seconds is not None:
        body['mediaCacheSeconds'] = source.media_cache_seconds
    if source.media_cache_reencode is not None:
        body['mediaCacheReencode'] = source.media_cache_reencode
    if source.recording_quality is not None:
        body['recordingQuality'] = source.recording_quality.value
    if source.dataset is not None:
        body['dataset'] = source.dataset.wire()
    _add_outputs(body, source)
    return body


def _asset_body(source: WorkerSource) -> dict[str, Any]:
    body: dict[str, Any] = {
        "sourceType": "ASSET_UUID",
        "assetUuid": source.asset_uuid,
        "version": source.version_or_default(),
    }
    if source.motion_detect is not None:
        body.update(source.motion_detect.model_dump())
    if source.roi is not None:
        body['roi'] = source.roi.model_dump(exclude_none=True)
    if source.component_params is not None:
        body['params'] = TypeAdapter(list[ComponentParams]).dump_python(source.component_params)
    if source.camera is not None:
        body['camera'] = source.camera.model_dump(exclude_none=True)
    if source.target_resolution is not None:
        body['targetResolution'] = source.target_resolution.model_dump()
    if source.media_cache_seconds is not None:
        body['mediaCacheSeconds'] = source.media_cache_seconds
    if source.media_cache_reencode is not None:
        body['mediaCacheReencode'] = source.media_cache_reencode
    if source.recording_quality is not None:
        body['recordingQuality'] = source.recording_quality.value
    body.update(motion_only_members(source))
    if source.dataset is not None:
        body['dataset'] = source.dataset.wire()
    _add_outputs(body, source)
    return body


def _final_dataset_refusal(e: aiohttp.ClientResponseError) -> bool:
    """Whether the instance refused a source's dataset in a way that asking again does not change.

    A 4xx, or a 503 that says `dataset_refused` or `dataset_not_configured`. `dataset_unavailable` is the
    Dataset API or the history database not answering, worth retrying, so its 503 is asked again as any 503.
    """
    refusal = dataset_refusal(e.status, e.message)
    if refusal is None or refusal.code == 'dataset_unavailable':
        return False
    return 400 <= e.status < 500 or e.status == 503


def _add_outputs(body: dict[str, Any], source: WorkerSource) -> None:
    """A source definition's outputs and the caller's events, top-level beside its params."""
    if source.outputs:
        body['outputs'] = [output.wire() for output in source.outputs]
    if source.events is not None:
        body['events'] = list(source.events)


_RELAY_NEEDS_A_POP = ('a relayed pipeline needs a pop for the cloud to run: pass pop= to the endpoint or call '
                      'set_pop() before a job')
