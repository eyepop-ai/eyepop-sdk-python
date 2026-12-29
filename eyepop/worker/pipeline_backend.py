"""Runs a WorkerEndpoint's jobs on the pipeline API's sockets (SDK-24).

The socket protocol: one
socket runs its own pipeline and takes commands, `setPop` and `setSource`
among them, and streams every source's predictions back under the source's id.
"""
import asyncio
import ipaddress
import json
import logging
import math
import os
import random
import struct
import time
import warnings
from collections.abc import AsyncIterable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, BinaryIO
from urllib.parse import quote, urljoin, urlsplit

import aiohttp
from pydantic import TypeAdapter

from eyepop.compute.api import refresh_compute_token
from eyepop.exceptions import (
    PipelineCommandException,
    PipelineOverloadedException,
    PipelineSocketClosedException,
    PipelineSourceException,
    PopConfigurationException,
    command_exception,
)
from eyepop.settings import settings
from eyepop.worker.dataset import check_dataset, check_motion_only, motion_only_members
from eyepop.worker.media import MEDIA_READ_TIMEOUT
from eyepop.worker.outputs import check_caller_events, check_outputs
from eyepop.worker.worker_backend import WorkerBackend
from eyepop.worker.worker_jobs import WorkerJob, WorkerSource, _UploadSource
from eyepop.worker.worker_types import ComponentParams, Pop

if TYPE_CHECKING:
    from eyepop.worker.worker_endpoint import WorkerEndpoint

log = logging.getLogger('eyepop')
log_requests = logging.getLogger('eyepop.requests')

PIPELINE_PATH = '/api/v1/pipeline'
# Where a recording is read by its mediaId.
MEDIA_PATH = '/api/v1/media'
SUBPROTOCOL = 'eyepop.v1'
# A socket may have this many open sources; one more is answered queue_full.
MAX_OPEN_SOURCES = 256

_CHUNK = 0x01
_COMBINED = 0x02
_CHUNK_BYTES = 64 * 1024
_REFRESH_BEFORE_EXPIRY_SECS = 60.0
# The closes after which the backend opens a new socket at once; after any
# other close it opens one when the next job or set_pop needs it.
_RECONNECT_AT_ONCE = {(1008, 'credential_expired'), (1011, 'overloaded'), (1001, 'shutting_down')}
# The longest wait before such a reconnect, when one close follows another with no source played between.
_MAX_RECONNECT_DELAY_SECS = 30.0
# After the pipeline API refused another socket, the endpoint tries again only this much later.
_EXTRA_SOCKET_RETRY_SECS = 10.0
# The upgrade answers that mean no capacity yet, and are waited through.
_AT_CAPACITY = (429, 503)
# Without Retry-After the wait doubles from a second and stops growing here; each wait is jittered down by up to half.
_MAX_BACKOFF_SECS = 10.0
# A Retry-After that repeats grows by this factor per refusal, up to the larger of _MAX_BACKOFF_SECS and the
# Retry-After itself, and gets up to this fraction more on top, so waiting sockets do not retry in step.
_RETRY_AFTER_GROWTH = 1.5
_RETRY_AFTER_JITTER = 0.5
# The refusals counted for the growth, so that the power cannot overflow.
_MAX_COUNTED_REFUSALS = 16
# The upgrade's clock and sleep, so that a test need not wait minutes.
_sleep = asyncio.sleep
_monotonic = time.monotonic


class _WaitCancelled(Exception):
    """The job that waited for a socket was cancelled."""


class _UploadEnded(Exception):
    pass


class _Upload:
    """A chunked upload's credit, granted by the server's `send` and `credit`."""

    def __init__(self):
        self.credit = 0
        self.granted = asyncio.Event()
        self.ended = False
        # Whether the server sent its `send`: from then on it is the socket's sending upload.
        self.sending = False
        # Whether its `uploaded` went out.
        self.uploaded = False

    def grant(self, n: int):
        self.sending = True
        self.credit += n
        self.granted.set()

    def end(self):
        self.ended = True
        self.granted.set()

    async def sent(self):
        """Wait for the server's `send`, before a byte of the upload is read; raise _UploadEnded if the source ended.

        A source the pipeline API refuses never gets one, so a caller's stream is not read
        into a refused source and can go again (the realTime and paced fallbacks).
        """
        while not self.sending and not self.ended:
            self.granted.clear()
            await self.granted.wait()
        if self.ended:
            raise _UploadEnded()

    async def take(self, most: int) -> int:
        while self.credit <= 0 and not self.ended:
            self.granted.clear()
            await self.granted.wait()
        if self.ended:
            raise _UploadEnded()
        n = min(most, self.credit)
        self.credit -= n
        return n


_CANCELLED = object()


@dataclass
class _Source:
    """A job's source on one socket: the messages for its id, and its chunked uploads by member."""
    id: str
    inbox: asyncio.Queue = field(default_factory=asyncio.Queue)
    uploads: dict[int | None, _Upload] = field(default_factory=dict)
    # The socket's ended count when the setSource went out.
    ended_before: int = 0
    # Whether its setSource said realTime.
    real_time: bool = False
    # Whether its setSource said paced.
    paced: bool = False

    def close(self, error: BaseException):
        for upload in self.uploads.values():
            upload.end()
        self.inbox.put_nowait(error)


class _Socket:
    """One upgraded socket: its open sources and commands by id, and the task that reads it."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse, wake: Callable[[], None]):
        self.ws = ws
        self._wake = wake
        self.sources: dict[str, _Source] = {}
        self.commands: dict[str, asyncio.Future] = {}
        self.closed = asyncio.Event()
        self.reader: asyncio.Task | None = None
        self.write_lock = asyncio.Lock()
        # The ids of sources sent on this socket that have neither ended nor been refused, as the
        # pipeline API counts them, cancelled ones included.
        self.held: set[str] = set()
        # The held sources that are live. A live source never ends, so nothing queued behind it plays.
        self.lives: set[str] = set()
        # The held sources the pipeline API took: only these end, so only these make room.
        self.accepted: set[str] = set()
        # The ends on this socket so far.
        self.ended = 0
        # How many sources the socket had taken when it last refused queue_full: while as many are
        # held, the next send waits. None once none is held.
        self.cap: int | None = None

    def freed(self, ended: bool = True):
        """A source ended or was refused, or the socket closed."""
        if ended:
            self.ended += 1
        if not self.held:
            self.cap = None
        self._wake()

    @property
    def has_room(self) -> bool:
        return self.cap is None or len(self.held) < self.cap

    @property
    def open(self) -> bool:
        return not self.closed.is_set() and not self.ws.closed

    async def send_json(self, message: dict[str, Any]):
        async with self.write_lock:
            await self.ws.send_str(json.dumps(message))

    async def send_bytes(self, data: bytes):
        async with self.write_lock:
            await self.ws.send_bytes(data)


def _note_milli_compute_units(job: WorkerJob, message: dict[str, Any]):
    """Keep a usage's or an end's milliComputeUnits on the job: each carries the source's total so far."""
    value = message.get('milliComputeUnits')
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        job.milli_compute_units = value


class PipelineBackend(WorkerBackend):
    """Runs jobs on up to `pipeline_sockets` sockets to the pipeline API; connect() opens the first.

    A socket's pipeline plays its sources one after another, so a batch on one
    socket leaves the GPU mostly idle. While every open socket has a source and
    fewer than `pipeline_sockets` are open, the next job opens another; each job
    goes on the socket with the fewest open sources. Jobs go out in the order
    they were submitted, each as one source queued behind the ones before it
    on its socket. A source the pipeline API refuses queue_full,
    because the socket holds as many sources or as many image bytes as it
    takes, goes again once another source on the socket ended, so it may go
    after jobs submitted later. While the socket is full every send waits, and
    each end lets one go.
    """

    def __init__(self, endpoint: 'WorkerEndpoint'):
        self.endpoint = endpoint
        self.pipeline_api_url: str | None = None
        self._sockets: list[_Socket] = []
        self._send_lock = asyncio.Lock()
        self._connect_lock = asyncio.Lock()
        self._reconnecting: asyncio.Task | None = None
        self._disconnecting = False
        self._stopped = asyncio.Event()
        # When and how the last wait for capacity gave up. A send that was already queued behind it fails at once
        # with the same error instead of starting a wait of its own, so a queue of any length fails at once; a send
        # submitted after the give-up waits afresh: capacity may be back, and only a try can tell.
        self._gave_up: tuple[float, PipelineOverloadedException] | None = None
        # Set by a job's cancel, for the job whose wait for capacity it ends.
        self._cancel_events: dict[WorkerJob, asyncio.Event] = {}
        self._token: str | None = None
        self._token_expires = 0.0
        self._next_id = 0
        self._warned: set[str] = set()
        self._no_extra_socket_until = 0.0
        self._room = asyncio.Event()
        self._open: dict[WorkerJob, tuple[_Socket, _Source]] = {}
        # The uploaded answers to a late send, kept until written.
        self._late_uploaded: set[asyncio.Task] = set()
        # Reconnects at once since a source last played.
        self._reconnects = 0
        # Set once the pipeline API refused realTime as a member it does not know: it predates
        # eyepop-pipeline#480, and live uploads go without it from then on.
        self._no_real_time = False
        # Set once the pipeline API refused paced as a member it does not know: it predates eyepop-instance#856
        # and paces every live upload itself, so paced ones go without it from then on.
        self._no_paced = False

    def _wake(self):
        """Have the send waiting for room look again."""
        self._room.set()
        self._room = asyncio.Event()

    # Connection

    async def connect(self):
        self._disconnecting = False
        self._stopped = asyncio.Event()
        self._gave_up = None
        async with self._send_lock:
            await self._ensure_socket()

    async def disconnect(self, timeout: float | None = None):
        self._disconnecting = True
        self._stopped.set()
        self._gave_up = None
        tasks = list(self.endpoint.tasks)
        try:
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            # Also when the endpoint's disconnect timeout cancels the wait for
            # a job that runs on, a live one: closing the socket ends it.
            if self._reconnecting is not None:
                self._reconnecting.cancel()
                await asyncio.gather(self._reconnecting, return_exceptions=True)
                self._reconnecting = None
            sockets, self._sockets = self._sockets, []
            for socket in sockets:
                await socket.ws.close()
                if socket.reader is not None:
                    await asyncio.gather(socket.reader, return_exceptions=True)

    async def session(self) -> dict | None:
        return {'pipeline_api_url': self.pipeline_api_url}

    def _open_sockets(self) -> list[_Socket]:
        return [socket for socket in self._sockets if socket.open]

    async def _ensure_socket(self) -> _Socket:
        """An open socket, or a new one with the last pop set on it. The caller holds the send lock."""
        async with self._connect_lock:
            sockets = self._open_sockets()
            return sockets[0] if sockets else await self._open_socket(patient=True)

    async def _socket_for_job(self, job: WorkerJob, submitted: float) -> _Socket:
        """The socket for the next job. The caller holds the send lock.

        A live job goes on a socket of its own, an idle one or a new one, which
        `pipeline_sockets` does not count. Any other job skips the sockets with a live
        source: a new one while every other socket has a source and fewer than
        `pipeline_sockets` are open, else the one with room and the fewest sources.
        `submitted` is when the job's send was submitted, for a wait that gave up.
        """
        async with self._connect_lock:
            if job.source.live():
                idle = next((socket for socket in self._open_sockets() if not socket.held), None)
                return idle or await self._open_socket(patient=True, sending=(submitted, job))
            sockets = [socket for socket in self._open_sockets() if not socket.lives]
            if not sockets:
                return await self._open_socket(patient=True, sending=(submitted, job))
            if (len(sockets) < settings.pipeline_sockets and all(socket.held for socket in sockets)
                    and time.monotonic() >= self._no_extra_socket_until):
                try:
                    return await self._open_socket(patient=False)
                except (aiohttp.ClientError, PipelineSocketClosedException, PopConfigurationException) as e:
                    # The open sockets take the job, and the jobs after it until the wait is over, so
                    # a full pipeline API is not asked for a socket once per job.
                    self._no_extra_socket_until = time.monotonic() + _EXTRA_SOCKET_RETRY_SECS
                    log_requests.info('could not open another pipeline API socket: %s', e)
            return min(sockets, key=lambda socket: (not socket.has_room, len(socket.held)))

    async def _open_socket(self, patient: bool, sending: tuple[float, WorkerJob] | None = None) -> _Socket:
        """A new socket with the last pop set on it; `patient` waits through 503 and 429, up to `pipeline_wait_timeout`.

        `sending` is when the send that needs the socket was submitted, and its job.
        """
        if self.endpoint.client_session is None:
            raise PipelineSocketClosedException(None, 'the endpoint is not connected')
        url = await self._socket_url()
        ws = await self._upgrade(url, patient, sending)
        socket = _Socket(ws, self._wake)
        socket.reader = asyncio.create_task(self._read(socket))
        self._sockets.append(socket)
        if self.endpoint.pop is not None:
            try:
                await self._set_pop_on(socket, self.endpoint.pop)
            except PopConfigurationException:
                # A socket whose pipeline does not run the pop runs no job.
                self._sockets.remove(socket)
                await socket.ws.close()
                raise
        return socket

    async def _http_url(self) -> str:
        """The pipeline API's http(s) base, which the socket's url is made from."""
        if self.pipeline_api_url is None:
            if self.endpoint.pipeline_api_url:
                base = self.endpoint.pipeline_api_url
            elif self.endpoint.is_local_mode:
                base = self.endpoint.eyepop_url
            else:
                base = urljoin(self.endpoint.eyepop_url, await self._configured_pipeline_api_url())
            self.pipeline_api_url = _checked_url(base)
        return self.pipeline_api_url

    async def _socket_url(self) -> str:
        return 'ws' + (await self._http_url()).removeprefix('http') + PIPELINE_PATH

    async def media_get(self, media_id: str, read: str, params: dict[str, Any],
                        accept: str) -> aiohttp.ClientResponse:
        """A read on the pipeline API's `/api/v1/media/{mediaId}`, with the token the socket sends."""
        client_session = self.endpoint.client_session
        if client_session is None:
            raise PipelineSocketClosedException(None, 'the endpoint is not connected')
        url = f'{await self._http_url()}{MEDIA_PATH}/{quote(media_id, safe="")}/{read}'
        force = False
        while True:
            token = await self._pipeline_token(force=force)
            headers = {'Accept': accept}
            if token is not None:
                headers['Authorization'] = f'Bearer {token}'
            log_requests.debug('before GET %s', url)
            response = await client_session.get(url, params=params, headers=headers, raise_for_status=False,
                                                timeout=MEDIA_READ_TIMEOUT)
            if (response.status == 401 and not force and self.endpoint.provided_access_token is None
                    and self._token is not None):
                # an exchanged token the pipeline API no longer takes: exchange the API key once more
                response.release()
                force = True
                continue
            return response

    async def _configured_pipeline_api_url(self) -> str:
        client_session = self.endpoint.client_session
        assert client_session is not None
        config_url = f'{self.endpoint.eyepop_url.rstrip("/")}/v1/configs'
        compute_ctx = self.endpoint.compute_ctx
        if compute_ctx is not None and compute_ctx.account_uuid:
            config_url = f'{config_url}?account_uuid={compute_ctx.account_uuid}'
        headers = {}
        token = await self._pipeline_token()
        if token is not None:
            headers['Authorization'] = f'Bearer {token}'
        async with client_session.get(config_url, headers=headers) as response:
            config = await response.json()
        url = config.get('pipeline_api_url') if isinstance(config, dict) else None
        if not url:
            raise PopConfigurationException(
                'transient', f'{config_url} has no pipeline_api_url: this compute API serves no pipeline API')
        return url

    async def _pipeline_token(self, force: bool = False) -> str | None:
        """The user access token the socket sends; an API key is exchanged at the compute API and never sent."""
        endpoint = self.endpoint
        if endpoint.provided_access_token is not None:
            return endpoint.provided_access_token
        if endpoint.compute_ctx is None or not endpoint.compute_ctx.api_key:
            return None
        if force or self._token is None or self._token_expires - time.monotonic() < _REFRESH_BEFORE_EXPIRY_SECS:
            assert endpoint.client_session is not None
            endpoint.compute_ctx = await refresh_compute_token(endpoint.compute_ctx, endpoint.client_session)
            self._token = endpoint.compute_ctx.m2m_access_token
            self._token_expires = time.monotonic() + float(endpoint.compute_ctx.access_token_expires_in or 0)
        return self._token

    async def _upgrade(self, url: str, patient: bool = True,
                       sending: tuple[float, WorkerJob] | None = None) -> aiohttp.ClientWebSocketResponse:
        """Open the socket, and exchange the API key again after a 401.

        A 503 or 429 means no capacity yet. When `patient` it is waited through, `Retry-After` seconds (else a
        backoff, see `_refusal_wait`), until `pipeline_wait_timeout` or until the next wait would pass it, then
        PipelineOverloadedException. A wait that gave up fails the sends already queued behind it at once; one submitted later waits afresh. Any other
        refusal raises, and so does a disconnect, which also ends a wait.
        """
        client_session = self.endpoint.client_session
        assert client_session is not None
        submitted, job = sending if sending is not None else (_monotonic(), None)
        if patient and self._gave_up is not None and submitted < self._gave_up[0]:
            earlier = self._gave_up[1]
            # The give-up's own error and wait (0 when it did not wait), not the time since it.
            raise PipelineOverloadedException(
                earlier.message, waited_secs=earlier.waited_secs) from (earlier.__cause__ or earlier)
        started = _monotonic()
        deadline = started + settings.pipeline_wait_timeout
        force = False
        exchanged = False
        refusals = 0
        while True:
            if self._disconnecting:
                raise PipelineSocketClosedException(None, 'the endpoint is disconnecting')
            if job is not None and job.cancelled:
                raise _WaitCancelled()
            # Only the try after a 401 exchanges the API key again, not each one after it.
            token = await self._pipeline_token(force=force)
            force = False
            headers = {'Authorization': f'Bearer {token}'} if token is not None else {}
            try:
                log_requests.debug('before upgrade %s', url)
                ws = await client_session.ws_connect(
                    url,
                    protocols=(SUBPROTOCOL,),
                    headers=headers,
                    heartbeat=settings.pipeline_heartbeat_secs,
                    max_msg_size=0,
                )
                # Capacity came back: what an earlier wait gave up on is no longer true.
                self._gave_up = None
                return ws
            except aiohttp.ClientResponseError as e:
                if (e.status == 401 and not exchanged and self.endpoint.provided_access_token is None
                        and self._token is not None):
                    log_requests.debug('the pipeline API answered 401, exchanging the API key again')
                    exchanged = force = True
                    continue
                if not patient or e.status not in _AT_CAPACITY:
                    raise
                waited = _monotonic() - started
                left = deadline - _monotonic()
                wait = _refusal_wait(e.headers, refusals)
                if wait > left:
                    # Not a try before the server said it is ready, and not a sleep to the end of the limit.
                    limit = settings.pipeline_wait_timeout
                    if waited < 0.5:
                        message = (f'the pipeline API is at capacity (HTTP {e.status}) and pipeline_wait_timeout '
                                   f'({limit:g} s) leaves no time to wait for it')
                    else:
                        message = (f'the pipeline API stayed at capacity for {waited:.0f} seconds (HTTP {e.status}); '
                                   f'the wait is limited by pipeline_wait_timeout ({limit:g} s)')
                    refused = PipelineOverloadedException(message, waited_secs=waited)
                    self._gave_up = (_monotonic(), refused)
                    raise refused from e
                if refusals == 0:
                    # Warning, not info: eyepop.requests shows nothing below it unless the level is DEBUG, and
                    # a call that used to fail at once now waits.
                    log_requests.warning(
                        'the pipeline API answered %d (Retry-After %s), it has no capacity: waiting up to %.0f s for it',
                        e.status, (e.headers or {}).get('Retry-After', 'none'), left)
                log_requests.debug('the pipeline API answered %d, retrying in %.1f s (%.0f s left)',
                                   e.status, wait, left)
                refusals += 1
                await self._wait(wait, self._cancel_events.get(job) if job is not None else None)

    async def _wait(self, seconds: float, cancelled: asyncio.Event | None = None):
        """Sleep, or return early when the endpoint disconnects or the job that waits is cancelled."""
        sleeper = asyncio.ensure_future(_sleep(seconds))
        stopper = asyncio.ensure_future(self._stopped.wait())
        tasks = [sleeper, stopper]
        if cancelled is not None:
            tasks.append(asyncio.ensure_future(cancelled.wait()))
        try:
            await asyncio.wait(set(tasks), return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _read(self, socket: _Socket):
        code: int | None = None
        reason = ''
        try:
            while True:
                message = await socket.ws.receive()
                if message.type == aiohttp.WSMsgType.TEXT:
                    try:
                        self._dispatch(socket, json.loads(message.data))
                    except (ValueError, TypeError, KeyError) as e:
                        log.warning('unreadable message from the pipeline API: %s', e)
                elif message.type == aiohttp.WSMsgType.CLOSE:
                    code, reason = message.data, message.extra or ''
                    break
                elif message.type in (aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
        finally:
            if code is None:
                code = socket.ws.close_code
            self._closed(socket, code, reason)

    def _closed(self, socket: _Socket, code: int | None, reason: str):
        socket.closed.set()
        socket.freed()
        if socket in self._sockets:
            self._sockets.remove(socket)
        error = PipelineSocketClosedException(code, reason)
        for source in socket.sources.values():
            source.close(error)
        for answer in socket.commands.values():
            if not answer.done():
                answer.set_exception(error)
        if self._disconnecting:
            return
        log_requests.debug('the pipeline API closed the socket: %s %s', code, reason)
        if (code, reason) in _RECONNECT_AT_ONCE:
            if reason == 'credential_expired':
                self._token = None
            # Only the close that leaves none open reopens one; the others have sockets to run on.
            if not self._open_sockets():
                self._reconnecting = asyncio.create_task(self._reconnect_at_once())

    async def _reconnect_at_once(self):
        # The first reconnect is at once. Should the new socket be closed the
        # same way before a source plays on it, each next one waits twice as
        # long, so a pipeline API that keeps closing is not reconnected to in a loop.
        delay = 0.0 if self._reconnects == 0 else min(2.0 ** (self._reconnects - 1), _MAX_RECONNECT_DELAY_SECS)
        self._reconnects += 1
        # The reconnect is a try of its own, not a send queued behind a wait that gave up.
        self._gave_up = None
        try:
            if delay > 0:
                log_requests.info('reopening the pipeline API socket in %.0f s', delay)
                await asyncio.sleep(delay)
            async with self._send_lock:
                await self._ensure_socket()
        except Exception as e:
            # The next job or set_pop tries again and reports what fails.
            log_requests.info('could not reopen the pipeline API socket: %s', e)

    def _dispatch(self, socket: _Socket, message: dict[str, Any]):
        type_, id_ = message.get('type'), message.get('id')
        source = socket.sources.get(id_) if isinstance(id_, str) else None
        refused = (type_ == 'error' and id_ in socket.held and id_ not in socket.accepted
                   and message.get('error') != 'unknown_command')
        if type_ == 'end' or refused:
            # Also the end of a source its job already let go, a cancelled one: it frees room all the same.
            # A refused source never ends, so the refusal frees it. An error for a source the pipeline took
            # answers a later command, a stopSource or an uploaded, and frees nothing. unknown_command answers
            # a stopSource on a pipeline API from before it, for a source still open.
            socket.held.discard(id_)
            socket.accepted.discard(id_)
            socket.lives.discard(id_)
            socket.freed(ended=type_ == 'end')
        elif type_ == 'result' and id_ in socket.held:
            socket.accepted.add(id_)
        if type_ in ('send', 'credit'):
            member = message.get('member')
            upload = source.uploads.get(member) if source is not None else None
            if upload is not None:
                upload.grant(int(message['credit'] if type_ == 'send' else message['bytes']))
            elif type_ == 'send' and source is None and isinstance(id_, str):
                # The send of an upload whose job let go of its source, cancelled or ended, before its
                # turn came: no byte of it is coming, so it leaves the upload line at once.
                task = asyncio.create_task(_finish_upload(socket, id_, member))
                self._late_uploaded.add(task)
                task.add_done_callback(self._late_uploaded.discard)
            return
        if isinstance(id_, str) and id_ in socket.commands:
            answer = socket.commands.pop(id_)
            if answer.done():
                return
            if type_ == 'error':
                answer.set_exception(command_exception(message.get('error', ''), message.get('message', '')))
            else:
                answer.set_result(message)
            return
        if source is not None:
            if type_ == 'start':
                self._reconnects = 0
            if type_ == 'end':
                for upload in source.uploads.values():
                    upload.end()
            source.inbox.put_nowait(message)
        elif type_ == 'error':
            if id_ is None:
                log.warning('the pipeline API refused a message: %s %s', message.get('error'), message.get('message'))
            else:
                # A stopSource for a source that ended meanwhile, or one a pipeline API without
                # stopSource does not know: the job ended either way.
                log.debug('the pipeline API refused a command for %s: %s %s', id_, message.get('error'),
                          message.get('message'))

    # Pop

    async def set_pop(self, pop: Pop):
        """Set the pop on every open socket's pipeline; a pop the first refuses raises, and the last pop it took stays.

        shortcut: a refusal from a later socket, which the first took, leaves the earlier ones on the
        new pop; a refusal is the pop's own fault, so every socket answers it alike.
        """
        endpoint = self.endpoint
        if endpoint.client_session is None:
            endpoint.pop = pop
            return {'pop': pop.model_dump()}
        async with self._send_lock:
            sockets = self._open_sockets()
            if sockets:
                for socket in sockets:
                    await self._set_pop_on(socket, pop)
                endpoint.pop = pop
            else:
                previous, endpoint.pop = endpoint.pop, pop
                try:
                    await self._ensure_socket()
                except BaseException:
                    endpoint.pop = previous
                    raise
        return {'pop': pop.model_dump()}

    async def _set_pop_on(self, socket: _Socket, pop: Pop):
        id = self._new_id('pop')
        answer = asyncio.get_running_loop().create_future()
        socket.commands[id] = answer
        await socket.send_json({'type': 'setPop', 'id': id, 'pop': json.loads(pop.model_dump_json())})
        try:
            await answer
        except PipelineCommandException as e:
            raise PopConfigurationException('transient', f'{e.error}: {e.message}') from e

    def _new_id(self, prefix: str) -> str:
        self._next_id += 1
        return f'{prefix}-{self._next_id}'

    # Jobs

    def accept(self, source: WorkerSource):
        """Refuse a job with no pop or motion detection on a group, and warn once per endpoint for each option the socket does not take.

        A socket's pipeline with no pop runs nothing: the pipeline API accepts the source and the job ends
        with no result, so the job fails here instead.

        The pipeline API answers a group with motion detection invalid_request: the pipeline forces motion
        detection off for a group. A group is recorded like any source from worker 4.34.22 on (an older
        pipeline API answers one with `mediaCacheSeconds` or `dataset` invalid_request, raised as the server's
        refusal). A source with `dataset` is checked as check_dataset checks it. `video_mode` is sent
        with a single upload only, as on a session.
        """
        if self.endpoint.pop is None:
            raise ValueError('pipeline mode has no pop to run: pass pop= to the endpoint or call set_pop() before a job')
        if source.capture is not None:
            raise ValueError('capture is for a camera on the instance; pipeline mode takes network sources only')
        if source.group and source.motion_detect is not None:
            raise ValueError('motion_detect is not taken for a group in pipeline mode: a group is still images')
        check_dataset(source.dataset, asset=source.asset_uuid is not None,
                      media_cache_seconds=source.media_cache_seconds)
        check_motion_only(source)
        if source.events is not None:
            check_caller_events(source.events, source.still())
        if source.outputs:
            check_outputs(source.outputs, cloud=True)
        options = {
            'video_mode': None if _takes_video_mode(source) else source.video_mode,
            'rtsp_force_non_compliant_url': source.rtsp_force_non_compliant_url,
        }
        for name, value in options.items():
            if value is None or name in self._warned:
                continue
            self._warned.add(name)
            message = f'{name} is not sent to the pipeline API and has no effect in pipeline mode'
            # The caller of the endpoint's method, past accept and that method.
            warnings.warn(message, UserWarning, stacklevel=4)

    async def cancelled(self, job: WorkerJob):
        """Stop the job's source on the pipeline, so that a cancelled live source does not run on."""
        opened = self._open.get(job)
        if opened is None:
            # It may be the send waiting for room, or for a socket: the wait ends and the send lock is let go.
            event = self._cancel_events.get(job)
            if event is not None:
                event.set()
            self._wake()
            return
        socket, source = opened
        source.inbox.put_nowait(_CANCELLED)
        if socket.open:
            try:
                await socket.send_json({'type': 'stopSource', 'id': source.id})
            except (ConnectionError, aiohttp.ClientError) as e:
                # The socket is closing, which stops the source too.
                log_requests.debug('could not stop a cancelled source: %s', e)

    async def run(self, job: WorkerJob):
        """Run the job's source to its end.

        A live source refused overloaded goes once more on a new socket. A
        source refused queue_full goes again once another source on the socket
        ended; with none of its other sources open there, or with an upload from
        the caller's own stream, which cannot be read twice, the refusal stands.
        """
        retried = False
        while True:
            sent = await self._set_source(job)
            if sent is None:
                return
            socket, source = sent
            uploader = None
            if source.uploads:
                uploader = asyncio.create_task(self._upload(socket, source, job))
            try:
                refused = await self._follow(job, source)
            except PipelineCommandException as e:
                if source.real_time and _refuses_real_time(e):
                    refused = 'real_time'
                elif source.paced and _refuses_paced(e):
                    refused = 'paced'
                else:
                    raise
            finally:
                self._open.pop(job, None)
                socket.sources.pop(source.id, None)
                if uploader is not None:
                    uploader.cancel()
                    await asyncio.gather(uploader, return_exceptions=True)
                    for member, upload in source.uploads.items():
                        if upload.sending and not upload.uploaded:
                            await _finish_upload(socket, source.id, member)
            if refused is None:
                return
            if refused == 'real_time':
                # Every source refused for it goes again, not only the first: two can be in flight at once.
                if not self._no_real_time:
                    self._no_real_time = True
                    log.warning('the pipeline API does not take realTime (it predates worker 4.31.2): '
                                'live uploads go without it and are paced to their timestamps')
                continue
            if refused == 'paced':
                if not self._no_paced:
                    self._no_paced = True
                    log.warning('the pipeline API does not take paced (it is older than this member): '
                                'live uploads go without it, and it paces them all to their timestamps')
                continue
            if refused == 'queue_full':
                if not socket.accepted and socket.ended == source.ended_before:
                    raise PipelineCommandException('queue_full', 'the socket refused the source with none of its own open')
                if any(upload.location is None for upload in job.source.uploads):
                    raise PipelineCommandException('queue_full', 'the socket refused an upload from a stream, which cannot be sent again')
                # Sources still on their way count against the cap too, until they are taken or refused.
                socket.cap = min(len(socket.accepted), socket.cap or len(socket.accepted)) or None
                continue
            if retried or not job.source.live():
                raise PipelineOverloadedException('the pipeline API is overloaded: it has no capacity for another live source')
            retried = True
            await socket.closed.wait()

    async def _set_source(self, job: WorkerJob) -> tuple[_Socket, _Source] | None:
        """Send the job's setSource, after every job submitted before it.

        The send lock is the first thing a job waits for, and asyncio.Lock wakes
        its waiters in order, so jobs go out in the order they were submitted.
        """
        submitted = _monotonic()
        self._cancel_events[job] = asyncio.Event()
        try:
            return await self._send_set_source(job, submitted)
        except _WaitCancelled:
            return None
        finally:
            self._cancel_events.pop(job, None)

    async def _send_set_source(self, job: WorkerJob, submitted: float) -> tuple[_Socket, _Source] | None:
        async with self._send_lock:
            if job.cancelled:
                # Cancelled before its turn: never sent, so it takes no source on the pipeline.
                return None
            combined = await _combined_media(job.source)
            while True:
                socket = await self._socket_for_job(job, submitted)
                if job.cancelled:
                    return None
                if socket.open and socket.has_room:
                    break
                if socket.open:
                    # Full: each end on any socket lets one send look again, instead of every
                    # refused source sending its media at once.
                    await self._room.wait()
            source = _Source(self._new_id('source'))
            command = _set_source_command(source.id, job.source, real_time=not self._no_real_time,
                                          paced=not self._no_paced)
            source.real_time = bool(command.get('realTime'))
            source.paced = bool(command.get('paced'))
            if combined is None:
                for key in _upload_keys(job.source):
                    source.uploads[key] = _Upload()
            socket.sources[source.id] = source
            socket.held.add(source.id)
            if job.source.live():
                socket.lives.add(source.id)
            source.ended_before = socket.ended
            self._open[job] = (socket, source)
            if combined is None:
                await socket.send_json(command)
            else:
                await socket.send_bytes(_combined_message(command, combined))
        return socket, source

    async def _follow(self, job: WorkerJob, source: _Source) -> str | None:
        """Push the source's predictions to the job until it ends; the refusal to retry on, overloaded or queue_full."""
        first = True
        while True:
            if job.cancelled:
                return None
            message = await source.inbox.get()
            if message is _CANCELLED:
                return None
            if isinstance(message, BaseException):
                raise message
            type_ = message.get('type')
            if type_ == 'prediction':
                if first:
                    job.callback.first_result(job)
                    first = False
                await job.push_message(message.get('prediction'))
            elif type_ == 'start':
                # a source that records to the media cache carries the id its recording is read by
                media_id = message.get('mediaId')
                if isinstance(media_id, str):
                    job.media_id = media_id
            elif type_ == 'usage':
                _note_milli_compute_units(job, message)
            elif type_ == 'end':
                _note_milli_compute_units(job, message)
                reason = message.get('reason')
                if reason == 'eos':
                    return None
                raise PipelineSourceException(source.id, reason or '', message.get('message', ''))
            elif type_ == 'error':
                if message.get('error') in ('overloaded', 'queue_full'):
                    return message['error']
                raise command_exception(message.get('error', ''), message.get('message', ''))
            elif type_ == 'warning':
                # the source runs on: say so, and keep it for the caller (media_cache_gop_too_long, spec 024)
                warning = {'message': message.get('message', '')}
                if isinstance(message.get('info'), dict):
                    warning['info'] = message['info']
                job.warnings.append(warning)
                log.warning('the pipeline API warns about source %s: %s', source.id, warning['message'])
            elif type_ == 'dropped':
                log.debug('the pipeline API dropped %s predictions of a live source', message.get('count'))

    async def _upload(self, socket: _Socket, source: _Source, job: WorkerJob):
        """Send each upload member's bytes in chunks within its credit, then its uploaded."""
        try:
            for key, upload_source in zip(_upload_keys(job.source), job.source.uploads, strict=True):
                upload = source.uploads[key]
                await upload.sent()
                stream = upload_source.open_stream()
                try:
                    async for piece in _pieces(stream):
                        while piece:
                            n = await upload.take(min(len(piece), _CHUNK_BYTES))
                            await socket.send_bytes(bytes([_CHUNK]) + piece[:n])
                            piece = piece[n:]
                finally:
                    # The job closes a file it opened; a caller's stream stays open.
                    if upload_source.location is not None and not isinstance(stream, AsyncIterable):
                        stream.close()
                await socket.send_json(_uploaded(source.id, key))
                upload.uploaded = True
        except (_UploadEnded, ConnectionError, aiohttp.ClientError):
            # The source ended or the socket closed; the job reports how.
            pass
        except Exception as e:
            source.inbox.put_nowait(e)


def _content_type(upload: _UploadSource) -> str:
    return upload.mime_type or 'application/octet-stream'


def _set_source_command(id: str, source: WorkerSource, real_time: bool = True, paced: bool = True) -> dict[str, Any]:
    """The setSource that names the source and carries the options the socket takes.

    A single live upload says `paced` when it is paced, and `realTime` when it is not: a pipeline API from
    older than the `paced` member paces a live upload that does not say `realTime`. Never both. `paced` or
    `real_time` False leaves the member out, because the pipeline API refused it before; without `paced`
    an older pipeline API paces the upload anyway.
    """
    command: dict[str, Any] = {'type': 'setSource', 'id': id}
    if source.uploads:
        if source.group:
            command['group'] = [{'upload': {'contentType': _content_type(u)}} for u in source.uploads]
        else:
            command['upload'] = {'contentType': _content_type(source.uploads[0])}
    elif source.asset_uuid is not None:
        command['assetUuid'] = source.asset_uuid
    elif source.group:
        command['group'] = [{'url': url} for url in source.urls]
    else:
        command['url'] = source.urls[0]
    if source.component_params is not None:
        command['params'] = TypeAdapter(list[ComponentParams]).dump_python(source.component_params)
    if source.roi is not None:
        command['roi'] = source.roi.model_dump(exclude_none=True)
    if source.camera is not None:
        command['camera'] = source.camera.model_dump(exclude_none=True)
    if source.fps is not None:
        command['fps'] = source.fps
    if source.target_resolution is not None:
        command['targetResolution'] = source.target_resolution.model_dump()
    if source.is_live:
        command['live'] = True
        if source.uploads and not source.group:
            if source.paced:
                if paced:
                    command['paced'] = True
            elif real_time:
                command['realTime'] = True
    if source.video_mode is not None and _takes_video_mode(source):
        command['videoMode'] = source.video_mode.value
    if source.motion_detect is not None and not source.group:
        command.update(source.motion_detect.model_dump(exclude_none=True))
    if source.media_cache_seconds is not None:
        command['mediaCacheSeconds'] = source.media_cache_seconds
    if source.media_cache_reencode is not None:
        command['mediaCacheReencode'] = source.media_cache_reencode
    if source.recording_quality is not None:
        command['recordingQuality'] = source.recording_quality.value
    command.update(motion_only_members(source))
    if source.dataset is not None:
        command['dataset'] = source.dataset.wire()
    if source.events is not None:
        command['events'] = list(source.events)
    if source.outputs:
        command['outputs'] = [output.wire() for output in source.outputs]
    return command


def _refuses_real_time(e: PipelineCommandException) -> bool:
    """A setSource a pipeline API older than realTime refused for the member, which it decodes strictly."""
    return e.error == 'invalid_request' and 'unknown field "realTime"' in e.message


def _refuses_paced(e: PipelineCommandException) -> bool:
    """A setSource a pipeline API older than paced refused for the member, which it decodes strictly."""
    return e.error == 'invalid_request' and 'unknown field "paced"' in e.message


def _takes_video_mode(source: WorkerSource) -> bool:
    """The pipeline API takes `videoMode` with a single upload only."""
    return bool(source.uploads) and not source.group


def _uploaded(id: str, member: int | None) -> dict[str, Any]:
    uploaded: dict[str, Any] = {'type': 'uploaded', 'id': id}
    if member is not None:
        uploaded['member'] = member
    return uploaded


async def _finish_upload(socket: _Socket, id: str, member: int | None):
    """Send `uploaded` for an upload that got `send` but whose last bytes never went, as when its source ended early.

    A pipeline API keeps such an upload at the head of the socket's upload line, holding up every
    later chunked upload, until its uploaded or its idle timeout; one that already let it go may
    answer with an error under the source's id, which no job reads any more.
    """
    if not socket.open:
        return
    try:
        await socket.send_json(_uploaded(id, member))
    except (ConnectionError, aiohttp.ClientError) as e:
        log_requests.debug('could not send uploaded for an upload that ended early: %s', e)


def _upload_keys(source: WorkerSource) -> list[int | None]:
    """The member index of each upload, or None for a source that is one upload."""
    if not source.uploads:
        return []
    if not source.group:
        return [None]
    return list(range(len(source.uploads)))


async def _combined_media(source: WorkerSource) -> list[bytes] | None:
    """The uploads' bytes when the job goes as one combined message, else None for chunked.

    Only files the job opens itself go combined, when none is live and they add
    up to at most combined_upload_max_bytes.
    """
    uploads = source.uploads
    if not uploads or source.is_live or any(u.location is None for u in uploads):
        return None
    sizes = [os.path.getsize(u.location) for u in uploads if u.location is not None]
    if sum(sizes) > settings.combined_upload_max_bytes:
        return None
    return [await asyncio.to_thread(_read_all, u) for u in uploads]


def _read_all(upload: _UploadSource) -> bytes:
    stream = upload.open_stream()
    assert not isinstance(stream, AsyncIterable)
    with stream:
        return stream.read()


def _combined_message(command: dict[str, Any], media: list[bytes]) -> bytes:
    if 'group' in command:
        sizes = iter(media)
        command = {**command, 'group': [
            {'upload': {**member['upload'], 'bytes': len(next(sizes))}} if 'upload' in member else member
            for member in command['group']
        ]}
    header = json.dumps(command).encode()
    return bytes([_COMBINED]) + struct.pack('>I', len(header)) + header + b''.join(media)


async def _pieces(stream: BinaryIO | AsyncIterable[bytes]) -> AsyncIterable[bytes]:
    if isinstance(stream, AsyncIterable):
        async for piece in stream:
            yield bytes(piece)
        return
    while piece := await asyncio.to_thread(stream.read, _CHUNK_BYTES):
        yield piece


def _checked_url(url: str) -> str:
    """Plain http only to a loopback host, so a token never crosses a network in clear."""
    parts = urlsplit(url)
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        raise ValueError(f'the pipeline API url {url!r} must be an http or https url')
    if parts.scheme == 'http' and not _is_loopback(parts.hostname):
        raise ValueError(f'the pipeline API url {url!r} must use https unless its host is a loopback address')
    return url.rstrip('/')


def _is_loopback(host: str) -> bool:
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _refusal_wait(headers: Mapping[str, str] | None, refusals: int) -> float:
    """Seconds to wait after the `refusals`th refusal (0 for the first).

    With a Retry-After: it, at least 1, grown by 1.5 for each earlier refusal up to the larger of 10 and itself,
    and 0 to 50 % more, never less than it asked. Without: 1, 2, 4, 8, 10 s, each between half and all of it.
    """
    refusals = min(refusals, _MAX_COUNTED_REFUSALS)
    asked = _retry_after(headers)
    if asked is None:
        return min(2.0 ** refusals, _MAX_BACKOFF_SECS) * random.uniform(0.5, 1.0)
    base = min(asked * _RETRY_AFTER_GROWTH ** refusals, max(asked, _MAX_BACKOFF_SECS))
    return base * random.uniform(1.0, 1.0 + _RETRY_AFTER_JITTER)


def _retry_after(headers: Mapping[str, str] | None) -> float | None:
    if not headers:
        return None
    try:
        wait = float(headers['Retry-After'])
    except (KeyError, ValueError):
        return None
    # A floor, so that `Retry-After: 0` cannot turn an overload into a request storm.
    return max(wait, 1.0) if math.isfinite(wait) and wait >= 0 else None
