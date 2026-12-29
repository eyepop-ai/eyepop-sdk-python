import logging
from collections.abc import Sequence
from typing import Any, AsyncIterable, BinaryIO, Callable

import aiohttp

from eyepop.data.types.asset import Area
from eyepop.endpoint import Endpoint
from eyepop.settings import account_uuid_from_env
from eyepop.worker.camera import Camera
from eyepop.worker.dataset import DatasetRecording, DatasetStatus, to_dataset
from eyepop.worker.media import (
    ClipMode,
    MediaClip,
    open_clip,
    read_dataset_status,
    read_frame,
    read_range,
)
from eyepop.worker.outputs import Output, to_events, to_outputs
from eyepop.worker.pipeline_backend import MAX_OPEN_SOURCES, PipelineBackend
from eyepop.worker.session_backend import SessionBackend
from eyepop.worker.worker_backend import WorkerBackend
from eyepop.worker.worker_client_session import WorkerClientSession
from eyepop.worker.worker_jobs import WorkerJob, WorkerSource, _file_upload, _stream_upload
from eyepop.worker.worker_types import (
    CameraCapture,
    ComponentParams,
    MotionDetectConfig,
    Pop,
    RecordingQuality,
    TargetResolution,
    VideoMode,
)

log = logging.getLogger('eyepop')
log_requests = logging.getLogger('eyepop.requests')
log_metrics = logging.getLogger('eyepop.metrics')

def should_use_compute_api(pop_id: str, api_key: str | None) -> bool:
    """Determine if we should use Compute API based on pop_id and api_key."""
    if not api_key:
        return False

    is_transient = pop_id == "transient" or not pop_id

    if not is_transient:
        log.debug(f"Pop ID {pop_id} is not transient, will not use compute API")
        return False

    log.debug("Using compute API")
    return True

class WorkerEndpoint(Endpoint, WorkerClientSession):
    """Endpoint to an EyePop.ai worker.

    Its jobs run on a backend: a worker session by default, or with
    `is_pipeline_mode` the pipeline API's socket. The methods are the same
    either way; a backend that cannot honour an option says so.

    Every upload and load method takes, keyword-only, `outputs`, where the
    source's results go besides the caller (`eyepop.worker.outputs.Output`
    models, or dicts of their camelCase members), and `events`, the
    prediction events (`prediction.made`, `prediction.tracked`,
    `prediction.selected`) the caller's own `predict()` gets; without it,
    every prediction. Pipeline mode delivers webhook outputs only. A worker
    session on an instance takes both on url and asset sources only: its
    upload route has no source definition, so an upload with either raises
    ValueError.

    Every upload and load method also takes, keyword-only, `dataset`, the
    Dataset API dataset the source is recorded to
    (`eyepop.worker.dataset.DatasetRecording`, or a dict of its members):
    the source is recorded to the media cache and the dataset uploader
    uploads the recording and its predictions to the dataset. The job's
    `media_id` reads how it is doing with `dataset_status`. Pipeline mode
    sends it with `setSource`, a worker session (relayed or not) with the
    instance's source; the server refuses what it cannot honour, such as
    `dataset_not_configured`. A group is recorded too, one
    asset per image: pipeline mode and `load_from_group` need worker
    4.34.22 or later, `upload_group` and `upload_stream_group` on a session
    4.34.25 or later (an older server refuses `dataset` with `invalid_request`).
    That applies to an on-premise instance started with dataset recording on
    (`eyepop instance init --dataset-recording on`), which uploads with its own
    key. A cloud worker session refuses every source with `dataset`
    (`dataset_not_configured`, `DatasetRecordingException`): it passes its
    callers' tokens through, so record through pipeline mode there. An asset source (`load_asset`) cannot
    record, its media being a Dataset API asset already: with `dataset` it raises ValueError before anything is sent.

    `relay=True` (local mode, a worker session on an on-premise instance
    without a fixed pop) starts the endpoint's pipeline as a relayed one,
    which runs its pop in the cloud and answers in prediction version 4.
    """

    def __init__(
            self,
            secret_key: str | None,
            access_token: str | None,
            api_key: str | None,
            eyepop_url: str,
            pop_id: str,
            session_uuid: str | None,
            auto_start: bool,
            stop_jobs: bool,
            job_queue_length: int,
            request_tracer_max_buffer: int,
            pipeline_image: str | None = None,
            pipeline_version: str | None = None,
            session_name: str | None = None,
            pop: Pop | dict[str, Any] | None = None,
            is_local_mode: bool = False,
            account_id: str | None = None,
            *,
            is_pipeline_mode: bool = False,
            pipeline_api_url: str | None = None,
            relay: bool = False,
    ):
        if relay:
            check_relay_mode(is_local_mode=is_local_mode, is_pipeline_mode=is_pipeline_mode)
        if is_pipeline_mode:
            _refuse_session_options(
                secret_key=secret_key,
                pop_id=pop_id if pop_id != 'transient' else None,
                session_uuid=session_uuid,
                pipeline_image=pipeline_image,
                pipeline_version=pipeline_version,
                session_name=session_name,
            )
            if job_queue_length > MAX_OPEN_SOURCES:
                raise ValueError(
                    f'job_queue_length {job_queue_length} exceeds {MAX_OPEN_SOURCES}, '
                    f'the open sources a pipeline API socket takes')
            # The request tracer posts to a worker's /events, which neither the
            # compute API nor the pipeline API serves.
            request_tracer_max_buffer = 0
        super().__init__(
            secret_key=secret_key,
            access_token=access_token,
            eyepop_url=eyepop_url,
            job_queue_length=job_queue_length,
            request_tracer_max_buffer=request_tracer_max_buffer,
            api_key=api_key,
            session_uuid=session_uuid,
        )
        self.is_local_mode = is_local_mode
        self.pop_id = pop_id
        self.auto_start = auto_start
        self.stop_jobs = stop_jobs
        self.pop = pop if isinstance(pop, Pop) else Pop(**pop) if pop is not None else None
        if self.compute_ctx:
            # The environment is read only when no account is named, so a deprecated
            # EYEPOP_ACCOUNT_ID cannot warn (or, with warnings as errors, fail) for a
            # caller who named one.
            self.compute_ctx.account_uuid = account_id if account_id is not None else account_uuid_from_env()

        self.is_pipeline_mode = is_pipeline_mode
        self.pipeline_api_url = pipeline_api_url
        self.relay = relay
        """Whether the endpoint's pipeline is relayed: an on-premise instance runs its pop in the cloud."""
        self._backend: WorkerBackend
        if is_pipeline_mode:
            self._backend = PipelineBackend(self)
        else:
            self._backend = SessionBackend(self, pipeline_image, pipeline_version, session_name)

    @property
    def backend(self) -> WorkerBackend:
        """What runs this endpoint's jobs."""
        return self._backend

    async def _reconnect(self):
        await self._backend.connect()

    async def _disconnect(self, timeout: float | None = None):
        await self._backend.disconnect(timeout)

    async def access_session(self) -> dict | None:
        """The endpoint's credential as a session, before its backend adds what it runs on."""
        return await Endpoint.session(self)

    # Parent returns dict | None — must match and guard against None before subscripting
    async def session(self) -> dict | None:
        return await self._backend.session()

    async def get_pop(self) -> Pop | None:
        return self.pop

    async def set_pop(self, pop: Pop):
        return await self._backend.set_pop(pop)

    async def dev_mode_base_url(self) -> str:
        return await self._backend.dev_mode_base_url()

    async def dev_mode_pipeline_base_url(self) -> str:
        return await self._backend.dev_mode_pipeline_base_url()

    async def upload(
            self,
            location: str,
            video_mode: VideoMode | None = None,
            params: list[ComponentParams] | None = None,
            motion_detect: MotionDetectConfig | None = None,
            roi: Area | None = None,
            camera: Camera | None = None,
            fps: str | None = None,
            media_cache_seconds: int | None = None,
            on_ready: Callable[[WorkerJob], None] | None = None,
            # Keyword-only: this method published its positional order without
            # them, and `params` must keep its slot.
            *,
            is_live: bool | None = None,
            media_cache_reencode: bool | None = None,
            recording_quality: RecordingQuality | None = None,
            record_motion_only: bool | None = None,
            motion_pre_roll: float | None = None,
            motion_post_roll: float | None = None,
            dataset: DatasetRecording | dict[str, Any] | None = None,
            target_resolution: TargetResolution | None = None,
            outputs: Sequence[Output | dict[str, Any]] | None = None,
            events: Sequence[str] | None = None,
            paced: bool | None = None,
    ) -> WorkerJob:
        """Upload a local file.

        `paced=True` has the pipeline play a live upload (`is_live=True`) at the pace of its own timestamps,
        as a recording sent as live has to be, or it plays faster than real time. It needs `is_live=True`.
        Unset, a live file upload is paced: a file is read as fast as the pipeline takes it, not as it
        was captured. `paced=False` sends it unpaced.
        """
        return await self._submit(WorkerSource(
            uploads=[_file_upload(location)],
            video_mode=video_mode,
            is_live=is_live,
            paced=_paced(is_live, paced, None, default=True),
            component_params=params,
            motion_detect=motion_detect,
            roi=roi,
            camera=camera,
            fps=fps,
            media_cache_seconds=media_cache_seconds,
            media_cache_reencode=media_cache_reencode,
            recording_quality=recording_quality,
            record_motion_only=record_motion_only,
            motion_pre_roll=motion_pre_roll,
            motion_post_roll=motion_post_roll,
            dataset=to_dataset(dataset),
            target_resolution=target_resolution,
            outputs=to_outputs(outputs),
            events=to_events(events),
        ), on_ready)

    async def upload_stream(
            self,
            stream: BinaryIO | AsyncIterable[bytes],
            mime_type: str,
            video_mode: VideoMode | None = None,
            is_live: bool | None = None,
            params: list[ComponentParams] | None = None,
            motion_detect: MotionDetectConfig | None = None,
            roi: Area | None = None,
            camera: Camera | None = None,
            fps: str | None = None,
            media_cache_seconds: int | None = None,
            on_ready: Callable[[WorkerJob], None] | None = None,
            *,
            media_cache_reencode: bool | None = None,
            recording_quality: RecordingQuality | None = None,
            record_motion_only: bool | None = None,
            motion_pre_roll: float | None = None,
            motion_post_roll: float | None = None,
            dataset: DatasetRecording | dict[str, Any] | None = None,
            target_resolution: TargetResolution | None = None,
            outputs: Sequence[Output | dict[str, Any]] | None = None,
            events: Sequence[str] | None = None,
            real_time: bool | None = None,
            paced: bool | None = None,
    ) -> WorkerJob:
        """Upload a stream of media, read as the pipeline asks for it.

        A live stream upload (`is_live=True`) is taken to be sent as it is captured, such as a camera's
        live MPEG-TS read as it is recorded: the pipeline does not pace it to its own timestamps, so a
        stall in the sender does not stay on the stream's latency. `paced=True` has the pipeline
        pace it, for a recording sent as fast as it is read; it needs `is_live=True` and goes to the
        pipeline API in pipeline mode and to a worker session's instance in local mode.

        `real_time` is deprecated and no longer needed, since a live upload is unpaced by default:
        `real_time=True` is the same as `paced=False`; `real_time=False` on a live upload is the same as
        `paced=True`. Both need `is_live=True` when True. Passing both with the same value (True and True,
        or False and False) contradicts itself and raises `ValueError`.
        """
        return await self._submit(WorkerSource(
            uploads=[_stream_upload(stream, mime_type)],
            video_mode=video_mode,
            is_live=is_live,
            paced=_paced(is_live, paced, real_time, default=False),
            component_params=params,
            motion_detect=motion_detect,
            roi=roi,
            camera=camera,
            fps=fps,
            media_cache_seconds=media_cache_seconds,
            media_cache_reencode=media_cache_reencode,
            recording_quality=recording_quality,
            record_motion_only=record_motion_only,
            motion_pre_roll=motion_pre_roll,
            motion_post_roll=motion_post_roll,
            dataset=to_dataset(dataset),
            target_resolution=target_resolution,
            outputs=to_outputs(outputs),
            events=to_events(events),
        ), on_ready)

    async def upload_stream_group(
            self,
            streams: list[BinaryIO],
            mime_types: list[str] | None = None,
            params: list[ComponentParams] | None = None,
            roi: Area | None = None,
            camera: Camera | None = None,
            media_cache_seconds: int | None = None,
            on_ready: Callable[[WorkerJob], None] | None = None,
            *,
            media_cache_reencode: bool | None = None,
            recording_quality: RecordingQuality | None = None,
            dataset: DatasetRecording | dict[str, Any] | None = None,
            target_resolution: TargetResolution | None = None,
            outputs: Sequence[Output | dict[str, Any]] | None = None,
            events: Sequence[str] | None = None,
    ) -> WorkerJob:
        """Uploads multiple in-memory streams as a single image group (one inference unit).

        The streams are processed together and yield a single prediction stream;
        order follows `streams`. `mime_types`, if given, is a parallel list setting
        each stream's content type and must match `streams` in length; if omitted,
        no per-stream content type is sent. `params`, `roi`, and
        `media_cache_seconds` apply once to the whole group. `dataset` records the group, one asset per
        image: a pipeline endpoint needs worker 4.34.22 or later, a worker session
        of an on-premise instance started with dataset recording on
        (`eyepop instance init --dataset-recording on`) worker 4.34.25 or later
        (an older instance answers 400 `invalid_request`). A cloud worker session
        refuses `dataset` with `dataset_not_configured` (`DatasetRecordingException`):
        record through pipeline mode there.
        """
        if not streams:
            raise ValueError("upload requires at least one source")
        if mime_types is not None and len(mime_types) != len(streams):
            raise ValueError("mime_types must have the same length as streams")
        types: list[str | None] = list(mime_types) if mime_types is not None else [None] * len(streams)
        return await self._submit(WorkerSource(
            uploads=[_stream_upload(stream, mime_type) for stream, mime_type in zip(streams, types, strict=True)],
            group=True,
            component_params=params,
            roi=roi,
            camera=camera,
            media_cache_seconds=media_cache_seconds,
            media_cache_reencode=media_cache_reencode,
            recording_quality=recording_quality,
            dataset=to_dataset(dataset),
            target_resolution=target_resolution,
            outputs=to_outputs(outputs),
            events=to_events(events),
        ), on_ready)

    async def upload_group(
            self,
            locations: list[str],
            params: list[ComponentParams] | None = None,
            roi: Area | None = None,
            camera: Camera | None = None,
            media_cache_seconds: int | None = None,
            on_ready: Callable[[WorkerJob], None] | None = None,
            *,
            media_cache_reencode: bool | None = None,
            recording_quality: RecordingQuality | None = None,
            dataset: DatasetRecording | dict[str, Any] | None = None,
            target_resolution: TargetResolution | None = None,
            outputs: Sequence[Output | dict[str, Any]] | None = None,
            events: Sequence[str] | None = None,
    ) -> WorkerJob:
        """Uploads multiple local images as a single image group (one inference unit).

        The images are processed together and yield a single prediction stream.
        Image order follows `locations`. Unlike `upload`, there is no `video_mode`
        or `motion_detect` (a group is still images); `params`, `roi`, and
        `media_cache_seconds` apply once to the whole group. `dataset` records the group, one asset per
        image: a pipeline endpoint needs worker 4.34.22 or later, a worker session
        of an on-premise instance started with dataset recording on
        (`eyepop instance init --dataset-recording on`) worker 4.34.25 or later
        (an older instance answers 400 `invalid_request`). A cloud worker session
        refuses `dataset` with `dataset_not_configured` (`DatasetRecordingException`):
        record through pipeline mode there.
        """
        if not locations:
            raise ValueError("upload requires at least one source")
        return await self._submit(WorkerSource(
            uploads=[_file_upload(location) for location in locations],
            group=True,
            component_params=params,
            roi=roi,
            camera=camera,
            media_cache_seconds=media_cache_seconds,
            media_cache_reencode=media_cache_reencode,
            recording_quality=recording_quality,
            dataset=to_dataset(dataset),
            target_resolution=target_resolution,
            outputs=to_outputs(outputs),
            events=to_events(events),
        ), on_ready)

    async def load_from(
            self,
            location: str,
            params: list[ComponentParams] | None = None,
            motion_detect: MotionDetectConfig | None = None,
            roi: Area | None = None,
            camera: Camera | None = None,
            fps: str | None = None,
            media_cache_seconds: int | None = None,
            rtsp_force_non_compliant_url: bool | None = None,
            on_ready: Callable[[WorkerJob], None] | None = None,
            *,
            media_cache_reencode: bool | None = None,
            recording_quality: RecordingQuality | None = None,
            record_motion_only: bool | None = None,
            motion_pre_roll: float | None = None,
            motion_post_roll: float | None = None,
            dataset: DatasetRecording | dict[str, Any] | None = None,
            target_resolution: TargetResolution | None = None,
            outputs: Sequence[Output | dict[str, Any]] | None = None,
            events: Sequence[str] | None = None,
            capture: CameraCapture | None = None,
    ) -> WorkerJob:
        """Loads a server-fetched URL as a single source.

        `rtsp_force_non_compliant_url` applies to an `rtsp:` location only, and
        only for servers that require the pre-RFC-2326 SETUP URL. Leave it unset
        unless a camera fails to open without it: the compliant construction is
        what a camera advertising an absolute control URL needs, and forcing the
        old one makes such a camera answer 404.

        `capture` is the mode a `v4l2://` camera is opened in.
        """
        return await self._submit(WorkerSource(
            urls=[location],
            component_params=params,
            motion_detect=motion_detect,
            roi=roi,
            camera=camera,
            capture=capture,
            fps=fps,
            media_cache_seconds=media_cache_seconds,
            media_cache_reencode=media_cache_reencode,
            recording_quality=recording_quality,
            record_motion_only=record_motion_only,
            motion_pre_roll=motion_pre_roll,
            motion_post_roll=motion_post_roll,
            dataset=to_dataset(dataset),
            target_resolution=target_resolution,
            outputs=to_outputs(outputs),
            events=to_events(events),
            rtsp_force_non_compliant_url=rtsp_force_non_compliant_url,
        ), on_ready)

    async def load_from_group(
            self,
            locations: list[str],
            params: list[ComponentParams] | None = None,
            roi: Area | None = None,
            camera: Camera | None = None,
            media_cache_seconds: int | None = None,
            on_ready: Callable[[WorkerJob], None] | None = None,
            *,
            media_cache_reencode: bool | None = None,
            recording_quality: RecordingQuality | None = None,
            dataset: DatasetRecording | dict[str, Any] | None = None,
            target_resolution: TargetResolution | None = None,
            outputs: Sequence[Output | dict[str, Any]] | None = None,
            events: Sequence[str] | None = None,
    ) -> WorkerJob:
        """Loads multiple server-fetched URLs as a single image group (one inference unit).

        The URLs are processed together and yield a single prediction stream;
        order follows `locations`. The server fetches each URL and reads its own
        content type, so no mime type is supplied. `params`, `roi`, and
        `media_cache_seconds` apply once to the whole group. `dataset` records the group, one asset per
        image, and needs worker 4.34.22 or later.
        """
        if not locations:
            raise ValueError("load_from requires at least one url")
        return await self._submit(WorkerSource(
            urls=list(locations),
            group=True,
            component_params=params,
            roi=roi,
            camera=camera,
            media_cache_seconds=media_cache_seconds,
            media_cache_reencode=media_cache_reencode,
            recording_quality=recording_quality,
            dataset=to_dataset(dataset),
            target_resolution=target_resolution,
            outputs=to_outputs(outputs),
            events=to_events(events),
        ), on_ready)

    async def load_asset(
            self,
            asset_uuid: str,
            params: list[ComponentParams] | None = None,
            motion_detect: MotionDetectConfig | None = None,
            roi: Area | None = None,
            camera: Camera | None = None,
            fps: str | None = None,
            media_cache_seconds: int | None = None,
            on_ready: Callable[[WorkerJob], None] | None = None,
            *,
            media_cache_reencode: bool | None = None,
            recording_quality: RecordingQuality | None = None,
            record_motion_only: bool | None = None,
            motion_pre_roll: float | None = None,
            motion_post_roll: float | None = None,
            dataset: DatasetRecording | dict[str, Any] | None = None,
            target_resolution: TargetResolution | None = None,
            outputs: Sequence[Output | dict[str, Any]] | None = None,
            events: Sequence[str] | None = None,
    ) -> WorkerJob:
        return await self._submit(WorkerSource(
            asset_uuid=asset_uuid,
            component_params=params,
            motion_detect=motion_detect,
            roi=roi,
            camera=camera,
            fps=fps,
            media_cache_seconds=media_cache_seconds,
            media_cache_reencode=media_cache_reencode,
            recording_quality=recording_quality,
            record_motion_only=record_motion_only,
            motion_pre_roll=motion_pre_roll,
            motion_post_roll=motion_post_roll,
            dataset=to_dataset(dataset),
            target_resolution=target_resolution,
            outputs=to_outputs(outputs),
            events=to_events(events),
        ), on_ready)

    #
    # Recordings by mediaId
    #

    async def media_range(self, media_id: str) -> tuple[int, int]:
        """The first and last nanosecond the media cache still holds of a recording, as `(start_ns, end_ns)`.

        `media_id` is a job's `media_id`. A session's endpoint reads from its instance
        (`GET /media/{mediaId}/range`), which knows only its own session's recordings; a pipeline endpoint
        reads from the pipeline API (`GET /api/v1/media/{mediaId}/range`), which knows every recording of
        the token's account, a session's too once its instance is gone. A refused read raises
        MediaReadException.
        """
        return await read_range(self._backend, media_id)

    async def media_frame(
            self,
            media_id: str,
            timestamp_ns: int,
            *,
            bbox: Sequence[float] | None = None,
            max_width: int | None = None,
            max_height: int | None = None,
            png: bool = False,
            wait_ms: int | None = None,
    ) -> bytes:
        """The recorded frame at a prediction's timestamp, JPEG, or PNG with `png`.

        `timestamp_ns` is a prediction's `timestamp`, in nanoseconds. `bbox` is `(x, y, width, height)` in
        the frame's pixels (a prediction's object's box), sent as the smallest box of whole pixels that
        holds it; the server clips it to the frame. `max_width` and `max_height` fit the answer within them,
        aspect kept and never enlarged. `wait_ms` is how long the server waits for a moment it has not
        cached yet (2000 ms by default, at most 10000); after it the server answers 425 with `Retry-After`,
        which the SDK waits out and asks again, for up to `max_retry_time_secs` (EYEPOP_MAX_RETRY_TIME_SECS,
        30 s), before it raises; a 503 overloaded from the pipeline API at capacity is retried alike. The
        pipeline API prices a frame read (`X-Milli-Compute-Units`); an instance does not. A refused read raises MediaReadException. See `media_range` for where it reads.
        """
        return await read_frame(self._backend, media_id, timestamp_ns, bbox=bbox, max_width=max_width,
                                max_height=max_height, png=png, wait_ms=wait_ms)

    async def media_clip(
            self,
            media_id: str,
            start_ns: int,
            end_ns: int,
            *,
            mode: ClipMode = 'exact',
            wait_ms: int | None = None,
    ) -> MediaClip:
        """An MP4 clip of a recording between two timestamps, in nanoseconds, as a MediaClip that streams.

        `mode='exact'` re-encodes the window to its exact bounds, and the server refuses a window longer
        than its cap (300 s by default, `clip_too_long`); `mode='keyframe'` copies it without encoding,
        from the keyframe at or before `start_ns`. The clip's `start_ns` and `end_ns` are its real bounds.
        Read it with `await clip.read()`, iterate it with `async for chunk in clip`, or hold it with
        `async with`; it keeps a connection until then. `wait_ms` and the retries of a 425 or a
        503 overloaded are `media_frame`'s; the clip's `milli_compute_units` is the pipeline API's
        `X-Milli-Compute-Units` header, priced in full when it starts streaming. A refused read raises
        MediaReadException. See `media_range` for where it reads.
        """
        return await open_clip(self._backend, media_id, start_ns, end_ns, mode=mode, wait_ms=wait_ms)

    async def dataset_status(self, media_id: str) -> DatasetStatus:
        """How a dataset recording is doing: its chunks by state, its drops by reason, its assets and bytes uploaded.

        `media_id` is the job's `media_id` of a source recorded with `dataset`. A pipeline endpoint reads the
        pipeline API's `GET /api/v1/media/{mediaId}/dataset`, a session's endpoint its instance's
        `GET /media/{mediaId}/dataset`; both answer alike and cost nothing. A refused read raises
        MediaReadException: `404 dataset_recording_not_found` for a mediaId the token's account has no dataset
        recording under, `503 dataset_not_configured` where no dataset recordings are kept,
        `503 dataset_unavailable` when the database could not be read (retry). A `503 overloaded` is retried
        as `media_frame` retries it.
        """
        return await read_dataset_status(self._backend, media_id)

    async def _submit(self, source: WorkerSource, on_ready: Callable[[WorkerJob], None] | None) -> WorkerJob:
        self._backend.accept(source)
        job = WorkerJob(self, self._backend, source, on_ready=on_ready, callback=self.metrics_collector)
        await self._task_start(job.execute())
        return job

    #
    # Implements: WorkerClientSession, on the backend's worker session
    #

    async def pipeline_get(self, url_path_and_query: str, accept: str | None = None,
                           timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientResponse:
        return await self._backend.pipeline_get(url_path_and_query, accept=accept, timeout=timeout)

    async def pipeline_post(self, url_path_and_query: str, accept: str | None = None, open_data: Callable | None = None,
                            content_type: str | None = None,
                            timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientResponse:
        return await self._backend.pipeline_post(url_path_and_query, accept=accept, open_data=open_data,
                                                 content_type=content_type, timeout=timeout)

    async def pipeline_patch(self, url_path_and_query: str, accept: str | None = None, data: Any = None,
                             content_type: str | None = None,
                             timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientResponse:
        return await self._backend.pipeline_patch(url_path_and_query, accept=accept, data=data,
                                                  content_type=content_type, timeout=timeout)

    async def pipeline_delete(self, url_path_and_query: str,
                              timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientResponse:
        return await self._backend.pipeline_delete(url_path_and_query, timeout=timeout)


def check_relay_mode(*, is_local_mode: bool, is_pipeline_mode: bool):
    """A relayed pipeline is one an on-premise instance starts and runs in the cloud: local mode, a worker session."""
    if is_pipeline_mode:
        raise ValueError("relay is for an on-premise instance (is_local_mode=True, is_pipeline_mode=False): "
                         "the pipeline API already runs in the cloud and relays nothing")
    if not is_local_mode:
        raise ValueError("relay is for an on-premise instance (is_local_mode=True): a cloud endpoint runs its pop "
                         "in the cloud already and relays nothing")


def _refuse_session_options(**options: Any):
    """Pipeline mode runs no worker session: an option that names one, or what only a session does, is refused."""
    named = [name for name, value in options.items() if value]
    if not named:
        return
    if named == ['secret_key']:
        raise ValueError("pipeline mode takes an API key or a user access token, not a secret key")
    raise ValueError(f"pipeline mode runs no worker session; it takes no {', '.join(named)}. "
                     "For a worker session pass is_pipeline_mode=False or set EYEPOP_PIPELINE_MODE=false")


def _paced(is_live: bool | None, paced: bool | None, real_time: bool | None, default: bool) -> bool:
    """Whether the pipeline paces a live upload to its timestamps: the caller's word, else the default of the method.

    The deprecated `real_time` counts when `paced` is unset: True is unpaced, False is paced. Set to the same value
    as `paced` it contradicts it and raises. Only a live upload is ever paced.
    """
    if paced and not is_live:
        raise ValueError('paced needs is_live=True: only a live upload is paced to its timestamps')
    if real_time and not is_live:
        raise ValueError('real_time needs is_live=True: only a live upload is sent as it is captured')
    if paced is not None and paced == real_time:
        # real_time=True means unpaced and real_time=False paced: the same value for both says both
        raise ValueError(f'paced={paced} and real_time={real_time} contradict each other: '
                         'real_time=True means unpaced, real_time=False paced')
    if not is_live:
        return False
    if paced is not None:
        return paced
    if real_time is not None:
        return not real_time
    return default
