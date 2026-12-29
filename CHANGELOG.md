# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [4.13.0] - 2026-12-29

### Added

- **`load_from` takes `capture=CameraCapture(width=, height=, fps=, exposure=)`**, the mode a `v4l2://` camera is opened in and its exposure (worker 4.36.0). **Behavior change in that worker:** `fps` and `target_resolution` on a camera apply to inference only and no longer choose its mode, so a camera source with either captures and records at the camera's own size and rate. Name the smaller mode in `capture` to keep it. Pipeline mode takes no cameras and refuses `capture`.
- `recording_quality` (`RecordingQuality.STANDARD`, `HIGH`, `HIGHEST`) on every upload and load method, sent as `recordingQuality`, only when set. Needs worker 4.36.0 or later.

### Changed

- A session's upload now sends `media_cache_reencode` in its query, which instances read since eyepop-instance#726, and no longer warns that it has no effect. **Client impact:** an upload with `media_cache_reencode=True` is now recorded encoded again.

## [4.12.1] - 2026-12-25

### Changed

- **`media_cache_motion_only` is now `record_motion_only`**, sent as `recordMotionOnly`: it also governs dataset recordings. The old name is removed, not aliased. It turns re-encoding on by itself, so `media_cache_reencode` can be left unset; only `media_cache_reencode=False` with it is refused. The SDK no longer refuses it, or a roll, for want of `motion_detect` on the source: the Pop's `defaults` may turn motion detection on, so the server checks that. **Client impact:** rename the argument. Needs a worker release that knows `recordMotionOnly`; an older server refuses it as unknown.

### Added

- `motionPreRoll` and `motionPostRoll` on the Pop's `SourceDefaults` and on `MotionDetectConfig`, beside the other motion detection parameters, left out when unset. `motion_pre_roll` and `motion_post_roll` on a source win over `motion_detect`, which wins over the Pop's `defaults`. Needs a worker release that knows them at Pop level.

## [4.12.0] - 2026-12-25

### Changed

- **The motion detection parameters say what they do and which way to turn them.** The `MotionDetectConfig` and `SourceDefaults` field descriptions (`motionDetect`, `motionSensitivity`, `motionThreshold`, `motionGap`, `motionGridX`, `motionGridY`) are rewritten: the old `motionSensitivity` text was backwards, and `motionGap` said the default was 5 where it is 1. `motionSensitivity` is now documented with the default 0.75 (eyepop-pipeline#541; was 0.5): higher reacts to smaller changes, and a lower value such as 0.6 ignores rain or image noise at night. **Client impact:** documentation only; nothing is sent differently, and an unset parameter still takes the worker's default.

### Added

- **Frames around motion, and recording only around motion** (eyepop-pipeline#538): `media_cache_motion_only`, `motion_pre_roll` and `motion_post_roll` on `upload`, `upload_stream`, `load_from` and `load_asset` (async and sync), sent as `mediaCacheMotionOnly`, `motionPreRoll` and `motionPostRoll`, each only when set. `motion_pre_roll` and `motion_post_roll` confine inference to the frames around motion (eyepop-pipeline#538): with `motion_detect`, only frames from `motion_pre_roll` seconds before motion began (0 to 60 s, the server default is 0.5) to `motion_post_roll` seconds after motion is over (the motion gap, `motionGap`, after the last movement; 0 to 60 s, the server default is 0) go to inference, and every frame passes until motion detection first decides. `media_cache_motion_only=True` records exactly those spans (whole frames, before the roi), and an idle camera writes no segments. It needs `motion_detect`, `media_cache_reencode=True` and a source that records (`media_cache_seconds` or `dataset`); the pre-roll and post-roll need `motion_detect`, not `media_cache_motion_only`; a group takes none of them, `media_cache_motion_only=False` included. Each mistake is a `ValueError` before anything is sent. A session sends the members for a url or an asset and warns, with no effect and without checking them, for an upload (its upload routes take none of them, as with `media_cache_reencode`). Needs a worker with eyepop-pipeline#539 and the matching eyepop-instance change; an older server refuses the members as unknown (`invalid_request`). **Client impact:** additive; nothing is sent unless a member is set. With `motion_detect` and neither roll set, a worker with eyepop-pipeline#539 applies the server defaults: inference also gets the 0.5 s before each motion, which arrive as a burst when motion begins, with timestamps earlier than `motion_begin`, and where inference ends after motion is unchanged. `motion_detect` already ran inference only while there was motion, so such a source gets more frames than before, not fewer.

## [4.11.0] - 2026-12-24

### Added

- **A dataset recording names its camera or stream** (eyepop-instance#915, eyepop-worker 4.34.37). `DatasetRecording` takes `stream_id`, a stable id the caller picks for a camera or stream across runs, sent as `streamId`, and `stream_name`, its display name, sent as `streamName` and only taken together with a `stream_id`; a dict takes either name. The recorded chunks carry `stream_id` as the Dataset API's `source_metadata.stream_id`, so `list_dataset_sources` groups the runs of one camera as one stream. Each is at most 255 characters (`eyepop.worker.dataset.DATASET_MAX_STREAM_CHARS`, counted in code points, as `len` counts them) without control characters (Unicode Cc); `None` or empty is unset and not sent, and an empty `stream_name` beside a `stream_id` is dropped. A bad value or a `stream_name` without a `stream_id` raises `pydantic.ValidationError` before anything is sent, as a bad `pop_name` does. Both go wherever `dataset` goes: pipeline mode's `setSource` (sources and groups), a worker session's url and group source body, and the `dataset` part of a session's upload and group upload. **Client impact:** additive; a `dataset` without them is sent as before. Needs eyepop-worker 4.34.37 or later: an older pipeline API or instance decodes `dataset` strictly and refuses a source carrying either with `invalid_request`.

### Changed

- Docs and examples: `eyepop.localize-objects` is gone, because it does not work. The README, the Composable Pops page and the skill use `eyepop.grounding-dino.detect`; `examples/pop_demo.py` drops its three `localize-objects` Pops.
- Docs and examples: `eyepop.image-contents` is gone, because it does not work. The Composable Pops page and `examples/caption_demo.py` use `eyepop.vlm.image`, which takes one `prompt`. The `--pop image-contents` key of `examples/pop_demo.py` is now `--pop vlm-image`.

## [4.10.0] - 2026-12-23

### Added

- **A dataset's recorded sources and their timelines** (Dataset API, next release after 0.97.0), on the async and the sync data endpoint. `list_dataset_sources(dataset_uuid, group_by=, dataset_version=)` lists a version's recorded streams (`SourceGrouping.stream`, the default) or sources (`SourceGrouping.source`) with their counts and the time they cover. `get_dataset_timeline(dataset_uuid, stream_id= | source_id=, from_ns=, to_ns=, clock=, max_gap_ns=, limit=)` lays one stream's or source's chunks along one clock as `DatasetTimeline` spans, gaps, overlapped chunks and stills. `get_dataset_timeline_playlist(...)` answers the same timeline as an HLS VOD playlist; with `segment_urls=TimelineSegmentUrls.signed` its segments are Cloud Storage URLs good for 10 minutes, which ffmpeg plays as they are. **Client impact:** additive; needs a Dataset API with these routes.
- `list_assets` takes `stream_id`, `source_id`, `captured_at_from_ns`, `captured_at_to_ns` and `include_tags`, which the Dataset API filters assets by. `Asset` has `source_metadata` (`AssetSourceMetadata`), as the Dataset API answers it.

### Changed

- Examples: `examples/experimental/create_dataset_and_train.py` and `create_dataset_and_train_sync.py` auto-annotate with `eyepop.grounding-dino.detect:latest`. They used `grounding_dino_base`, which the Dataset API has retired.
- CI: the publish workflow refuses a release tag of 5.0.0 or later. Version 5 and later of `eyepop` come from [eyepop-sdk](https://github.com/eyepop-ai/eyepop-sdk).

## [4.9.1] - 2026-12-18

### Added

- `TrackingComponent.trackerMode` and `TrackerMode` (`SMALL_OR_CROWDED`, `LARGE_AND_SPARSE`): a BoT-SORT tracker mode that sets every botsort setting for a kind of scene; a setting the component sets itself replaces the mode's. Needs a worker with eyepop-instance tracker modes (eyepop-instance tracking/botsort-modes).

### Changed

- **An asset source with `dataset` is refused in the client** (OPA-86, eyepop-instance#890): `load_asset` with `dataset` now raises `ValueError` ("dataset cannot record an asset source: its media is a Dataset API asset already") before anything is sent, instead of recording nothing; the pipeline API and the instance refuse it with `invalid_request` now too. Client impact: a call that passes `dataset` to `load_asset` must drop it; `load_asset` without `dataset` is unchanged.
- `examples/caption_demo.py` runs `eyepop.image-contents:latest` and no longer offers the retired `eyepop.vlm.preview`, `eyepop.question-answer.preview` and `eyepop.image-caption.preview.qwen2*` abilities; `--role` and `--question` are removed, `--prompt` sets the ability's `prompts`.
- Docs: a cloud worker session refuses a source with `dataset`, `upload_group` and `upload_stream_group` included, with `dataset_not_configured` (`DatasetRecordingException`); in the cloud record through pipeline mode. A worker session records a group only on an on-premise instance started with dataset recording on (`eyepop instance init --dataset-recording on`), with eyepop-worker 4.34.25 or later (AIW-231).

## [4.9.0] - 2026-12-17

### Changed

- **An image group is recorded to a dataset** (AIW-231): `upload_group`, `upload_stream_group` and `load_from_group` take `dataset` and `media_cache_seconds` (and `media_cache_reencode` where the route takes it), async and sync, in pipeline mode and on a worker session. Before, a group with `dataset` raised `ValueError`, and a group with `media_cache_seconds` or `media_cache_reencode` raised it in pipeline mode. The server records one asset per image, with `external_id` `<mediaId>/<i>` and the tags `group_index:<i>` and `group_size:<n>`; a group of one is a single image. A prediction line with a `group_index` goes to that image, N lines for N images go one to each, and any other line goes to every image, even when other lines carry a `group_index` (the pipeline emits none today). A session's `load_from_group` now sends `dataset` in the group's source body; the other routes already carried it. `motion_detect` on a group, a `media_cache_seconds` below 600 with `dataset`, and the asset-source rules are unchanged. Needs eyepop-worker 4.34.22 or later for pipeline mode and `load_from_group`, and 4.34.25 or later for `upload_group` / `upload_stream_group` with `dataset` on a session (an older instance answers that upload 400 `invalid_request`, raised as the HTTP error; its group routes already took `media_cache_seconds`). In pipeline mode an older server refuses a group with `dataset` or `media_cache_seconds` with `invalid_request` (`PipelineCommandException`). Client impact: a call that passed `dataset`, `media_cache_seconds` or `media_cache_reencode` with a group and handled the `ValueError` now sends it; nothing changes for a caller that passes neither.

## [4.8.0] - 2026-12-16

### Added

- **`TrackingComponent.tracker`** (`Tracker.DEEPSORT` or `Tracker.BOTSORT`) picks the worker's tracker, and the BoT-SORT tracker's settings: `trackHighThreshold`, `trackLowThreshold`, `newTrackThreshold`, `matchThreshold`, `secondMatchThreshold`, `unconfirmedMatchThreshold`, `fuseFirstAssociate`, `useEmbeddings`, `proximityThreshold`, `appearanceThreshold`, `unconfirmedEmbeddingScale` and `outputUnconfirmed` (eyepop-instance#833, eyepop-pipeline#424). `reidModel`, `reidModelUuid`, `maxAgeSeconds` and `agnostic` are shared. Unset, the tracker is the one whose own settings the component sets, and deepsort when it sets neither's; the worker refuses a Pop that sets the other tracker's settings. An unknown tracker raises `ValidationError`. Needs eyepop-worker 4.34.4 or later (eyepop-instance#833, eyepop-pipeline#424); an older worker refuses a Pop that sets any of these.

- **Recording a source to a Dataset API dataset** (AIW-235): every upload and load method takes `dataset`, a `DatasetRecording` (`eyepop.worker.dataset`) with `uuid`, `annotate` and `pop_name` (sent as `popName`; unset members are left out), or a dict of its members, async and sync. The server records the source, for 3600 s unless `media_cache_seconds` says otherwise, and the dataset uploader uploads it to the dataset with its predictions as an auto-annotation. Pipeline mode sends it with `setSource`; a worker session, relayed or not, with the instance's source (the body of a url or asset source, a `dataset` part of an upload), which an instance takes from AIW-229 on. `dataset_status(media_id)` returns a `DatasetStatus` from the pipeline API's `GET /api/v1/media/{mediaId}/dataset` or a session's instance's `GET /media/{mediaId}/dataset`: chunks by state, drops by reason, assets, bytes uploaded, how far predictions are written, and whether it still runs. A group raises `ValueError` before anything is sent, in either mode, and so does `media_cache_seconds` below 600 on any source but an asset. A uuid that is not one, or a `pop_name` outside the Dataset API's tag grammar, raises `ValidationError`. **`DatasetRecordingException`** (`eyepop.exceptions`, a `PipelineCommandException`) is raised, in either mode, when the server refuses the source with `dataset_refused`, `dataset_unavailable` or `dataset_not_configured`, with the `code`, the server's `message` and, on a session, the HTTP `status`; a session asks again after a 503 `dataset_unavailable`, as after any 503, but not after `dataset_refused` or `dataset_not_configured`. A status answer that is not a dataset status raises `MediaReadException`. Pipeline mode needs eyepop-worker 4.34.16 or later with dataset recording configured. Client impact: additive; nothing changes for a caller that does not pass `dataset`.

### Fixed
- **The auto-annotate job docs name the model alias as the API takes it**: `eyepop.person:latest`, not `eyepop/person:latest`, which the Dataset API refuses with `422`.

## [4.7.0] - 2026-12-08

### Added

- **Auto-annotate jobs on the data endpoint** (VREE-364): `create_auto_annotate_job`, `list_auto_annotate_jobs`, `get_auto_annotate_job`, `list_auto_annotate_job_items`, `stop_auto_annotate_job`, `resume_auto_annotate_job`, `delete_auto_annotate_job` and `wait_for_auto_annotate_job`, async and sync, with the types `AutoAnnotateJobCreate`, `AutoAnnotateJobFilter`, `AutoAnnotateJobSort`, `AutoAnnotateJob`, `AutoAnnotateJobItem`, `Page` and the enums `AutoAnnotateJobStatus`, `AutoAnnotateJobStopReason`, `AutoAnnotateJobItemStatus`. Needs a Dataset API with auto-annotate jobs. A job's `annotation_source` is the `source` of the annotations it writes. See the README and `examples/auto_annotate_job.py`.
- **`DataApiError`** (`eyepop.data.data_errors`): the job methods raise it for every non-2xx answer, with `status`, `code` (the API's `detail.code`, e.g. `token_validity_too_short`) and `detail`, instead of `aiohttp.ClientResponseError`.
- **`include_sources` on `get_asset`**, as on `list_assets`: only annotations with these sources, e.g. a job's `annotation_source`.
- **`auto_annotate_job_modified` change events**, with `ChangeEvent.auto_annotate_job_uuid`, reach account and dataset event handlers.

### Deprecated

- `auto_annotate_dataset_version` warns `DeprecationWarning`: use `create_auto_annotate_job`.

### Fixed

- **A data endpoint with an API key got a token for the key's own account, not for `account_id`**: auto-annotate jobs in another account the key can reach were refused with `403 token_account_mismatch`. With `account_id` (or `EYEPOP_ACCOUNT_UUID`) set, the endpoint now asks the compute API for a token for that account, as the worker endpoint does.
- **Events stopped for good when the server closed the events socket cleanly**: the endpoint kept the closed socket, never reconnected, and registering a dataset event handler raised. It now reconnects as after a dropped connection, and (un)subscribing skips a closed socket.
- **Account event handlers were never called**: `add_account_event_handler` registered them, but every account event was dropped. They now receive dataset, workflow and auto-annotate job events.

## [4.6.0] - 2026-12-07

### Changed

- A live upload is not paced unless it says so (AIW-201): new `paced` parameter on `upload` and `upload_stream`, async and sync. Needs eyepop-worker 4.34.0 or later. An older worker paces every live upload unless it is marked real time, and one before 4.31.2 paces every live upload: it refuses `realTime`, so the SDK sends the upload again without it, logs a warning once and leaves it off later live uploads of the endpoint. The pipeline used to pace every live upload to its own timestamps unless it was marked real time, so a camera stream kept every stall in the sender as permanent latency (on opa-u-2, a 2 s stall kept 1.49 s of lag on every later result, to the end of the stream). Client impact:
  - A local file uploaded live (`upload(path, is_live=True)`) keeps playing at its own pace: the SDK sets `paced` for it. `paced=False` sends it unpaced.
  - A stream uploaded live (`upload_stream(..., is_live=True)`) is no longer paced unless you pass `paced=True`. Pass it for a recording you send as live, or it plays as fast as it uploads.
  - `real_time` on `upload_stream` is deprecated and no longer needed: `real_time=True` means unpaced, and a stream with a `real_time` attribute that is `True` (such as `rtsp_relay_stream()`) is still not paced; `real_time=False` on a live upload means paced. `paced=True` without `is_live=True` raises `ValueError`, and so does passing `paced` and `real_time` with the same value (`True` and `True`, or `False` and `False`), which contradicts itself.
  - Pipeline mode sends `"paced": true` with a paced live upload's `setSource`, and `"realTime": true` with any other live upload, so an older pipeline API, which paces a live upload unless told it is real time, does not pace it either. Never both. A pipeline API from before eyepop-instance#856 refuses `paced` (`invalid_request`, `unknown field "paced"`): the SDK sends that upload again without it, and every later paced live upload of the endpoint, and logs a warning once; that pipeline API paces it anyway.
  - A worker session, including local mode against an on-premise instance, sends the query parameter `paced=True` next to `isLive` for a paced live upload, and no longer sends `realTime` (the unreleased change of #354). Needs eyepop-instance#856 and eyepop-pipeline#507; an older instance ignores `paced` and paces every live upload, as before.

## [4.5.1] - 2026-12-06

### Removed

- **`dataset_uuid=` on worker endpoints** (SDK-35): `EyePopSdk.workerEndpoint`, `sync_worker`, `async_worker` and `WorkerEndpoint` no longer take it. It was never officially supported. A worker session sent it as `datasetUuid` on `POST /pipelines`, which eyepop-instance no longer accepts, so it silently wrote nothing; pipeline mode refused it. A caller still passing it now gets `TypeError`. The Data API's `dataset_uuid` arguments are unchanged. `examples/pop_demo.py` loses `--dataset-uuid`.

### Fixed

- **`Pop` rejected 10 of the 12 builtin pops** (#241). The builtin pops carry the legacy `tracing` component, which the worker reads as a tracking component. `Pop` now accepts it as `TracingComponent`, a `TrackingComponent` that keeps its `tracing` spelling when sent back, and `PopComponentType.TRACING` is back.
- **`PopForwardOperator.type` is optional**, as it is on the worker, which forwards the full frame when it is unset. The builtin pops send an operator with only `includeClasses`.

## [4.5.0] - 2026-12-02

### Added

- **`TrackingComponent.predictionHorizonSeconds`**: how long a track the detector lost keeps moving as it last moved; after it the track stands until it is matched again or `maxAgeSeconds` ends it. Unset keeps the worker's default (0.5 s); a negative value raises `ValidationError`. Needs eyepop-worker 4.32.0 or later (eyepop-instance#830, eyepop-pipeline#494); an older worker refuses a pop that sets it.

## [4.4.0] - 2026-12-02

### Added

- **`real_time` on `upload_stream`** (eyepop-pipeline#480), async and sync: a live upload (`is_live=True`) sent as it is captured, such as a camera's live MPEG-TS, says so and the pipeline does not pace it to its timestamps again. Paced, one sender stall stayed on the stream's latency for good (a 0.5 s stall left every later frame 0.5 s late). Unset it is off, except for a stream with a `real_time` attribute that is `True`: `eyepop.relay.RtspRelayStream` now has one, so a relayed camera is marked by default. `real_time=True` without `is_live=True` raises `ValueError`. Pipeline mode sends it as `"realTime": true` with the live upload's `setSource`; it needs eyepop-worker 4.31.2 or later. An older pipeline API refuses the member (`invalid_request`, `unknown field "realTime"`): the SDK sends that upload again without it, and every later live upload of the endpoint, and logs a warning once. A worker session does not send it.

### Changed

- **A chunked upload reads nothing of its stream before the pipeline API's `send`.** Before, the first piece was read as soon as the `setSource` went out, and lost if the source was refused.

## [4.3.0] - 2026-12-01

### Fixed

- **`InferRuntimeConfig` keeps keys it does not declare** (BUG-332). Its docstring said extra keys were accepted, but they were dropped silently; they are now sent as given and readable via `model_extra`.

### Changed

- **`EYEPOP_SECRET_KEY` is no longer documented as a credential.** It is not supported: use an `eyp_...` API key as `EYEPOP_API_KEY`. With the default compute URL the SDK already rejects a secret key (`Compute API endpoint ... requires EYEPOP_API_KEY`); it is only exchanged when `EYEPOP_URL` names a web-api that serves `POST /authentication/token`, which eyepop-web-api#464 removes along with `POST /events` and `/api/v1/api-keys`. Documentation only: the `secret_key` option is still in the code.

### Added

- **`InferRuntimeConfig.reasoning_effort`** (BUG-332): `"low"`, `"medium"` or `"high"`, how long gpt_6_astra or gemini_4_argon reasons before it answers; unset uses the model's default (medium), anything else raises a `ValidationError`. **`InferRunInfo.reasoning_tokens`** reports the part of `output_tokens` spent reasoning. Both need eyepop-vlm#522 on the remote workers; older workers ignore the effort and report no reasoning tokens.
- **Source outputs** (AIW-194, eyepop-instance spec 027). Every upload and load method, async and sync, takes `outputs`, a list of `Output` models (or dicts of the same camelCase members) naming where the source's results go besides the caller, and `events`, the prediction events the caller itself gets back. `eyepop.worker.outputs` has `Output`, `WebhookTarget`, `MqttTarget`, `NatsTarget`, `OutputBatch`, `OutputRetry`, `OutputEvent` and `OutputFormat`. Pipeline mode sends both with `setSource` and takes webhook outputs and the events `prediction.made`, `prediction.tracked`, `prediction.selected` and `stream.status_changed` only. A worker session on an instance sends them top-level in a url or asset source's body, and also takes MQTT, NATS and stdout outputs; an upload there has no source definition, so `outputs` or `events` on it raises `ValueError`. What the server refuses raises before anything is sent: `prediction.made` with `prediction.tracked`, a webhook url that is not http(s) with a host, durations that are not Go durations or out of range, two outputs with one name, a caller event that is not a prediction event, and still images whose `events` lack `prediction.made`. Needs eyepop-worker 4.26.2 or later.
- **Relayed pipelines** (AIW-194, eyepop-instance ADR-0034). `relay=True` on `sync_worker()`, `async_worker()`, `workerEndpoint()` and `WorkerEndpoint`, in local mode, starts the endpoint's pipeline on the on-premise instance with `POST /pipelines {"pop": ..., "relay": true}`: the instance runs the pop in the cloud and its predictions come back through the instance, in prediction version 4 (`PredictionVersion.V4`). It needs a pop and an instance without a fixed pop; `set_pop()` starts another relayed pipeline instead of changing the pop in place. `relay=True` in pipeline mode or against a cloud endpoint, a relayed source that asks for another prediction version, and `media_cache_seconds` on a relayed source raise `ValueError`.
- **`Prediction.backlog`**: `true` on the predictions of a relay's caught-up backlog, absent otherwise.

## [4.2.0] - 2026-11-24

### Added

- **A source can be scaled down to a target resolution** (AIW-190). Every upload and load method takes `target_resolution=TargetResolution(width=..., height=...)`, sent as `targetResolution` in session and pipeline mode, and as a multipart part on uploads. The worker scales the video, or a group's images, down to fit inside the box after `fps` and motion detection, keeping the aspect ratio and never scaling up. Each side must be a whole number from 64 to 16384; anything else raises a `ValidationError`. Needs a worker with the matching eyepop-pipeline; an older one ignores it.

## [4.1.3] - 2026-11-23

### Changed

- **A video chunking out of range is refused in the SDK** (VREE-352). `InferenceComponent.videoChunkLengthSeconds` must be above 0 and `videoChunkOverlap` below 0.5, both finite; the worker now refuses anything else, so the SDK raises a `ValidationError` before sending it. A negative overlap leaves that share of the chunk length out between chunks.

### Added

- **A source sets its own chunking.** `ComponentParams(componentId=..., values={"videoChunkLengthSeconds": 4, "videoChunkOverlap": 0.25})` overrides the Pop component's chunking for that source, under the same names; invalid values raise a `ValidationError`. The overlap now takes effect in the worker: overlap x repeats the last x of each chunk at the start of the next, so about 1 / (1 - x) of the frames are processed and billed. The params `video_chunk_length_ns` and `video_chunk_overlap` are deprecated in favour of the component attributes.

## [4.1.2] - 2026-11-23

### Fixed

- **Local mode reaches an on-premise instance again.** Since 4.0.0, pipeline mode is the default, and `is_local_mode=True` (or `EYEPOP_LOCAL_MODE=true`) alone connected to a pipeline API on `http://127.0.0.1:9002`, which an on-premise instance does not serve: it failed with `Cannot connect to host 127.0.0.1:9002`. Local mode is now a worker session on the instance at `http://127.0.0.1:8080` unless pipeline mode is said so: `is_pipeline_mode=True`, `EYEPOP_PIPELINE_MODE=true`, `pipeline_api_url` or `EYEPOP_ENV=local` still reach a local pipeline API as before. `is_pipeline_mode=False` keeps working.

## [4.1.1] - 2026-11-23

### Fixed

- **An on-premise instance no longer warns that worker sessions are deprecated.** `is_local_mode=True` with `is_pipeline_mode=False` (or `EYEPOP_LOCAL_MODE=true` with `EYEPOP_PIPELINE_MODE=false`) is how an instance is reached, so it gets no `DeprecationWarning`; a worker session in EyePop's cloud still does.

## [4.1.0] - 2026-11-20

### Added

- **`pipeline_api_url`** on `sync_worker()`, `async_worker()` and `workerEndpoint()` (and `WorkerEndpoint`), and **`EYEPOP_ENV`**, as in the Node SDK. In pipeline mode `eyepop_url` stays the compute API that mints the token, and `pipeline_api_url` names the pipeline API, so `/v1/configs` is not asked. `EYEPOP_ENV` picks both: `staging` (`pipeline.staging.eyepop.xyz`, `compute.staging.eyepop.xyz`), `production` (`pipeline.eyepop.ai`, `compute.eyepop.ai`), or `local` (local mode on `http://127.0.0.1:9002`). `local` is local mode whenever no compute API is named (a `pipeline_api_url` alone does not name one), so no key goes to a compute API. A compute API named by `eyepop_url` or `EYEPOP_URL` means `EYEPOP_ENV` is not read: that compute API names the pipeline API in its `/v1/configs`, unless `pipeline_api_url` is given, so a token minted by one environment never goes to another's pipeline API. `pipeline_api_url` wins over `EYEPOP_ENV`. An unknown `EYEPOP_ENV` raises `ValueError` in pipeline mode only when it is read; a worker session ignores it, and raises `ValueError` for a `pipeline_api_url`. Unset, the compute API names the pipeline API as before.
- **`EyePopSdk.sync_data()` and `EyePopSdk.async_data()`**, the Python-style names for the Data API endpoint, beside `sync_worker()` and `async_worker()`. They take what `dataEndpoint()` took, without `is_async`.

### Deprecated

- **The camelCase endpoint constructors.** `EyePopSdk.dataEndpoint()` now warns with a `DeprecationWarning` (it still works; `is_async=True` is `async_data()`, the default is `sync_data()`), as `EyePopSdk.workerEndpoint()` already did. The README, docs and examples use the new names. The errors a sync endpoint raises for a callback now name `async_worker()` and `async_data()`.

## [4.0.0] - 2026-11-20

### Changed

- **Breaking: pipeline mode is the default for worker endpoints.** `EyePopSdk.sync_worker()`, `async_worker()` and `workerEndpoint()` run their jobs on the pipeline API unless `is_pipeline_mode=False` is passed or `EYEPOP_PIPELINE_MODE` is `false`, `no` or `0`; the argument wins over the environment. Pipeline mode refuses what only a worker session has, so a caller that passes `secret_key`, a `pop_id` other than `"transient"`, `session_uuid`, `session_name`, `pipeline_image`, `pipeline_version`, `dataset_uuid` or `job_queue_length` above 256, or has `EYEPOP_SESSION_UUID` or an `EYEPOP_POP_ID` other than `transient` set, now gets a `ValueError` at construction. Such a caller opts out with `is_pipeline_mode=False` or `EYEPOP_PIPELINE_MODE=false`. Pipeline mode sets no pop unless `pop=` is passed or `set_pop()` is called, and a job submitted with no pop raises `ValueError` instead of ending with no result, which is what the pipeline API does with a source it has no pop for. `WorkerEndpoint` itself still defaults to `is_pipeline_mode=False`.
  - **Local mode follows the default.** `is_local_mode=True` or `EYEPOP_LOCAL_MODE=true` now talks to the pipeline API on `http://127.0.0.1:9002` instead of the worker on `8080`. Pass `is_pipeline_mode=False` to keep the worker.
  - **`https://api.eyepop.ai` is gone as a default.** A worker session or a `dataEndpoint()` opened with only an `access_token` and no `eyepop_url` (or `EYEPOP_URL`) now defaults to `https://compute.eyepop.ai`, like every other caller; the host `api.eyepop.ai` no longer exists. A worker session on the Compute API still needs an API key, so a token alone there raises `ValueError`; pipeline mode takes the token as given.
  - **A caller whose only credential is `EYEPOP_SECRET_KEY` in the environment** gets a `KeyError` at construction, not a `ValueError`: pipeline mode takes an API key or an access token. It opts out the same way.
  - **Deprecated: the worker session.** `workerEndpoint()` (so `sync_worker()` and `async_worker()`) warns with a `DeprecationWarning` when it opens one, with `is_pipeline_mode=False` or `EYEPOP_PIPELINE_MODE=false`. The warning names the caller's line. Python shows a `DeprecationWarning` only for code in `__main__` unless a filter says otherwise (`-W default`, or pytest). Pipeline mode is the replacement; there is no removal date yet.
  - The README, the gitbook docs, the SDK skill and the examples show the pipeline-mode form; `examples/pop_demo.py` opts out because it takes a session and a dataset, and `examples/upload_image_timing.py` asks for 256 queued jobs, the most pipeline mode takes.

## [3.30.0] - 2026-11-19

### Added

- **Pipeline mode records to the media cache** (eyepop-instance spec 024, AWSU-342). A job's `media_cache_seconds` is now sent to the pipeline API, which takes it from eyepop-worker v4.20.6 on, and no longer warns. A source that records gets a `mediaId` in its `start`, which the job keeps as `WorkerJob.media_id` (and `SyncWorkerJob.media_id`): an opaque string to pass back unchanged to read the recording. It is None until the source started and for a source that does not record; a session sets it too (below). A group with `media_cache_seconds` or `media_cache_reencode` raises `ValueError` in pipeline mode, since a group is still images and is not recorded.
- **`media_cache_reencode`** on every job method (keyword-only), in both modes: the source is recorded re-encoded from its decode, with a keyframe every 2 s, for a camera that sends keyframes too rarely. On a session it is sent for a url or an asset; a session's upload routes do not take it, so for an upload it warns and has no effect.
- **`WorkerJob.warnings`** (and `SyncWorkerJob.warnings`): the pipeline API's `warning` messages about a source in pipeline mode (and on a session, below), in order, each a dict with its `message` and its `info` (`code`, `level` and details). Each is also logged at `WARNING` on `eyepop`. The pipeline API sends one when a source that records goes more than 10 s without a keyframe (`media_cache_gop_too_long`, with `gap_ms` and `threshold_ms`); the source runs on, and `media_cache_reencode` avoids it. The SDK used to drop these messages.
- **Reading a recording by its mediaId** (eyepop-instance spec 025, AIW-188), in both modes:
  - `WorkerEndpoint.media_range(media_id)` returns `(start_ns, end_ns)`, what the media cache still holds.
  - `WorkerEndpoint.media_frame(media_id, timestamp_ns, *, bbox=None, max_width=None, max_height=None, png=False, wait_ms=None)` returns the frame at a prediction's timestamp as JPEG bytes (PNG with `png=True`), cropped to `bbox` (`(x, y, width, height)` in the frame's pixels, sent as the smallest box of whole pixels that holds it) and fit to `max_width`/`max_height`.
  - `WorkerEndpoint.media_clip(media_id, start_ns, end_ns, *, mode='exact', wait_ms=None)` returns a `MediaClip` (`eyepop.worker.media`) that streams an MP4: `async for chunk in clip`, `await clip.read()`, `async with`. It has the clip's real bounds, `start_ns` and `end_ns`, and `milli_compute_units`, the price the pipeline API put on it, None when the answer carries none.
  - `WorkerJob.media_frame(prediction, obj=None, ...)` reads the frame a prediction was made on with the job's `media_id`, the prediction's `timestamp` and the object's box; it raises `ValueError` when the job has no `media_id`.
  - The sync endpoint and job have the same methods; a sync clip (`SyncMediaClip`) iterates, reads and closes in the endpoint's thread.
  - A session's endpoint reads from its instance (`GET /media/{mediaId}/...`, its own session's recordings only), a pipeline endpoint from the pipeline API (`GET /api/v1/media/{mediaId}/...`, every recording of the token's account, a session's too once its instance is gone), with the endpoint's own credential.
  - A `425 media_not_yet_available`, and a `503 overloaded` from the pipeline API's limiter (which reads pass as sockets do), is asked again after its `Retry-After` for up to `max_retry_time_secs` (30 s); each retry, its answer and a refusal's body, is bounded by what is left of that time, and the last refusal is raised when it runs out. A clip's streaming is not bounded by it. Any other refusal raises the new **`MediaReadException`** with `status`, `error`, `reason`, `message` and `retry_after`.
  - Needs eyepop-instance with spec 025 (eyepop-instance #723 to #725) on the instance or the pipeline API.
- **A session job gets its `media_id`** from the `recording` event that opens a recording source's result stream (`{"event": {"type": "recording", "mediaId": "v2...."}}`), from an instance with spec 025; before, `media_id` was set in pipeline mode only.
- **A session job keeps the pipeline's `warning` events** on `WorkerJob.warnings` and logs each at `WARNING` on `eyepop`, as pipeline mode does; `predict()` still skips them.

## [3.29.2] - 2026-11-19

### Changed

- **Pipeline mode waits for capacity instead of failing.** A pipeline API at capacity refuses a new socket with HTTP 503 or 429 (a new GPU node takes minutes to arrive). The SDK waits the `Retry-After` seconds the answer names (at least 1, with 0 to 50 % more so that sockets do not retry in step, and a repeated one growing by half each time up to 10 s), else a jittered backoff of 1, 2, 4, 8 and 10 s, for up to `EYEPOP_PIPELINE_WAIT_TIMEOUT` seconds (`pipeline_wait_timeout` in `eyepop.settings.settings`; `0` does not wait). The first wait is logged at `WARNING` on `eyepop.requests`, each retry at `DEBUG`. What this changes for a caller:
  - The default wait for a refused socket goes from 30 s (`max_retry_time_secs`, for a 503 with `Retry-After` only) to 600 s. A script or a test suite that should fail fast sets `EYEPOP_PIPELINE_WAIT_TIMEOUT=0` or a few seconds.
  - A 429 is retried too, and a 503 without `Retry-After`; before, both raised at once.
  - A socket that stayed refused raises `PipelineOverloadedException`, not `aiohttp.ClientResponseError`. It is not an `aiohttp.ClientError`, so `except aiohttp.ClientResponseError` and `.status` checks for 429 or 503 miss it, also with the option at `0`; the refusal is its `__cause__`.
  - `disconnect()` and the end of `async with` end a wait at once with `PipelineSocketClosedException`, and cancelling a job ends its own wait and lets go of the send lock. Jobs queued behind a wait that gave up fail with the same error (and its own `waited_secs`, 0 when that wait did not wait) at once, instead of one wait each. A queue of any length fails at once, since only the sends already queued when the wait gave up fail with it; a job submitted after the give-up tries and waits for itself, since capacity may be back; a socket that opens, `connect()` and `disconnect()` clear it.
  - A 401 still exchanges the API key once more, now only for the next try. Any other status still raises at once.

### Added

- **`PipelineOverloadedException`**, a `PipelineCommandException` with `error == 'overloaded'` and `waited_secs`. It is raised for a socket that stayed refused, and when a live source is refused `overloaded` twice, which raised a plain `PipelineCommandException` before; code that catches that still works, and now also catches the refused socket. Tell them apart with `isinstance(e, PipelineOverloadedException)` and `waited_secs`.

### Fixed

- `WorkerJob.predict()` on a worker session skips an event line it does not know instead of raising `AttributeError: 'str' object has no attribute 'get'`. A session forwards the pipeline's events as `{"event": "<type>", ...}`, and `predict()` handled that form only for `error`: a v4 source's `start`, `eos`, `usage`, or the `warning` that eyepop-worker v4.19.11 adds (a long gap between keyframes in a recorded camera), ended the caller's loop. Only an error ends it now, in either form. Pipeline mode was not affected (eyepop-instance#699).

## [3.29.1] - 2026-11-17

### Fixed

- An API key is exchanged for a token for the account the caller chose (AWSU-340). `account_uuid` (or `EYEPOP_ACCOUNT_UUID`) is now sent to compute-api's `POST /v1/auth/authenticate`, so in pipeline mode a user who belongs to several accounts gets a token naming the chosen account, and the pipeline API bills that account. Before, the exchange named no account, so such a user's pipeline usage was billed to their key's account or, for a key that names none, to no account at all.

## [3.29.0] - 2026-11-17

### Added

- **An event classification task** (VREE-347): `AutoAnnotateTask.event_classification`, for `InferRequest` and user-defined VLM abilities. It answers which prompts' events (an action, an activity, something that happens) take place in one video or video chunk, returned as `classes`. It runs on `qwen3` only; the Dataset API refuses an event ability on `gpt_6_astra` or `gemini_4_argon`, and vlm-server answers such a request with a 400. A task ability may set `video_chunk_length_ns` only for this task.
- **A task takes optional `instructions`** (VREE-347): `InferRequest`, `VlmAbilityCreate`, `VlmAbilityUpdate` and `VlmAbilityResponse` have `instructions`, the caller's own instructions for the task, added after the worker's. They refine what the model looks at, such as "The camera captures an entire ferry terminal, focus on the main booth area and ignore adjacent roads and traffic.", not the shape of the answer.
  - They take 1 to 2000 characters (`MAX_TASK_INSTRUCTIONS_LENGTH`), and only with a `task`: `InferRequest` and `VlmAbilityCreate` raise a `ValidationError` for `instructions` without one. `VlmAbilityUpdate` may change `instructions` alone.
  - They need eyepop-vlm with VREE-347 (eyepop-vlm#512) and a Dataset API that stores them; an older one ignores them.

## [3.28.0] - 2026-11-12

### Added

- **Pipeline mode sends motion detection and the video mode** (BUG-327, AWSU-317). `motion_detect` on `upload`, `upload_stream`, `load_from` and `load_asset` goes out with the source's `setSource` as `motionDetect`, `motionSensitivity`, `motionThreshold`, `motionGap`, `motionGridX` and `motionGridY`, as on a worker session; it was dropped with a warning. `video_mode` on `upload` and `upload_stream` goes out as `videoMode` (`buffer` or `stream`); unset, the pipeline API buffers a video upload that is not live. Both need a pipeline API on eyepop-worker 4.15.0 or later, which refuses neither; an older one answers such a `setSource` `invalid_request`, which raises `PipelineCommandException`.
  - Motion detection on a group raises `ValueError` when the job is submitted, before anything is sent, as the pipeline API refuses it for a group. No public group method takes `motion_detect`.
  - `video_mode` on a source that is not one upload still warns once per endpoint and is not sent, as the pipeline API takes it with an upload only. `media_cache_seconds` still warns and is not sent.

### Fixed

- **An upload that ends early no longer holds up every later chunked upload on its socket in pipeline mode.** When a source ended while its chunked upload was sending, failed or stopped, the SDK sent no `uploaded` for it, and a pipeline API that keeps such an upload at the head of the socket's upload line until its `uploaded` gave no later upload its `send`: the next upload on that socket hung. The SDK now sends `uploaded` for the upload, or the group member, that got its `send` and was not complete when the source ended or its job was cancelled. A `send` that arrives for a source whose job already let go of it, such as one that crossed a cancelled job's `stopSource`, is answered `uploaded` at once. A pipeline API that already let the upload go may answer it with an error under the source's id, which fails nothing.

## [3.27.0] - 2026-11-09

### Added

- **A user-defined VLM ability names its model with `model`**: `VlmAbilityCreate`, `VlmAbilityUpdate` and `VlmAbilityResponse` have `model`, a `VlmModel` (`qwen3`, `gpt_6_astra` or `gemini_4_argon`). An ability that names neither `model` nor `worker_release` runs on `qwen3`.
  - `VLM_MODEL_WORKER_RELEASES` maps each model to the worker release that runs it (`qwen3_instruct`, `gpt-6-astra`, `gemini-4-argon`), and `DEFAULT_VLM_MODEL` is `qwen3`. `normalize_worker_release`, `model_for_worker_release` and `resolve_worker_release(model, worker_release)` turn a release into its model and back; the Dataset API uses them too.
  - `VlmAbilityResponse.model` is `None` for an ability whose worker release is no model's. From a Dataset API that does not send `model` yet, the SDK derives it from `worker_release`; a model this SDK does not know reads as `None`.
  - Until the next major version, a create or update with `model` also sends the model's `worker_release`, so it works against a Dataset API that still requires `worker_release`.

### Deprecated

- **`worker_release` of a VLM ability**, in favor of `model`. It is optional now, and `create_vlm_ability` and `update_vlm_ability` warn with a `DeprecationWarning` when it is set. It is still accepted when it names one of the three releases, in any case and with `_` or `-` (`qwen3-instruct` is `qwen3_instruct`). `VlmAbilityCreate` and `VlmAbilityUpdate` raise a `ValidationError` for any other release, and when it names another model than `model`.

## [3.26.0] - 2026-11-08

### Added

- **User-defined VLM abilities take an auto-label task**, like `InferRequest` since 3.25.5: `VlmAbilityCreate`, `VlmAbilityUpdate` and `VlmAbilityResponse` have `task` (`AutoAnnotateTask.object_detection` or `image_classification`) and `prompts` (a list of `AutoAnnotatePrompt`, `{label, prompt}`).
  - An ability is free-form or a task. A free-form ability needs `text_prompt` and may have `transform_into` and `response_schema`, as before. A task ability needs `task` and at least one prompt; the worker derives the prompt and output schema from them, so `text_prompt`, `transform_into` and `response_schema` must stay unset. `VlmAbilityCreate` raises a `ValidationError` for any other combination, and `VlmAbilityUpdate` for a patch that sets a task with one of those fields or empties `prompts`.
  - `VlmAbilityCreate.text_prompt` is optional and `transform_into` may be `None`: a task ability has neither, and does not send them. A free-form ability still defaults `transform_into` to an empty `TransformInto`.
  - A task ability without an explicit `config.max_new_tokens` leaves the limit to the worker, as a task `InferRequest` does.
  - The Dataset API stores and runs the two fields from eyepop-api-data#671 on; an older Dataset API ignores them.

## [3.25.10] - 2026-11-07

### Fixed

- **`eyepop.data.mflops` counts models it refused or ran out of memory on.** A staging backfill of the standard models left 10 without a value:
  - ONNX Runtime's fused `com.microsoft` `Gelu`, `FastGelu`, `BiasGelu` and `QuickGelu` cost one FLOP per output element, like ONNX's own `Gelu`. Other `com.microsoft` operators are still refused. PARSeq (`eyepop.text.recognize.*`) now counts: 6,019 MFLOPs.
  - `Einsum` costs two FLOPs per combination of its equation's indices, an ellipsis broadcasting like the operands; one operand costs one FLOP per combination when it sums an index, nothing when it only transposes. SAM3's segment decoder now counts: 426,235 MFLOPs.
  - The weights stay on disk while counting (in a temporary directory under `TMPDIR`): shape inference needs only their shapes, and the run reads them from the file. The count held the weights several times over, so the 1.3 GB metric depth models peaked at 10 GB and failed under the backfill's 8 GiB; they now count at 3 to 4 GB. SAM3's image encoder drops from 7.1 to 5.6 GB. A model above protobuf's 2 GB limit counts too.

## [3.25.9] - 2026-11-07

### Added

- **`eyepop.data.mflops` counts a model's MFLOPs for its ability's `mflops_per_invocation`**, behind the new `admin` extra (`pip install eyepop[admin]`, which brings onnx, onnxruntime and tflite). Whoever publishes a model's default export calls `with_mflops(root, model)` before uploading the export's `ability.json` or `model.json`. The worker's pipeline adds the value to its usage for every run of the model, and the pipeline API turns that usage into milli compute units. dataset-api copies the value into the model's other exports (optimized, quantized, compiled).
  - It counts an ONNX model at the input size its root file declares, and a TensorFlow Lite model at the sizes it stores. The format is told apart by the model's contents, so an ONNX asset of a `ModelLess` export counts too. The model is a path or its bytes.
  - A matrix product or convolution costs two FLOPs per multiply-accumulate; an elementwise operation costs one per output element.
  - Where ONNX shape inference stops, as behind an `If` or a `NonZero`, the model runs on the CPU with random inputs. The run reports the shapes where inference stopped, and the values of the graph's small integer tensors, which become constants. One run usually resolves a model and holds little more than an ordinary run of it: SAM3's image encoder counts in 26 s at 6.8 GB.
  - A root file that already declares the value keeps it. A model that cannot be counted (an input dimension the root file does not declare, a file that is no ONNX or TensorFlow Lite model) is logged and leaves the root file as it is; the pipeline then falls back to its default.

## [3.25.8] - 2026-11-06

### Fixed
- A `Contour` without `cutouts` is read as a contour without holes. `cutouts` was required, so a prediction from an ability that leaves the field out when a contour has no holes, such as `eyepop.sam3.contour`, failed validation: the Dataset API's auto-annotate preview answered 502 "unusable prediction ... contours.0.cutouts Field required".

## [3.25.7] - 2026-11-06

### Fixed

- `set_pop()` on a transient compute session stops the pipeline it replaces (AWSU-331). The session gives the new pop a pipeline of its own, and the old one used to keep running until the session ended, with its models still loaded: a session that switched through several model pops ran out of GPU memory. The old pipeline is deleted before the new one is requested, so its memory is free for the new pop's models; a failed delete is logged and does not fail `set_pop()`.

## [3.25.6] - 2026-11-05

### Added

- Compute units (AWSU-324). They report what remote calls used, such as a VLM ability's calls to vlm-server, which bills them to the caller; they are informational here.
  - `WorkerJob.milli_compute_units` in pipeline mode: the source's running total from the pipeline API's `usage` messages while it runs, and its total from `end` once it ended, also when it failed. `None` until the pipeline API reports any; a local model reports none.
  - `Prediction.compute_units` (whole units) and `Prediction.milli_compute_units`, which a parsed prediction used to drop.
  - `InferJob.milli_compute_units`: what vlm-server billed for the inference, read from `milli_compute_units` or its older name `compute_units`; 0 on a cache hit.

## [3.25.5] - 2026-11-04

### Added
- `InferRequest.task` (`AutoAnnotateTask.object_detection` or `image_classification`) and `InferRequest.prompts` (a list of `AutoAnnotatePrompt`, `{label, prompt}`) for vlm-server's auto-label tasks (eyepop-vlm v3.14.0 / server v2.8.0, AWSU-324).
  - The worker derives the prompt and output schema from the task, so `text_prompt`, `transform_into` and `response_schema` must stay unset. The server rejects them with 422.
  - Object detection returns `objects`, image classification `classes`, labeled with the prompts' labels. A task takes one image.
  - Worker releases that run tasks: `qwen3-instruct` (local Qwen), `gpt-6-astra` (OpenAI) and `gemini-4-argon` (Gemini on Vertex AI).
  - A task request without an explicit `config.max_new_tokens` no longer sends the 200-token default, which would cut off a detection answer; the worker's own default applies. Plain requests still send 200.

## [3.25.4] - 2026-10-30

### Fixed
- Selected predictions arrive on an endpoint that does not know its Pop: a persistent deployment attached by session UUID, or an on-premise instance in local mode without a pop. Every endpoint now asks for prediction version 3, where it used to ask for it only when the Pop it was given had a select forward and asked for version 2 otherwise. `DEFAULT_PREDICTION_VERSION` is `V3`.

### Changed
- In pipeline mode, an endpoint runs its jobs on up to 4 sockets (`EYEPOP_PIPELINE_SOCKETS`) instead of one. A socket's pipeline plays its sources one after another, so one socket of 704-pixel images ran `common-objects.large` at about 30 images per second on a staging T4 with the GPU about a third busy; 4 sockets ran about 89 with the GPU 98 percent busy (2026-10-29). A new socket opens only while every open one has a source, with the pop set on it, and each job goes on the socket with the fewest open sources, so jobs run one after another still use one socket. When the pipeline API refuses another socket, the job goes on an open one instead of waiting, and the endpoint asks again only 10 s later. A live source goes on an idle socket or a new one, which `EYEPOP_PIPELINE_SOCKETS` does not count, and no other job is sent on a socket that has one, so images no longer queue behind a camera that never ends and a camera refused `overloaded` takes no other source down with its socket. `set_pop` sets the pop on every open socket. Jobs still go out in submission order, but a job on a less busy socket may finish before an earlier one.

### Fixed
- In pipeline mode, a source the pipeline API refuses `queue_full` goes again once another source on the socket ended, instead of failing its job. The socket holds at most 256 open sources and 32 MiB of images sent in one message (eyepop-instance `image-max-bytes`); with images of about 600 KiB, about 53 fit, so a batch of 500 images on one endpoint lost 36 to 324 of them per batch on staging (2026-10-29). A refused source may now go after jobs submitted later. A `queue_full` refusal with none of the endpoint's other sources open on the socket still fails the job, since no end would make room.

## [3.25.3] - 2026-10-30

### Changed
- **Breaking**: `Prediction.meshs` and `PredictedObject.meshs` are renamed `meshes`, and serialize as `meshes`, matching the key the worker now sends. Validation still reads `meshs`, so predictions from an older worker and annotations stored with the earlier spelling keep their meshes.

## [3.25.2] - 2026-10-30

### Fixed
- Local mode without a pop runs on the on-premise instance's own pipeline. The endpoint dropped that pipeline because it had not created it, then tried to create one of its own on the first job, which the instance refuses with `409 pop_fixed` because it serves one fixed pop. It now keeps the instance's pipeline and leaves it running on disconnect, and reads the pipeline's pop as unknown when the instance reports it with no components.
- Local mode without a pop reads the instance's session on every reconnect, so after a 404 the endpoint finds the instance's current pipeline instead of retrying the one it knew.
- Disconnecting no longer waits forever on a live job (`is_live`, or an `rtsp://` or `rtmp://` URL) when the endpoint leaves the pipeline running: local mode without a pop, and persistent deployments. It cancels its own live jobs, which stops their sources; finite jobs still finish first, and the pipeline and other clients' jobs are left alone.

### Changed
- The local mode docs no longer pass a pop: the instance's pop is chosen with `eyepop instance init` or `eyepop instance set`.

## [3.25.1] - 2026-10-30

### Fixed
- `pip install eyepop` works on Python 3.14. The `pyarrow` cap is raised from `<22` to `<27`; pyarrow 21 has no Python 3.14 wheel, so the install fell back to building it from source and failed.
- The `test` extra caps `aiohttp` below 3.14. aioresponses 0.7.9, the latest, cannot build an aiohttp 3.14 response, which failed 111 tests on a fresh install. The SDK itself is unaffected.
- The `readline()` regression test accepts `LineTooLong`, which aiohttp 3.13.5 raises for an oversized line where earlier versions raised `ValueError`.

## [3.25.0] - 2026-10-21

### Added
- Pipeline mode (SDK-24): `is_pipeline_mode=True` on `EyePopSdk.sync_worker()`, `EyePopSdk.async_worker()` and `EyePopSdk.workerEndpoint()`, or `EYEPOP_PIPELINE_MODE=true`, runs a worker endpoint's jobs on the pipeline API's socket (eyepop-instance spec 019) instead of a worker session. The endpoint is the same `WorkerEndpoint` with the same methods; only its backend differs. The compute API's `/v1/configs` names the pipeline API (`pipeline_api_url`). One socket per endpoint: the pop goes as `setPop`, each job as one `setSource` in submission order, files up to 8 MiB in one message and larger files, streams and live uploads in chunks under the server's credit, and groups as one `group` source. An API key is exchanged at the compute API and never reaches the pipeline API. The README's "Pipeline mode" section lists what the mode supports, and what it refuses or does not send yet (AWSU-316, AWSU-317). `examples/pipeline_mode.py` runs it.
- In pipeline mode, cancelling a job sends `stopSource` for its source (eyepop-instance spec 019 User Story 7, stop one source), so a cancelled live source stops on the pipeline instead of running until the socket closes. A pipeline API from before `stopSource` answers it `unknown_command`, which is logged at debug and changes nothing else.
- `WorkerEndpoint.backend`, what runs the endpoint's jobs: a `SessionBackend` (a worker session, as before) or a `PipelineBackend` (the pipeline API).
- `PipelineSocketClosedException`, `PipelineCommandException` and `PipelineSourceException` in `eyepop.exceptions`, raised by pipeline mode jobs.
- `EYEPOP_COMBINED_UPLOAD_MAX_BYTES` and `EYEPOP_PIPELINE_HEARTBEAT_SECS` settings for pipeline mode.

### Changed
- `WorkerEndpoint` keeps the public methods and hands each job to its backend. The worker session code (its config, pipeline creation, the `pipeline_*` routes and how each job is posted) moved into `SessionBackend` unchanged; `worker_config`, `is_dev_mode` and `load_balancer` are now attributes of the session backend, not of the endpoint.
- A `WorkerJob` carries a `WorkerSource`, what it runs, in place of the job subclasses (`_UploadFileJob`, `_LoadFromJob` and the others), which are removed.
- `job_queue_length` on the worker factories defaults to `None`: 1024 for a worker session, as before, and 256 in pipeline mode, which refuses more.

## [3.24.0] - 2026-10-12

### Added
- The `select_crop` and `select_full` forward operators (AWSU-245), with `PopSelect`, `SelectMode` and a `SelectForward(...)` helper. On a tracking component's forward they pick each track's most relevant detection and run the targets once on the past frame it was seen in: on a crop of it (`select_crop`) or on that whole frame (`full=True`, `select_full`). `relevancyModel`, `minTrackLengthSeconds` and `intervalSeconds` decide what is relevant and when a selection is reported. Until now `Pop(...)` rejected a Pop with either operator, so a worker running such a Pop could not be used from the SDK at all. The rules the worker applies (a select block for a select operator and only there, crop options only on `select_crop` and without `maxItems`) are checked as the Pop is built.
- `Prediction.selected`, set on a selected prediction: the targets' results for one selection. It arrives late, carries the past frame's `timestamp`, and its object's `trackId` links it to that track's live predictions.
- `PredictionVersion.V3`, the prediction version that carries selected predictions. An endpoint asks for it whenever its Pop has a select forward and keeps asking for `V2` otherwise, so a worker that does not know `V3` is never sent it.
- `pop_demo.py --pop face-select`, one face per person track. The demo no longer draws a selected prediction as the last frame.

## [3.23.0] - 2026-10-12

### Added
- `classes` on `InferenceComponent` (AWSU-310, inference component `classes` attribute): the class labels to restrict the component's predictions to, e.g. `InferenceComponent(ability="eyepop.common-objects:latest", classes=["person", "car"])`. The worker drops every other class before `topK`. A label the ability does not have makes the Pop invalid. The model forbids unknown fields, so until now a Python caller could not send it.

## [3.22.0] - 2026-10-07

### Added
- `account_id` on `EyePopSdk.sync_worker()`, `EyePopSdk.async_worker()` and `EyePopSdk.workerEndpoint()`, read from `EYEPOP_ACCOUNT_UUID` (or the deprecated `EYEPOP_ACCOUNT_ID`) when not given - the same name and environment `dataEndpoint()` already uses (BUG-295). A worker sends it as `account_uuid` when it creates its compute session, and reuses only a transient session that runs for that account. The compute API is about to refuse `POST /v1/sessions` with HTTP 400 `VAL_001` when it cannot derive the account from the caller's credential, and until now a worker had no way to name one, so such a caller could not open a session at all. Unset, nothing changes: no `account_uuid` is sent and any transient session may be reused, as before.
- A refused session create now reports the compute API's own reason, for instance `account_uuid is required: it could not be derived from the caller's credential`, in the `ComputeSessionException` it raises. It used to carry only the HTTP reason phrase, such as `Bad Request`, which said nothing about what to fix.

### Removed
- `eyepop.compute.responses.ComputeApiSessionRequest`, which nothing used and which declared `account_uuid` required when the compute API treats it as optional.

### Changed
- `EyePopSdk.dataEndpoint()` reads the account from `EYEPOP_ACCOUNT_UUID`, the name every other EyePop tool uses. It used to read only `EYEPOP_ACCOUNT_ID`, so an environment set up for the CLI or the `eyepop-testing` fixtures gave the SDK no account.

### Deprecated
- `EYEPOP_ACCOUNT_ID`. It is still read when `EYEPOP_ACCOUNT_UUID` is unset, with a `DeprecationWarning`.

### Fixed
- A transient worker opened with `session_name`, or with `EYEPOP_SESSION_NAME` set, now stays on a session of that name. Opened without a pop, it reused whatever transient session the account already held, and the server's name for that session then replaced the requested one - so the next `set_pop()` asked the sessions API for that session and changed its pop. On an account several clients share, CI jobs among them, that session can belong to another client, and no session of the requested name was ever created. A named worker now reuses only a transient session that answers to its name, by display name or session name as the sessions API matches them, and otherwise creates one; the name it asks for stays the one requested through connect, reconnect, `set_pop()` and token refresh. A worker opened without a name behaves as before: it reuses the account's transient session and pins later requests to it by the server's name.
- The sessions smoke in `scripts/session_smoke.py` deletes only the session it created. It opens the worker with the pop, so one request carries both the name and the pop and even an SDK without the fix above creates a fresh session rather than taking over another client's; it reads the session to clean up after setup rather than before, because `set_pop()` can move the worker; and it lists the account's sessions before starting and leaves any session that was already there, reporting it as `reused_not_deleted`. It used to delete whichever session the worker first attached to, which on a shared account could be another client's.
- `scripts/session_smoke.py` names its session even when neither `--session-name` nor `EYEPOP_SESSION_NAME` is given, with a generated `sdk-python-smoke-<utc time>-<random>`. Unnamed, the sessions API hands a run whatever transient session the account already holds, so a hand-run smoke on a shared account could run its pop on another client's session.

## [3.21.3] - 2026-09-15

### Changed
- `examples/pop_demo.py` takes `--roi-rectangle` and `--roi-contour` in place of `--roi`, which only ever accepted a rectangle. The two are alternatives, because a source carries one region. A contour is given as `[(x, y), (x, y), (x, y), ...]` in source pixels and crops to the ring's bounding box, blacking out everything outside the ring. `--roi` now fails as ambiguous between the two rather than doing something unexpected.

### Fixed
- `ContourArea`, `AreaType` and the `Area` union are exported from `eyepop.data.types`, alongside the `RectangleArea` and `Point2d` that already were. A source's `roi` is typed `Area` and `Roi.area` holds one, so naming either shape is ordinary use - but `from eyepop.data.types import ContourArea` raised `ImportError` while the same import of `RectangleArea` worked, leaving the contour reachable only through `eyepop.data.types.asset`. Nothing about the types themselves changes.

## [3.21.2] - 2026-09-15

### Added
- `eyepop.relay.BackpressureError`, raised when an upload stays too far behind the camera for too long. Its own type rather than an `UploadError` because the two want opposite responses: an upload that was refused should not be retried, an upload that fell behind should. `relay_example.relay_rtsp_source()` reconnects on it alongside `CameraError`.
- `RtspRelayStream.stats`, live while the session runs, so a caller can watch `dropped_packets` climb rather than only learn about a stall once the session has ended. `RelayStats` gains `dropped_packets` and `drop_episodes` - one long stall and fifty brief ones need different fixes - and is now exported from `eyepop.relay`.
- `max_pending_bytes` and `max_stall_s` on `rtsp_relay_stream()` and on `relay_example.relay_rtsp_source()`, with module constants `MAX_PENDING_BYTES` (4 MiB) and `MAX_STALL_S` (15s). Rejected when not positive: a bound of zero would shed every packet and relay nothing.
- `PipeBuffer.pending_bytes`, the backlog the relay sheds load against.

### Fixed
- An upload that stalls no longer buffers MPEG-TS without limit. `PipeBuffer` used an unbounded queue, so a stalled upload queued roughly 7.7 MB per minute of stall on a 1 Mbps camera and about 30 MB per minute on a 4 Mbps one - per camera, against a documented default of one session per camera.

  The bound is enforced above the muxer, by dropping demuxed packets before they are relayed, rather than by bounding the queue. A bounded queue would block the muxer's write, and that write happens inside a C callback no stop flag can reach - so the shutdown that joins the muxing thread would hang and hold the RTSP socket open behind it. Writes therefore still never block.

  Whole groups of pictures are dropped and relaying resumes at the next keyframe, so the far side never decodes against a reference frame that was never sent. Capture times survive intact: an anchor is built from the packet it describes, so a dropped packet takes its anchor with it and none is left pointing at a frame that never went.

  Dropping rides out a stall rather than replacing the stream. An upload that stays behind for `max_stall_s` ends the session with a `BackpressureError` so that a caller reconnects, instead of shedding every frame forever and looking alive while delivering nothing.
- The MPEG-TS muxer no longer holds up to ten seconds of video out of the relay's sight. FFmpeg's default `max_interleave_delta` buffers a packet while it waits for the other stream to catch up, and on a camera that sends no capture times the KLV stream produces nothing to wait for - so video accumulated inside FFmpeg, where the backlog the relay measures could not see it. Capped at one second when the muxer is opened. Nothing here needs the interleaving: an anchor is muxed immediately after the packet it describes and carries that packet's timestamps, so the order is already right on arrival.
- KLV capture-time anchors no longer drift from the frames they describe when the source video time base is not 90 kHz. `OutputContainer.mux()` rescales a packet's timestamps in place, and `KlvRelay.relay()` built each anchor from the video packet *after* muxing it — so the anchor copied a timestamp already converted to the output's 90 kHz, labelled it with the source time base, and had it converted a second time. The error scaled by 90000/source and accumulated across the stream, leaving every anchor after the first pointing at a frame that was not there.

  On a live RTSP source that factor is 1, so the supported path was never affected and no released version mis-stamped a camera relay. A source reporting anything else — an mp4 at 1/12800, for instance — was silently mis-stamped throughout.

  `eyepop.relay` is documented for RTSP sources; relaying anything else was not and still is not supported.

## [3.21.1] - 2026-09-15

### Added
- `eyepop.relay.rtsp_relay_stream()`, so relaying a camera no longer means copying an example next to your own code. It opens an RTSP camera and returns its stream as MPEG-TS bytes carrying the camera's own capture times, which is what `upload_stream()` already accepts:

  ```python
  stream = await rtsp_relay_stream("rtsp://camera/stream1")
  job = await endpoint.upload_stream(stream, mime_type="video/mpegts", is_live=True)
  ```

  The reading and muxing had lived in `examples/relay_example.py`, so a fix reached only people who copied the file again, and the documentation had to tell readers to download it before anything would import. Returning bytes rather than predictions is what keeps `eyepop.relay` free of any dependency on the client half of the SDK.

  One call is one RTSP session. Reconnecting stays the caller's policy, because each reconnect has to become a new upload: one MPEG-TS cannot carry two RTSP sessions without renumbering the timestamps the capture times depend on. `relay_example.relay_rtsp_source()` still shows that loop, unchanged in signature.

  Awaitable because opening talks to the camera and can block for the read timeout; the work happens on a worker thread rather than stalling the event loop and cancellation with it.
- `RtspRelayStream.failure` reports why a session ended. A camera that drops has to reach the caller as a *camera* failure, and an error raised out of the byte stream arrives wrapped in whatever the HTTP client made of it - by which point "reconnect" and "do not" are indistinguishable.
- `eyepop.relay` also exports `KlvRelay` and `CaptureClock`, which were importable only from their own modules.

### Changed
- A failing mux is no longer reported as a camera drop. `KlvRelay.relay()` muxes, and muxing raises the same `av.error.FFmpegError` a failing demux does, so a mux defect was recorded as a camera failure and retried forever by anything reconnecting on one. Copies of `relay_example.py` taken before this carry the old behaviour.
- `read_timeout_s` is rejected when it is not finite and positive. Zero is not a shorter timeout - ffmpeg reads it as no socket timeout at all, removing the only bound on a camera that stops sending without closing the connection - and `nan` or `inf` previously failed inconsistently inside the conversion to microseconds.

## [3.21.0] - 2026-09-15

### Fixed
- The RTSP relay example survives a camera that drops. It opened the camera once and died with it; it now reconnects with a capped backoff, and each reconnect is a new upload because one MPEG-TS cannot carry two RTSP sessions without renumbering the timestamps the capture times depend on. A caller that stops consuming no longer leaves a thread reading the camera forever, and a camera that goes silent without closing the connection surfaces as a reconnect rather than a hang. Failures now say which side broke - camera, mux, or upload - because a camera drop reaching the upload as a truncated stream used to be indistinguishable from a worker refusing it, and only one of those is worth retrying.
- `httpx` is declared. `relay_example.relay_http_source` imported it without it appearing in any extra, so the example could not run from a clean install.
- The relay example reconnects when a camera stops sending. Severing an RTSP-over-TCP connection ends PyAV's demux normally and raises nothing, so a dropped camera was indistinguishable from a finite file running out: the example returned instead of retrying, leaving `reconnect=True` inert for the one failure it exists to handle. Measured against a real camera, the relay stopped at the cut, 1915 predictions into a three-minute run. An end of stream the caller did not ask for is now a drop, diagnosed only once the demux thread has joined without recording anything more specific, so a truncated upload still outranks it. A finite RTSP source - a recording rather than a camera - should now be relayed with `reconnect=False`.
- Name a real depth ability everywhere. The README examples and camera tests used `eyepop.depth.anything-3:latest`, which does not exist, and both `pop_demo` defaults used `eyepop.depth.large:latest`, which is not one of the four metric abilities and so would be accepted while silently producing no world coordinates. All of them now use `eyepop.depth.metric.small:latest`, and the READMEs name the full set — `eyepop.depth.metric.{small,small-landscape,large,large-landscape}`. The browser world demo keeps `-landscape`, which fits a webcam; the shipped example stills are portrait.
- `is_live` now reaches the worker from every upload path. `SyncWorkerEndpoint.upload()` declared it and forwarded it nowhere, `SyncWorkerEndpoint.upload_stream()` did not accept it at all, and the async `upload()` did not either — `_UploadFileJob` hardcoded it to `None`. Only the async `upload_stream()` ever sent it. A live source uploaded from the sync endpoint was therefore processed as buffered media, silently in the `upload()` case and with a `TypeError` in the others.
- Predictions larger than the HTTP read buffer (64kb) no longer fail with `ValueError: Chunk too big`. Worker result lines are now accumulated without a size limit instead of relying on `aiohttp`'s `readline()`, which any prediction carrying a depth map exceeds (~1mb of base64 per frame).
- Transient sessions started with a `pop` now wait for the compute API to finish creating the pipeline before reporting an ownership failure. Previously the SDK checked pipeline ownership on the initial session response and raised immediately, so a session created a moment before its pipeline row landed (common right after a compute API deploy) failed spuriously. The client-visible "did not return an owned pipeline" error is preserved for sessions that genuinely never receive a pipeline.
- Worker connections without a `session_uuid` no longer adopt an existing persistent session. The compute API session list is now filtered by the new `persistent` flag so ephemeral connections always pick (or create) an ephemeral session, and persistent sessions are only reachable when their UUID is passed explicitly. (AWSU-166)

### Added
- `load_from(..., rtsp_force_non_compliant_url=True)` for RTSP servers that only answer the pre-RFC-2326 SETUP URL. The worker builds the compliant URL by default, which is what a camera advertising an absolute control attribute needs; leave the option unset unless a camera will not open without it. Unset is not sent at all, so the worker decides.
- `eyepop.relay`, for forwarding a locally reachable RTSP camera to a worker without losing the camera's own capture times. A camera that cannot be exposed to the internet is read locally and its stream relayed, but the container crossing that boundary carries no RTCP, so the NTP reference a worker would take from the camera is gone and predictions come back with no `captured_at`. The relay carries it in-band instead, as MISB ST 0601 KLV muxed alongside the video. Video is copied packet by packet: nothing is decoded and nothing is re-encoded. Needs the new `relay` extra (`pip install eyepop[relay]`), which pins PyAV rather than relying on a host ffmpeg.
- The capture time is read from the camera's own clock per packet, preferring FFmpeg's picture-timing side data over its sender-report side data because the former arrives on most packets while the latter arrives once per report interval. A payload that decodes to an implausible date is discarded rather than believed, which is what a byte-order mistake looks like from the outside: it lands about 34 years off, on a date real enough to survive a glance and stamp a whole stream.
- Streaming starts as soon as there is a stream to send rather than waiting for the camera's first capture time, so a frame relayed ahead of that reference carries no `captured_at`. A directly connected camera does the same thing, which is the point: matching it keeps the two paths indistinguishable through startup rather than only once they settle. In practice that window is often empty, because opening the source costs about 2.4s before the first frame is relayed - roughly 1.2s of stream probing, then the wait for a keyframe - and the camera's reference usually arrives inside it. Measured against a real Axis camera, every prediction of 11807 carried a `captured_at` while the direct path spent its first 1.05s without one; those opening seconds are not analysed at all on the relay path rather than analysed untimestamped. A camera slower to send its first sender report shifts that balance back. A camera that supplies no usable clock at all is reported once, naming the camera's missing sender reports as the cause, and only after long enough that a healthy stream's startup window cannot trigger it - a warning that fires on every stream would hide the one case it exists to report.
- Running Inference links out to the docs site's Sources and Options reference, which covers every source type and per-source option next to the Node SDK's equivalents.
- Frame-level `depth` prediction member (`Depth` type) as produced by depth estimation abilities (e.g. `eyepop.depth.*`): base64 little-endian float32 map with the source frame's aspect ratio, sky pixels as `+Infinity`. New `eyepop.DepthMap` decodes it lazily to a numpy array with sky mask, finite min/max, and proportional source-coordinate sampling; `EyePopPlot.depth()` overlays it as a turbo heatmap. `pop_demo.py` gains a `depth` example and summarizes depth/mask binaries instead of dumping base64; the webui2 viewer renders depth via `Render2d.renderDepth()` where available. numpy is now a declared dependency (it was already required transitively).
- Scheduled sessions smoke workflow for validating transient SDK inference against production with optional Slack status alerts and selectable SDK package versions.
- `session_name` support on worker session creation, also configurable via `EYEPOP_SESSION_NAME`.
- `pop` support on worker session creation so transient compute sessions can be scheduled before starting a worker pipeline.

### Changed
- `filter_prediction_top_k` preserves all prediction members (timestamp, depth, embeddings, details, motions, ...) instead of dropping everything but objects/classes/texts/meshs/keyPoints.
- Model artifact variant support on the Data API (OPA-75): `upload_model_artifact()` accepts `exported_by` and a `variant` attribute dict (list values expand to the cartesian product, registering one binary for multiple variants); `export_model_urls()` / `export_model_artifacts()` accept a single-combination `variant` for exact-match selection with default-variant fallback; `ModelExport` exposes `variant`; new `Quantization` and `TargetRuntime` enums carry the well-known variant values.

### Removed
- `captured_at_offset_ns` on `upload()` and `upload_stream()`, on both the async and sync worker endpoints. The SDK sent it as the `capturedAtOffsetNs` query parameter and no EyePop service has ever read it: the worker's source handler parses `version`, `motionDetect`, `isLive` and `mediaCacheSeconds` and never this one, and the inference pipeline has no capture-time offset concept. Passing it changed nothing, so removing it breaks only calls that were already no-ops. Per-frame capture time is instead carried in-band as MISB ST 0601 KLV metadata inside an MPEG-TS upload, which produces `captured_at` on predictions.

### Deprecated
- `device_name` on `export_model_urls()` / `export_model_artifacts()` — use `variant={"qualcomm_device_name": ...}` instead.

## [3.20.0] - 2026-09-04

### Added
- The 3D plot connects the points that have an order. Contours, outlines and cutouts are drawn as closed paths in their own point order; key point groups are drawn as a skeleton, matched on class label from the same connection table the Node SDK's 2D renderer uses, so the two agree on which joints are bones. An unplaced point breaks a path rather than being bridged over - dropping it first would join its neighbours across a gap that is not there - and a key point group whose category is not a known pose gets no lines rather than points joined in arrival order. Mask point clouds stay unconnected, being a grid rather than a path. `labelled_world_points` now returns `WorldSeries` records carrying the label, the placed points and those segments.
- `PointCloud` gains the rest of `DepthMap`'s shape: `from_prediction` returns every cloud in a prediction, nested objects included - a list rather than a single value, because a depth map is frame level while a cloud belongs to one object's mask - plus `placed_points`, the (N, 3) array with the NaN holes dropped, and `bounds`, the per-axis counterpart to `finite_min`/`finite_max`.
- `EyePopWorldPlot` scatters everything in a prediction that carries world coordinates into a 3D axes, in meters - key points, outlines, contours and mask point clouds alike, so a pop that produces no masks still has something to show. One colour and legend entry per carrier, via `labelled_world_points`. The point budget is shared across series so adding objects thins the scatter rather than multiplying it, but sparse series are exempt: a 17 point skeleton and a 40,000 point cloud are both series, and an evenly shared budget would thin the skeleton away to save a fraction of the cloud. The box takes the data's own proportions, since an unequal box would misrepresent the geometry the coordinates exist to measure. Z is drawn into the scene and Y up the page rather than in component order, since depth is what reads as distance from the viewer in either frame; the coordinates themselves are never altered. The vertical axis is flipped so a camera frame scene stands the right way up: Y grows downwards there, so drawn as-is a figure's feet sit above its head. That is the default because a source supplying no extrinsics, or identity ones, gets the camera frame; `invert_y=False` suits coordinates already in a Z-up world frame. `pop_demo.py --visualize-world` renders the results this way.
- `pop_demo.py --to-world` adds world coordinates to any of its example pops, composed or flat: it names a depth ability and walks the component tree - nested `forward` targets included - opting in every component that can carry them. Hidden components are skipped, since their predictions never reach the response, while their targets are still walked. `--camera-hfov-degrees` or `--camera-intrinsics` supply the source calibration, and without one the demo says which guess the worker is falling back to. `--output` now summarizes `mask.world` instead of dumping megabytes of base64, and reports how many points came back placed - which is what separates a calibration that worked from one that quietly did not.
- World coordinates on predictions. `worldX`, `worldY` and `worldZ` (meters) now deserialise on key points, outline points and contour points, including cutouts - they are members of `Point2d`, so every carrier the worker enriches inherits them. Prediction v2 only, and a point the worker could not place carries none of the three rather than a zero or a NaN, so test for `None`. `PredictedKeyPoint.z` is untouched and independent: `z` is model-relative depth in whatever convention the model uses, `worldZ` is meters.
- `Mask.world`, the dense per-object point cloud, with `eyepop.PointCloud` to decode it: one xyz triple per mask pixel as a numpy `(height, width, 3)` float32 array indexed exactly like the bitmap. `PointCloud.at(i, j)` samples by mask pixel and `at_source(x, y)` by source coordinate, since the mask spans the object's bounding box. NaN is the wire's omission sentinel here and is preserved, which is why this does not share `DepthMap`'s validator - that one rejects any NaN and so would reject every valid cloud.
- `Depth.semantic` says what a depth map's values mean: `canonical_metric`, `metric`, `relative` or `unknown`. Always present in prediction v2, so an absent member means a worker that predates the field rather than a map that declined to say. Only the two metric flavours can be back-projected.
- Camera calibration per source: a `camera` argument on `upload`, `upload_stream`, `upload_group`, `upload_stream_group`, `load_from`, `load_from_group` and `load_asset`. `Camera` carries normalized intrinsics (`fx`, `fy`, `cx`, `cy` as fractions of the frame rather than pixels, so one calibration survives a resolution change), the OpenCV distortion coefficients, and a camera-to-world pose as a unit quaternion plus a translation in meters. Without one the worker falls back to an assumed 60 degree field of view, which is a development scaffold: for canonical metric depth the guess cancels out of X and Y and survives only in Z, so lateral measurements stay exact while every distance along the optical axis is wrong by however wrong the guess was.
- `Camera` also accepts an `hfovDegrees` shorthand for an operator who knows their lens's field of view but not its calibration matrix. Exactly one of `intrinsics` and `hfovDegrees` is required; both is rejected rather than resolved by precedence, since two descriptions of one lens that disagree have no right answer. Calibrations are validated locally, so a bad one is a `ValidationError` rather than a 400 halfway through an upload.
- `Pop.defaults`, the source level parameters a Pop sets once for every source it processes - `camera`, `roi`, `fps` and the motion detection group - each overridable per source and merged per field, so a source giving its own roi but no camera keeps its roi and takes the default camera.
- A Pop can request world coordinates: `Pop.depthMap` (`PopDepthMap`, with `ability` or `abilityUuid`) names the ability whose depth map the worker back-projects through, and `toWorld` on a component selects whose predictions get translated. Use a metric depth ability; a `relative` one is accepted and silently yields no coordinates, because relative depth is scale- and shift-invariant and a cloud recovered from it would be distorted rather than merely unscaled. `toWorld` only means something on a component that runs its own inference, which is what gives it an id for the worker to select on.
- `PopDepthMap.toWorld` back-projects the depth map itself, so the results carry a point cloud of the whole scene rather than one per segmented object. It is also what reveals the map: without it the depth branch the Pop builds stays out of the response. It stands on its own - a Pop with nothing but a `depthMap` asking for `toWorld` is complete, no component has to opt in.
- `Depth.world`, the scene point cloud, read by `PointCloud.from_depth(depth, source_width, source_height)`. Same encoding as `Mask.world` but on the depth map's own grid, so `.at(i, j)` indexes map pixels and lands on the index that pixel's value sits at in `Depth.values`. Both members are sent: a NaN point says only that the pixel could not be placed, while the value at that index says why - `+Infinity` for sky, or a reading that is not a distance at all. `PointCloud.from_prediction` appends the scene cloud last, so an existing index into the object clouds keeps meaning what it did, and `EyePopWorldPlot` draws it as its own series.
## [3.15.2] - 2026-04-27

### Added
- `mediaCacheSeconds` field on `InferenceComponent` to retain the last N seconds of live streams for replay and debugging.

## [3.15.1] - 2026-04-03

### Added
- `pipeline_image` and `pipeline_version` parameters on `workerEndpoint()` for custom worker Docker images (also configurable via `EYEPOP_PIPELINE_IMAGE` and `EYEPOP_PIPELINE_VERSION` environment variables)
- `videoChunkLengthSeconds` and `videoChunkOverlap` fields on `InferenceComponent` for chunked video processing

### Fixed
- InferJob polling now uses GET instead of POST for checking job status
- Removed unnecessary `Content-Type: application/json` header from compute API session creation (aiohttp sets it automatically)
- Fixed `EvaluateJob` potentially unbound `result` variable
- Improved null-safety guards and type annotations in worker endpoint

### Changed
- Split `data_types.py` (968 lines) into domain-specific modules under `eyepop/data/types/`:
  - `enums.py` - All enumeration types and constants
  - `common.py` - Shared base types (Point2d, Box, Contour, Mask)
  - `prediction.py` - Prediction-related types
  - `dataset.py` - Dataset CRUD types
  - `asset.py` - Asset types
  - `model.py` - Model training and export types
  - `events.py` - Change event types
  - `workflow.py` - Argo workflow types
  - `vlm.py` - VLM/inference types
  - `__init__.py` - Re-exports all types for backward compatibility
- Original `data_types.py` now re-exports from `eyepop.data.types` for backward compatibility
