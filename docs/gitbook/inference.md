---
description: Process files, streams, URLs, video, and image groups
icon: play
---

# Running Inference

Every example opens a session with a Pop, submits media, and reads predictions.

This page is the Python call shapes. What a source is, every kind the platform accepts, and the options that shape how one is processed are covered once in [Sources and Options](../../platform/sources-and-options/README.md).

### A single image

```python
from eyepop import EyePopSdk
from eyepop.worker.worker_types import InferenceComponent, Pop

pop = Pop(components=[InferenceComponent(ability="eyepop.person:latest")])

with EyePopSdk.sync_worker(pop=pop) as endpoint:
    result = endpoint.upload("photo.jpg").predict()
    print(result)
```

### Binary streams

```python
with EyePopSdk.sync_worker(pop=pop) as endpoint:
    with open("photo.jpg", "rb") as file:
        result = endpoint.upload_stream(file, "image/jpeg").predict()
```

### Live uploads: paced or as captured

A live upload (`is_live=True`) is not paced by the pipeline unless it says so. A stream you send as
it is captured, such as a camera's live MPEG-TS read from a pipe, is real time already; paced again to its
own timestamps, it would keep the length of any stall in the sender, a network hiccup or a slow first frame,
on its latency for the rest of the stream (one 0.5 s stall left every later frame 0.5 s late). A recording
sent as live has to be paced instead, or it plays as fast as it uploads: `paced=True` says so.

```python
with EyePopSdk.sync_worker(pop=pop) as endpoint:
    camera = subprocess.Popen(["ffmpeg", "-i", "rtsp://camera/stream", "-c", "copy", "-f", "mpegts", "-"],
                              stdout=subprocess.PIPE)
    job = endpoint.upload_stream(camera.stdout, "video/mp2t", is_live=True)  # as captured: not paced
    while result := job.predict():
        print(result)

    recording = endpoint.upload("recording.mp4", is_live=True)  # a file: paced by default
    with open("recording.ts", "rb") as file:
        replay = endpoint.upload_stream(file, "video/mp2t", is_live=True, paced=True)
        while result := replay.predict():  # read in the background: drain it before the file closes;
            # an upload, live or not, ends at the end of its file
            print(result)
```

- `upload(..., is_live=True)` of a local file is paced unless you pass `paced=False`.
  `upload_stream(..., is_live=True)` is not paced unless you pass `paced=True`.
- `paced=True` needs `is_live=True`; without it, it raises `ValueError`. `paced=False` and leaving it unset are fine on any upload.
- `real_time` on `upload_stream` is deprecated and no longer needed: `real_time=True` is the same as
  `paced=False`, and `real_time=False` on a live upload the same as `paced=True`. Both together with the same
  value (`paced=True, real_time=True` or `paced=False, real_time=False`) contradict each other and raise `ValueError`. A stream with a `real_time` attribute that is `True`, such as `eyepop.relay.RtspRelayStream`
  (from `rtsp_relay_stream()`), is not paced unless you pass `paced=True`.
- Pipeline mode sends `"paced": true` with a paced live upload's `setSource`, and `"realTime": true` with any
  other live upload, so an older pipeline API that paces every live upload unless told otherwise does not pace
  it either (`realTime` needs worker 4.31.2 or later). Never both. A pipeline API from before
  the `paced` member existed refuses it; the SDK then sends the upload again without it, as every later paced
  live upload on the endpoint, and logs a warning once: that pipeline API paces it anyway. An older pipeline
  API that refuses `realTime` is handled the same way, and paces the upload. None of the stream is read
  before the pipeline API takes the source, so a retry loses no bytes.
- A worker session, including local mode against an on-premise instance, sends the query parameter
  `paced=true` next to `isLive` for a paced live upload, and nothing for any other.
  An instance that predates it paces every live upload, as before.

### URLs

`load_from()` hands the platform a URL and lets it fetch, so nothing uploads from your application. [Source Types](../../platform/sources-and-options/sources.md) lists every scheme it accepts.

```python
with EyePopSdk.sync_worker(pop=pop) as endpoint:
    result = endpoint.load_from("https://example.com/image.jpg").predict()
```

### Video

A video yields one prediction per frame, so read until `predict()` returns `None`.

```python
with EyePopSdk.sync_worker(pop=pop) as endpoint:
    job = endpoint.load_from("https://example.com/video.mp4")
    while result := job.predict():
        print(result)
```

Cancel a job mid-stream with `job.cancel()`.

### Image groups

A [group](../../platform/sources-and-options/sources.md#image-groups) is one source processed together as a single inference unit, returning one prediction for the whole set — unlike batching below, where each image is independent.

```python
with EyePopSdk.sync_worker(pop=pop) as endpoint:
    # local files
    result = endpoint.upload_group(["a.jpg", "b.jpg", "c.jpg"]).predict()

    # in-memory streams
    with open("a.jpg", "rb") as a, open("b.jpg", "rb") as b:
        result = endpoint.upload_stream_group([a, b]).predict()

    # remote URLs
    result = endpoint.load_from_group([
        "https://example.com/a.jpg",
        "https://example.com/b.jpg",
    ]).predict()
```

[Image groups](../../platform/sources-and-options/sources.md#image-groups) covers the size limit, the ordering guarantee, and which abilities accept a group.

### Batching

Queue several uploads, then collect the results. Each image is an independent inference.

```python
with EyePopSdk.sync_worker(pop=pop) as endpoint:
    jobs = [endpoint.upload(p) for p in ["photo1.jpg", "photo2.jpg"]]
    for job in jobs:
        print(job.predict())
```

### Async with callbacks

```python
import asyncio
from eyepop import EyePopSdk, Job

async def main(paths):
    async def on_ready(job: Job):
        print(await job.predict())

    async with EyePopSdk.async_worker(pop=pop) as endpoint:
        for p in paths:
            await endpoint.upload(p, on_ready=on_ready)

asyncio.run(main(["photo1.jpg", "photo2.jpg"]))
```

### Visualizing results

```python
from PIL import Image
import matplotlib.pyplot as plt

with EyePopSdk.sync_worker(pop=pop) as endpoint:
    result = endpoint.upload("photo.jpg").predict()

with Image.open("photo.jpg") as image:
    plt.imshow(image)
EyePopSdk.plot(plt.gca()).prediction(result)
plt.show()
```

### Recordings: thumbnails and clips by mediaId

A source with `media_cache_seconds` records to the media cache. Once it has started, its job's
`media_id` names the recording: an opaque string you pass back unchanged. Read a frame, a clip or the
range still held through the endpoint, in either mode:

```python
job = endpoint.load_from("rtsp://camera.example.com/stream1", media_cache_seconds=3600)
for _ in range(300):  # a live source never ends on its own: take its first 300 results
    if (result := job.predict()) is None:
        break
    for person in result.get("objects", []):
        # the frame the prediction was made on, cropped to the object's box, fit to 160 x 160, JPEG
        thumbnail = job.media_frame(result, person, max_width=160, max_height=160)

start_ns, end_ns = endpoint.media_range(job.media_id)
with endpoint.media_clip(job.media_id, max(start_ns, end_ns - 10_000_000_000), end_ns) as clip:  # the last 10 s, MP4
    with open("clip.mp4", "wb") as file:
        for chunk in clip:
            file.write(chunk)
job.cancel()  # stop the live source
```

| Method | Returns |
|---|---|
| `media_range(media_id)` | `(start_ns, end_ns)`: the first and last nanosecond the cache still holds. |
| `media_frame(media_id, timestamp_ns, *, bbox=None, max_width=None, max_height=None, png=False, wait_ms=None)` | The frame at a prediction's `timestamp` as JPEG bytes, PNG with `png=True`. `bbox` is `(x, y, width, height)` in the frame's pixels, sent as the smallest box of whole pixels that holds it and clipped to the frame; `max_width` and `max_height` fit the answer, aspect kept, never enlarged. |
| `media_clip(media_id, start_ns, end_ns, *, mode="exact", wait_ms=None)` | A `MediaClip` that streams an MP4: iterate it for its bytes or `read()` it whole, and close it (`with`) when you stop early. `mode="exact"` re-encodes to the exact bounds (300 s at most by default); `"keyframe"` copies from the keyframe at or before `start_ns`. `start_ns` and `end_ns` are the clip's real bounds; `milli_compute_units` is what the pipeline API priced it at, None when the answer carries none. |
| `job.media_frame(prediction, obj=None, **options)` | `media_frame` with the job's `media_id`, the prediction's `timestamp` and the object's `x`, `y`, `width` and `height` (source pixels, which are the recording's). `ValueError` when the job has no `media_id`. |

The async endpoint has the same methods as coroutines (`await endpoint.media_frame(...)`, `async with
await endpoint.media_clip(...) as clip`, `async for chunk in clip`). A session's endpoint reads from its
instance, which knows only its own session's recordings (`v2.` ids, from the `recording` event that opens
a recording source's results); a pipeline endpoint reads from the pipeline API, which knows every
recording of the token's account, a session's too once its instance is gone. A frame read right after its
prediction waits on the server for the moment to be cached (`wait_ms`, 2000 by default, at most 10000);
an answer `425`, or `503 overloaded` from a pipeline API at capacity, is asked again after its
`Retry-After` for up to `EYEPOP_MAX_RETRY_TIME_SECS` (30 s), each retry bounded by what is left of it.
Any other refusal raises `MediaReadException` with the `status` and the answer's `error`, `reason` (the
code to act on, such as `stream_not_found`, `media_expired` or `clip_too_long`) and `message`. The pipeline
API prices frame and clip reads in milli compute units, in dry run; a session's reads are part of its
session minutes. Needs an instance or pipeline API that serves recording reads.

A job also keeps the pipeline's `warning` events on `job.warnings`, in both modes, and logs each at
`WARNING` on `eyepop`; one says a recorded camera sends keyframes too rarely
(`media_cache_gop_too_long`), which `media_cache_reencode=True` avoids.

`recording_quality` (`RecordingQuality.STANDARD`, the default, `HIGH` or `HIGHEST`, from
`eyepop.worker.worker_types`) is how much of the frames a recording that is encoded again keeps: `standard` to
watch back what happened, `high` for small or faint detail such as data to train on, `highest` for the faintest
detail such as surface defects. The bitrate is capped by level, at 1080p30 8, 15 and 30 Mbit/s (at most 86,
162 and 324 GB a day; the cap grows with the frame size and rate). It applies only where the server encodes:
with `media_cache_reencode`, `record_motion_only`, or a source it cannot record as it came; an H.264 or H.265
stream recorded as it arrives keeps what the camera sent. It does not change live detection. Needs a worker
release that knows `recordingQuality` (4.36.0 or later); in pipeline mode an older one refuses it, and on a
session an older one ignores it.

`motion_pre_roll` and `motion_post_roll` confine inference to the frames around motion: with motion detection, on the source or in the Pop's `defaults`, only frames from `motion_pre_roll` seconds before motion began (0 to 60 s, the server default is 0.5) to `motion_post_roll` seconds after motion is over (the motion gap, `motionGap`, after the last movement; 0 to 60 s, the server default is 0) go to inference, and every frame passes until motion detection first decides. Set them on the source, as `motionPreRoll`/`motionPostRoll` in `motion_detect`, or in the Pop's `defaults`; a roll on the source wins. `record_motion_only=True` records exactly those spans (whole frames, before the roi), and an idle camera writes no segments. It is set per source, needs motion detection, on the source or in the Pop's `defaults`, and a source that records (`media_cache_seconds` or `dataset`), and re-encodes the recording by itself: only `media_cache_reencode=False` is refused with it. The rolls need motion detection, not `record_motion_only`; a group takes none of the three, `record_motion_only=False` included. Each mistake is a `ValueError` before anything is sent, except a missing motion detection, which only the server can tell, since the Pop may turn it on: it answers `invalid_request`. A session sends the members for a url or an asset and warns, with no effect and without checking them, for `record_motion_only` and the source's rolls on an upload; `motionPreRoll` and `motionPostRoll` set in `motion_detect` do go with an upload and apply. Needs a worker release that knows `recordMotionOnly`; an older server refuses it as unknown (`invalid_request`).

### Recording to a dataset

A source can be recorded to a Dataset API dataset: every upload and load method takes `dataset`, a
`DatasetRecording` (`eyepop.worker.dataset`) or a dict of its members. The server records the source to
the media cache, and the dataset uploader uploads the recording, chunk by chunk, to the dataset as assets,
each with the predictions made on it as an auto-annotation labelled `pop:<pop_name>` unless
`annotate=False`. Nothing on the source's path waits for the upload.

```python
from eyepop.worker.dataset import DatasetRecording

job = endpoint.load_from("rtsp://camera.example.com/stream1",
                         dataset=DatasetRecording(uuid="06b22d203f8f776b80006951157417ea", pop_name="people",
                                                  stream_id="dock-cam-1", stream_name="Loading dock"))
...
status = endpoint.dataset_status(job.media_id)
print(status.chunks.done, status.chunks.pending, status.drops, status.assets, status.bytes_uploaded)
```

| Member | Meaning |
|---|---|
| `uuid` | The dataset's uuid: hyphenated, 32 hex digits, braced or `urn:uuid:`. |
| `annotate` | Whether the predictions are attached as an auto-annotation. Unset, it is not sent, and the server attaches them. |
| `pop_name` | The pop's name in the annotation's label, `pop:<pop_name>`, sent as `popName`: a letter or digit followed by letters, digits, `.`, `_`, `+` and `-`, at most 128 bytes. Unset, the label is a short hash of the pop, so the recordings of one pop share it. |
| `stream_id` | A stable id you pick for the camera or stream, the same across runs, sent as `streamId`. The recorded chunks carry it as the Dataset API's `source_metadata.stream_id`, so `list_dataset_sources` groups the runs of one camera as one stream; unset, each run is a stream of its own. At most 255 characters (`DATASET_MAX_STREAM_CHARS`, counted as `len` counts them, in code points), no control characters. Needs worker 4.34.37 or later. |
| `stream_name` | The stream's display name, sent as `streamName`, only together with a `stream_id`; the same limits. An empty one beside a `stream_id` is dropped. |

- Pipeline mode sends it with the socket's `setSource`. A worker session, relayed or not, sends it with
  the instance's source: in the body of a url or asset source, and as a `dataset` part of an upload's
  multipart body. An older instance does not take it.
- The source records for 3600 s unless `media_cache_seconds` says otherwise, and at least 600 s, which
  the uploader needs to let a chunk settle and to retry it: less raises `ValueError` at submission, in
  either mode. Its job gets a `media_id` as any recording source does.
- With token checks on (the cloud), the server asks the Dataset API, as a dry run with the caller's token,
  whether it may upload to the dataset before it takes the source. A refusal with a dataset code raises
  `DatasetRecordingException` (`eyepop.exceptions`), in either mode, with `code`: `dataset_refused` (the
  Dataset API refused the caller's uploads), `dataset_unavailable` (worth retrying) or
  `dataset_not_configured` (the server keeps no dataset recordings), the server's `message`, and on a
  session the instance's HTTP `status`. It is a `PipelineCommandException`, so a pipeline-mode caller
  that catches those catches it too. A session asks again after a 503 `dataset_unavailable`, as after
  any 503, within `EYEPOP_MAX_RETRY_TIME_SECS`, and raises it once that runs out; it does not ask again
  after `dataset_refused` or `dataset_not_configured`, which asking again does not change. Pipeline mode
  raises each at once. The pipeline API refuses a source with `dataset` it cannot record at all with
  `invalid_request`, a plain `PipelineCommandException`.
- An asset source (`load_asset`) cannot record: its media is a Dataset API asset already. `load_asset` with `dataset` raises `ValueError` ("dataset cannot record an asset source: its media is a Dataset API asset already") before anything is sent, in either mode and in the sync API; drop `dataset`. The pipeline API and the instance refuse it with `invalid_request` too.
- A group (`upload_group`, `upload_stream_group`, `load_from_group`) takes `dataset` and `media_cache_seconds`
  as any source does, in either mode (a relayed session refuses `media_cache_seconds` for a group, as for every source, since it records nothing to the media cache): its `dataset` goes with the group's own source, not with each image.
  Recording a group gives one asset per image, with `external_id` `<mediaId>/<i>` and the tags
  `group_index:<i>` and `group_size:<n>`; a group of one is a single image. Predictions follow the images: a line carrying a `group_index` goes to that image, N lines for N images go one to each in order, and any other line goes to every image, even when other lines carry a `group_index`; the pipeline emits no `group_index` today, so the count rule decides in practice.
  Pipeline mode and `load_from_group` on a session need worker 4.34.22 or later; `upload_group` and
  `upload_stream_group` with `dataset` on a session need worker 4.34.25 or later, on an on-premise
  instance started with dataset recording on (`eyepop instance init --dataset-recording on`), which uploads with
  its own key. A cloud worker session refuses any source with `dataset`, groups included, with
  `dataset_not_configured` (`DatasetRecordingException`): "dataset recording on the instance uploads with the
  instance's own API key, and this instance passes its callers' tokens through; record through the pipeline API
  instead". In the cloud, record through pipeline mode, the default, which records with the caller's credential. An older server
  refuses a group with `dataset` or `media_cache_seconds` in pipeline mode with `invalid_request` (a plain
  `PipelineCommandException`); on a session an older instance answers a multipart group upload with
  `dataset` 400 `invalid_request` (the instance's HTTP error, as for other non-dataset refusals); a session's
  group routes took `media_cache_seconds` before. `motion_detect` is still not taken for a group.
- A dataset uuid that is not a uuid, a `pop_name` outside its grammar, a `stream_id` or `stream_name` over 255
  characters or with a control character (Unicode Cc: C0, DEL, C1), or a `stream_name` without a `stream_id`
  raises `pydantic.ValidationError` before anything is sent. `None` or an empty `stream_id` / `stream_name` is
  unset and not sent; a worker before 4.34.37 decodes `dataset` strictly and refuses a source carrying
  either with `invalid_request`.

`dataset_status(media_id)` reads how the recording is doing and costs nothing: a pipeline endpoint asks
the pipeline API (`GET /api/v1/media/{mediaId}/dataset`), a session's endpoint its instance
(`GET /media/{mediaId}/dataset`), as the other reads by mediaId do. It returns a `DatasetStatus`:
`media_id`, `dataset_uuid`, `annotate`, `pop_name`, `credential` (`caller` or `uploader`), `started_at`,
`ended_at` (None while it runs), `last_seen_at` (the recording's heartbeat), `covered_ns` (the media
timestamp up to which predictions are written, None before any are), `lost_flushes`, `chunks` (`pending`,
`done`, `dropped`), `drops` (dropped chunks by reason: `media_expired`, `media_gap`, `dataset_refused`,
`credential_expired`, `credential_unreadable`), `assets` and `bytes_uploaded`. It is observed state, what
the server and the uploader wrote last; a running recording's newest chunks are not counted until the
uploader finds them. A refusal raises `MediaReadException`: `404 dataset_recording_not_found` for a
`media_id` the token's account has no dataset recording under, `503 dataset_not_configured` where none
are kept, `503 dataset_unavailable` to retry. Pipeline mode needs worker 4.34.16 or later with
dataset recording configured on the pipeline API; a worker session needs an instance that takes `dataset`.

### Target resolution

Every upload and load method takes a `target_resolution`, the box a video, or a group's images, is scaled down to fit inside before the Pop runs on it. The worker scales after `fps` and motion detection, keeps the aspect ratio and never scales up, so a frame that fits already keeps its own size. Each side is a whole number from 64 to 16384 pixels:

```python
from eyepop.worker.worker_types import TargetResolution

job = endpoint.load_from("rtsp://camera.example.com/stream1", target_resolution=TargetResolution(width=1280, height=720))
```

A smaller frame costs less to process; a model still sees its own input size, so scale down only as far as the objects you need stay large enough.

### Source outputs

Every upload and load method takes `outputs`, where the source's results go besides your own call, and `events`, the prediction events your own call gets back:

```python
from eyepop.worker.outputs import Output, OutputEvent, WebhookTarget

crm = Output(name="crm", type="webhook",
             webhook=WebhookTarget(url="https://hooks.example.com/eyepop"),
             events=[OutputEvent.PREDICTION_SELECTED, OutputEvent.STREAM_STATUS_CHANGED])
job = endpoint.load_from("rtsp://camera.example.com/stream1", outputs=[crm],
                         events=[OutputEvent.PREDICTION_TRACKED, OutputEvent.PREDICTION_SELECTED])
```

An output without `events` gets `prediction.made` and `stream.status_changed`; `prediction.made` and `prediction.tracked` do not go together. Pipeline mode delivers webhooks only. A worker session on an instance also delivers MQTT and NATS, on url and asset sources; its uploads take no outputs. See the README's "Source outputs" for every member and rule.

### Relayed pipelines

In local mode, `relay=True` makes an on-premise instance run the pop in the cloud: `EyePopSdk.sync_worker(is_local_mode=True, relay=True, pop=pop)`. The instance needs a compute-API login, `pipeline-api-url`, and no fixed pop (an instance booted with a pipeline refuses it). Predictions are version 4, and a caught-up backlog's carry `"backlog": true`.

### Camera calibration

Every upload and load method takes a `camera`, which is what lets a [depth map](../../platform/depth-and-world-coordinates/depth-maps.md) become positions in meters:

```python
from eyepop.worker.camera import Camera

job = endpoint.load_from("rtsp://camera.example.com/stream1", camera=Camera(hfovDegrees=72.0))
```

Set it once for every source with `Pop.defaults` instead — see [Composable Pops](composable-pops.md#world-coordinates).

`EyePopPlot.depth(result)` overlays a frame's depth map as a heatmap, and `EyePopWorldPlot` scatters world coordinates into a 3D axes.

### Next steps

* [Sources and Options](../../platform/sources-and-options/README.md) — every source the platform accepts, and the options that shape processing
* [Composable Pops](composable-pops.md) — chain models into a pipeline
* [Depth and World Coordinates](../../platform/depth-and-world-coordinates/README.md) — depth maps, calibration, and meters
* [Data Endpoint](data-endpoint.md) — datasets, VLM inference, and evaluation

## Camera capture mode

A camera on the instance's machine (`v4l2://`) is opened in the mode `capture` names, and records at it:

```python
job = endpoint.load_from("v4l2:///dev/video0", capture=CameraCapture(width=1920, height=1080, fps="30"), fps="5")
```

Here the camera captures 1080p at 30 frames a second and inference sees 5 of them. A mode the camera does not offer fails the source with the modes it does. A size alone takes its highest rate, a rate alone the largest size that has it. `exposure="8.3"` (milliseconds) or `"auto"` sets the camera's exposure; it never changes the mode, and without it the exposure controls are left alone. A shorter exposure means less blur but needs more light: in manual mode a camera may raise its gain, so the picture gets noisy rather than dark. The camera keeps the setting until `"auto"` or another value.

From worker 4.36.0, `fps` and `target_resolution` apply to inference only and no longer choose a camera's mode. A camera source with either now records at the camera's own size and rate, which takes more USB bandwidth, CPU and storage; name the smaller mode in `capture` to keep it. Older workers ignore `capture`.
