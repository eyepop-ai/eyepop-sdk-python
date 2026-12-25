"""Recording a source to a Dataset API dataset (eyepop-instance ADR-0038, spec 029).

A source can carry `dataset`: the server records the source to the media cache and keeps the recording and
every prediction made on it for the dataset uploader, which uploads them to the dataset as assets, with the
predictions as an auto-annotation when `annotate` is on. Pipeline mode sends it with the socket's setSource,
a worker session (relayed or not) with the instance's source; the instance's routes take it from AIW-229
on. How a recording is doing is read by its mediaId, the job's `media_id`, with
`WorkerEndpoint.dataset_status`.

The models refuse what the server refuses, so a mistake fails before the source is sent. The server checks
again, and alone decides what only it can know, such as whether it keeps dataset recordings at all or
whether the caller may upload to the dataset.
"""
import re
import unicodedata
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
from pydantic.alias_generators import to_camel

if TYPE_CHECKING:
    from eyepop.worker.worker_jobs import WorkerSource

MOTION_ROLL_MAX_SECONDS = 60
"""The longest `motion_pre_roll` and `motion_post_roll`, in seconds."""

DATASET_MAX_POP_NAME_BYTES = 128
"""The longest `pop_name`, in bytes."""

DATASET_MAX_STREAM_CHARS = 255
"""The longest `stream_id` and `stream_name`, in characters (Unicode code points, as `len` counts them)."""

DATASET_MIN_MEDIA_CACHE_SECONDS = 600
"""The least `media_cache_seconds` a source with `dataset` may ask for: the uploader needs room to let a
chunk settle and to retry it. Without `media_cache_seconds` the pipeline API records it for 3600 s."""

ASSET_WITH_DATASET_MESSAGE = "dataset cannot record an asset source: its media is a Dataset API asset already"
"""Why an asset source (`load_asset`) with `dataset` is refused; the server's own message."""

_POP_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._+-]*')


class DatasetRecording(BaseModel):
    """The Dataset API dataset a source is recorded to: the wire's `dataset` member of setSource.

    `pop_name` names the pop in the annotation's label, `pop:<pop_name>`, sent as `popName`. Without it the
    pipeline API labels the annotation with a short hash of the pop, so the recordings of one pop share a
    label. It is a letter or digit followed by letters, digits, `.`, `_`, `+` and `-`, at most 128 bytes.

    `stream_id` is a stable id the caller picks for a camera or stream, the same across runs, sent as `streamId`.
    The recorded chunks carry it as the Dataset API's `source_metadata.stream_id`, so the dataset's sources view
    (`list_dataset_sources`) groups the runs of one camera as one stream; without it each run is a stream of its
    own. `stream_name`, sent as `streamName`, is that stream's display name and is only taken together with a
    `stream_id`. Each is at most 255 characters (DATASET_MAX_STREAM_CHARS) without control characters (Unicode
    Cc: C0, DEL, C1). None or empty is unset and not sent; an empty `stream_name` beside a `stream_id` is dropped.
    Both need eyepop-worker 4.34.37 or later: an older server decodes `dataset` strictly and refuses a source
    carrying either with `invalid_request`.
    """

    model_config = ConfigDict(populate_by_name=True, extra='forbid')

    uuid: str = Field(description="The dataset's uuid: hyphenated, 32 hex digits, braced or urn:uuid:, or a "
                                  "uuid.UUID, sent as its text.")
    annotate: bool | None = Field(default=None, description="Whether the predictions are attached to each asset "
                                                            "as an auto-annotation; the server's default, true, "
                                                            "when None.")
    pop_name: str | None = Field(default=None, alias='popName',
                                 description="The pop's name in the annotation's label, pop:<pop_name>.")
    stream_id: str | None = Field(default=None, alias='streamId',
                                  description="A stable id for the camera or stream across runs, the recorded "
                                              "chunks' source_metadata.stream_id.")
    stream_name: str | None = Field(default=None, alias='streamName',
                                    description="The stream's display name; only together with stream_id.")

    @field_validator('uuid', mode='before')
    @classmethod
    def _uuid_object_as_text(cls, value: Any) -> Any:
        return str(value) if isinstance(value, uuid.UUID) else value

    @field_validator('uuid')
    @classmethod
    def _uuid_is_a_uuid(cls, value: str) -> str:
        # Go's uuid.Parse takes the urn:uuid: prefix in any case; Python's uuid.UUID only in lower case.
        # The value is sent as given.
        text = 'urn:uuid:' + value[9:] if value[:9].lower() == 'urn:uuid:' else value
        try:
            uuid.UUID(text)
        except ValueError:
            raise ValueError(f'dataset.uuid {value!r} is not a uuid') from None
        return value

    @field_validator('pop_name')
    @classmethod
    def _pop_name_is_a_tag(cls, value: str | None) -> str | None:
        if value is None or value == '':
            return None
        if len(value.encode()) > DATASET_MAX_POP_NAME_BYTES:
            raise ValueError(f'dataset.pop_name is longer than {DATASET_MAX_POP_NAME_BYTES} bytes')
        if not _POP_NAME.fullmatch(value):
            raise ValueError("dataset.pop_name must start with a letter or digit and hold only letters, digits, "
                             "'.', '_', '+' and '-'")
        return value

    @field_validator('stream_id', 'stream_name')
    @classmethod
    def _stream_text(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None or value == '':
            return None
        if len(value) > DATASET_MAX_STREAM_CHARS:
            raise ValueError(f'dataset.{info.field_name} is longer than {DATASET_MAX_STREAM_CHARS} characters')
        if any(unicodedata.category(char) == 'Cc' for char in value):
            raise ValueError(f'dataset.{info.field_name} must not hold control characters')
        return value

    @model_validator(mode='after')
    def _stream_name_needs_a_stream_id(self) -> Self:
        if self.stream_name is not None and self.stream_id is None:
            raise ValueError('dataset.stream_name needs a dataset.stream_id')
        return self

    def wire(self) -> dict[str, Any]:
        """The member as setSource carries it."""
        return self.model_dump(by_alias=True, exclude_none=True)


def check_dataset(dataset: DatasetRecording | None, *, asset: bool, media_cache_seconds: int | None) -> None:
    """Refuse a source's `dataset` that every server refuses, before it is sent.

    A source that records keeps at least DATASET_MIN_MEDIA_CACHE_SECONDS. An asset source cannot record: its
    media is a Dataset API asset already, and the pipeline API and the instance refuse it with
    `invalid_request` (eyepop-instance#890), so it raises ValueError here. A group is recorded like any source
    (eyepop-worker 4.34.22 or later; an older server refuses it with `invalid_request`).
    """
    if dataset is None:
        return
    if asset:
        raise ValueError(ASSET_WITH_DATASET_MESSAGE)
    if not asset and media_cache_seconds is not None and media_cache_seconds < DATASET_MIN_MEDIA_CACHE_SECONDS:
        raise ValueError(f'media_cache_seconds {media_cache_seconds} is below the '
                         f'{DATASET_MIN_MEDIA_CACHE_SECONDS} a source with dataset needs to upload its chunks')


def check_motion_only(source: 'WorkerSource') -> None:
    """Refuse a source's motion options that every server refuses, before they are sent (eyepop-pipeline#538).

    The pre-roll and the post-roll (counted from when motion is over, the motion gap after the last
    movement), 0 to 60 s, confine inference to the frames around motion and need `motion_detect`; each is the
    source's own, or else the one in its `motion_detect`. `record_motion_only` records only those spans: it needs
    motion detection on and a source that records (`media_cache_seconds` or `dataset`), and turns re-encoding on
    by itself, so only `media_cache_reencode=False` is refused with it. A group takes none of them,
    `record_motion_only=False` included. They need a worker release that knows `recordMotionOnly`; an older
    server refuses the member as unknown.
    """
    motion = source.motion_detect
    pre, post = source.motion_pre_roll, source.motion_post_roll
    if pre is None and motion is not None:
        pre = motion.motionPreRoll
    if post is None and motion is not None:
        post = motion.motionPostRoll
    if source.record_motion_only is None and pre is None and post is None:
        return
    if source.group:
        raise ValueError('record_motion_only, motion_pre_roll and motion_post_roll are not taken for a group: '
                         'a group is still images')
    for name, value in (('motion_pre_roll', pre), ('motion_post_roll', post)):
        if value is not None and not 0 <= value <= MOTION_ROLL_MAX_SECONDS:
            raise ValueError(f'{name} {value} is out of range: it is 0 to {MOTION_ROLL_MAX_SECONDS} seconds')
    has_motion = motion is not None and motion.motionDetect
    if (pre is not None or post is not None) and not has_motion:
        raise ValueError('motion_pre_roll and motion_post_roll need motion_detect: they are the frames around motion')
    if not source.record_motion_only:
        return
    if not has_motion:
        raise ValueError('record_motion_only needs motion_detect: it records around motion')
    if source.media_cache_reencode is False:
        raise ValueError('record_motion_only needs re-encoding: motion-only recording cannot be done with '
                         'media_cache_reencode=False, leave it unset')
    if source.media_cache_seconds is None and source.dataset is None:
        raise ValueError('record_motion_only needs a source that records: set media_cache_seconds or dataset')


def motion_only_members(source: 'WorkerSource') -> dict[str, Any]:
    """The motion members of a source's body (the rolls and the motion-only recording), each only when set."""
    members: dict[str, Any] = {}
    if source.record_motion_only is not None:
        members['recordMotionOnly'] = source.record_motion_only
    if source.motion_pre_roll is not None:
        members['motionPreRoll'] = source.motion_pre_roll
    if source.motion_post_roll is not None:
        members['motionPostRoll'] = source.motion_post_roll
    return members


def to_dataset(dataset: DatasetRecording | dict[str, Any] | None) -> DatasetRecording | None:
    """A method's `dataset` as a DatasetRecording: a dict is validated as one, by either member name."""
    if dataset is None or isinstance(dataset, DatasetRecording):
        return dataset
    return DatasetRecording.model_validate(dataset)


class _Answer(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class DatasetChunkCounts(_Answer):
    """A dataset recording's chunks by state."""

    pending: int = 0
    """Chunks waiting to settle, to be uploaded or to be retried."""
    done: int = 0
    """Chunks uploaded."""
    dropped: int = 0
    """Chunks that will not be uploaded; `DatasetStatus.drops` says why."""


class DatasetStatus(_Answer):
    """How a dataset recording is doing, as its status route answers.

    The pipeline API answers `GET /api/v1/media/{mediaId}/dataset`, an instance `GET /media/{mediaId}/dataset`,
    alike. Observed state, what the pipeline API and the dataset uploader wrote last. It never carries the stored
    credential, only whose it is.
    """

    media_id: str
    dataset_uuid: str
    annotate: bool
    pop_name: str
    """The pop's name in the annotation's label: the source's `pop_name`, or a short hash of the pop."""
    credential: str
    """Whose token uploads the recording: `caller` (the caller's token, stored encrypted) or `uploader` (the
    uploader's own key, on an instance without token checks)."""
    started_at: datetime
    ended_at: datetime | None = None
    """When the source ended or its socket closed; None while it runs."""
    last_seen_at: datetime
    """The recording's heartbeat, refreshed every few minutes while it is open. An open recording whose
    heartbeat is 15 minutes old lost its pipeline API, and the uploader counts it as ended."""
    covered_ns: int | None = None
    """The media timestamp up to which predictions are written; None before any are."""
    lost_flushes: int = 0
    """Stretches whose predictions were lost before they were written; their chunks upload without them."""
    chunks: DatasetChunkCounts = Field(default_factory=DatasetChunkCounts)
    drops: dict[str, int] = Field(default_factory=dict)
    """The dropped chunks by reason: `media_expired`, `media_gap`, `dataset_refused`, `credential_expired`,
    `credential_unreadable`. Empty while nothing is dropped."""
    assets: int = 0
    """Done chunks that name the asset they created."""
    bytes_uploaded: int = 0
    """Bytes of the done chunks."""
