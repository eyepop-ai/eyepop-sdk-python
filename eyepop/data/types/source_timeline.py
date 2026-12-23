"""A dataset's recorded sources and their timelines, as the Dataset API answers them.

A source recorded into a dataset (`dataset=` on a worker or pipeline source) is uploaded as one
asset per ~60 s MPEG-TS chunk, whose `source_metadata` names its stream (a camera, the same across
runs), its source (one run), its media time, duration and capture time.
"""

from enum import StrEnum

from pydantic import BaseModel


class AssetSourceMetadata(BaseModel):
    """Where an asset came from, as its writer gave it; `origin` is `pipeline` for a recorded source."""

    origin: str
    stream_id: str | None = None
    stream_name: str | None = None
    source_id: str | None = None
    media_id: str | None = None
    timestamp_ns: int | None = None
    """The chunk's first frame's media time."""
    captured_at_ns: int | None = None
    """The chunk's first frame's wall-clock capture time, in ns since the epoch, when the source has one."""
    duration_ns: int | None = None
    """The chunk's media duration: its timestamp_ns plus this is the next chunk's timestamp_ns."""
    tags: list[str] = []


class SourceGrouping(StrEnum):
    """What `list_dataset_sources` groups by: `stream`, per stream_id and per source_id without one; `source`, per source_id."""

    stream = "stream"
    source = "source"


class DatasetSourceGroup(BaseModel):
    """The recorded assets of one stream, or of one source, in a dataset version."""

    stream_id: str | None = None
    stream_name: str | None = None
    source_id: str | None = None
    """None when grouped by stream and the group is a stream."""
    source_count: int
    """How many sources (runs) the group holds."""
    asset_count: int
    video_count: int
    image_count: int
    uncaptured_count: int
    """Assets without captured_at_ns, which a captured_at timeline leaves out."""
    first_captured_at_ns: int | None = None
    last_captured_at_ns: int | None = None
    """The end of the latest capture: its captured_at_ns plus its duration_ns."""
    duration_ns: int
    """The sum of the assets' duration_ns: recorded time, without gaps."""


class TimelineClock(StrEnum):
    """The clock a timeline lays its chunks along: the wall-clock capture time, or one source's media time."""

    captured_at = "captured_at"
    media = "media"


class TimelineSegmentUrls(StrEnum):
    """Where a timeline playlist's segments are fetched from.

    proxy: the Dataset API's asset download, with the bearer token; signed: Cloud Storage URLs good for 10 minutes.
    """

    proxy = "proxy"
    signed = "signed"


class TimelineChunk(BaseModel):
    asset_uuid: str
    mime_type: str
    source_id: str | None = None
    start_ns: int
    """Where the chunk starts, on the timeline's clock."""
    duration_ns: int
    timestamp_ns: int | None = None
    discontinuity: bool
    """It does not continue the media of the chunk before it in its span: another source, or a jump in its media time."""


class TimelineSpan(BaseModel):
    """Chunks that follow each other without a gap longer than max_gap_ns."""

    start_ns: int
    end_ns: int
    chunks: list[TimelineChunk]


class TimelineGap(BaseModel):
    start_ns: int
    end_ns: int


class TimelineStill(BaseModel):
    """An image on a timeline: one point in time."""

    asset_uuid: str
    mime_type: str
    source_id: str | None = None
    at_ns: int


class DatasetTimeline(BaseModel):
    """One stream's or source's assets along one clock."""

    dataset_uuid: str
    dataset_version: int
    stream_id: str | None = None
    source_id: str | None = None
    clock: TimelineClock
    from_ns: int | None = None
    to_ns: int | None = None
    start_ns: int | None = None
    end_ns: int | None = None
    spans: list[TimelineSpan]
    gaps: list[TimelineGap]
    overlapped: list[TimelineChunk]
    """Chunks wholly covered by the chunks before them, left out of the spans."""
    stills: list[TimelineStill]
    unplaced_count: int
    """Assets of the group without a time on this clock, left out."""
    truncated: bool
    """More assets than limit: the timeline stops at the last one answered."""
