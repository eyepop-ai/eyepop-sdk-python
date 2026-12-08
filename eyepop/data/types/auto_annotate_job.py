import enum
from datetime import datetime
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from eyepop.data.types.dataset import AutoAnnotateParams
from eyepop.data.types.enums import AutoAnnotate


class AutoAnnotateJobStatus(enum.StrEnum):
    queued = enum.auto()
    running = enum.auto()
    stopping = enum.auto()
    completed = enum.auto()
    stopped = enum.auto()
    failed = enum.auto()


TERMINAL_AUTO_ANNOTATE_JOB_STATUSES = frozenset({
    AutoAnnotateJobStatus.completed,
    AutoAnnotateJobStatus.stopped,
    AutoAnnotateJobStatus.failed,
})


class AutoAnnotateJobStopReason(enum.StrEnum):
    user_requested = enum.auto()
    budget_exhausted = enum.auto()
    credentials_expired = enum.auto()
    annotator_unavailable = enum.auto()
    failure_threshold = enum.auto()
    dataset_deleted = enum.auto()
    internal_error = enum.auto()


class AutoAnnotateJobItemStatus(enum.StrEnum):
    pending = enum.auto()
    in_flight = enum.auto()
    succeeded = enum.auto()
    failed = enum.auto()
    skipped = enum.auto()


class AutoAnnotateJobSortField(enum.StrEnum):
    review_priority = enum.auto()
    created_at = enum.auto()
    captured_at = enum.auto()


class SortOrder(enum.StrEnum):
    asc = enum.auto()
    desc = enum.auto()


class AutoAnnotateJobFilter(BaseModel):
    """Which of the dataset version's accepted assets a job annotates; every given condition must hold."""

    asset_uuids: list[str] | None = None
    partitions: list[str] | None = None
    tags: list[str] | None = None
    stream_id: str | None = None
    source_id: str | None = None
    captured_at_from_ns: int | None = Field(default=None, description="Inclusive lower bound.")
    captured_at_to_ns: int | None = Field(default=None, description="Exclusive upper bound.")
    skip_annotated: bool = Field(
        default=True,
        description="Skip assets that already have an auto annotation from the same annotator and parameters.",
    )
    exclude_ground_truth: bool = False
    exclude_user_reviewed: bool = False


class AutoAnnotateJobSort(BaseModel):
    """The order a job processes its assets in; ties go by the assets' creation order."""

    field: AutoAnnotateJobSortField = AutoAnnotateJobSortField.review_priority
    order: SortOrder = SortOrder.desc


class AutoAnnotateJobCreate(BaseModel):
    """An auto-annotate job: `source_model_uuid` is required for `ep_model` and allowed for nothing else."""

    auto_annotate: AutoAnnotate
    auto_annotate_params: AutoAnnotateParams | None = None
    source_model_uuid: str | None = None
    filter: AutoAnnotateJobFilter | None = None
    sort: AutoAnnotateJobSort | None = None
    max_assets: int | None = None
    max_milli_compute_units: int | None = None


class AutoAnnotateJob(BaseModel):
    model_config = ConfigDict(extra="ignore")

    uuid: str
    dataset_uuid: str
    dataset_version: int = Field(
        description="The version the job writes to: it moves to the new modifiable version when its version is frozen."
    )
    initial_dataset_version: int
    auto_annotate: AutoAnnotate
    auto_annotate_params: AutoAnnotateParams | None = None
    source_model_uuid: str | None = None
    annotation_source: str = Field(
        description="The `source` of the annotations the job writes: pass it in `include_sources` to `get_asset` "
        "or `list_assets` with `include_annotations=True` to get them."
    )
    filter: AutoAnnotateJobFilter
    sort: AutoAnnotateJobSort
    max_assets: int
    max_milli_compute_units: int | None = None
    status: AutoAnnotateJobStatus
    stop_reason: AutoAnnotateJobStopReason | None = None
    last_error: str | None = None
    total_assets: int
    succeeded_assets: int
    failed_assets: int
    skipped_assets: int
    pending_assets: int
    consumed_milli_compute_units: int
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    heartbeat_at: datetime | None = None

    @property
    def is_finished(self) -> bool:
        return self.status in TERMINAL_AUTO_ANNOTATE_JOB_STATUSES


class AutoAnnotateJobItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ordinal: int
    asset_uuid: str
    status: AutoAnnotateJobItemStatus
    attempts: int
    milli_compute_units: int
    error: str | None = None
    updated_at: datetime | None = None


T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    """One page of a paginated list: `total` counts every match, `offset` is where this page starts."""

    items: list[T]
    total: int
    limit: int | None
    offset: int
