import asyncio
import typing
from typing import BinaryIO, Callable, List, Optional

import aiohttp

from eyepop.data.data_endpoint import DataEndpoint, _warn_if_worker_release
from eyepop.data.data_jobs import DataJob, EvaluateJob, InferJob
from eyepop.data.data_types import (
    AliasResolution,
    AnnotationInclusionMode,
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
    CreateWorkflowBody,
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
    EvaluateResponse,
    EventHandler,
    ExportedBy,
    ExportedUrlResponse,
    InferRequest,
    InferRunInfo,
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
from eyepop.data.types import Roi
from eyepop.data.types.vlm import AutoPromptConfig, AutoTask
from eyepop.syncify import SyncEndpoint, run_coro_thread_save

SyncEventHandler = Callable[[ChangeEvent], None]


class SyncDataJob:
    def __init__(self, job: DataJob, event_loop):
        self.job = job
        self.event_loop = event_loop

    def result(self) -> Asset:
        result = run_coro_thread_save(self.event_loop, self.job.result())
        return result # type: ignore [no-any-return]

    def cancel(self):
        run_coro_thread_save(self.event_loop, self.job.cancel())


class SyncInferJob:
    def __init__(self, job: InferJob, event_loop):
        self.job = job
        self.event_loop = event_loop

    @property
    def run_info(self) -> InferRunInfo | None:
        return self.job.run_info

    def predict(self) -> dict[str, typing.Any]:
        result = run_coro_thread_save(self.event_loop, self.job.predict())
        return result # type: ignore [no-any-return]

    def cancel(self):
        run_coro_thread_save(self.event_loop, self.job.cancel())


class SyncEvaluateJob:
    def __init__(self, job: EvaluateJob, event_loop):
        self.job = job
        self.event_loop = event_loop

    @property
    def response(self) -> EvaluateResponse | None:
        return run_coro_thread_save(self.event_loop, self.job.response)

    def cancel(self):
        run_coro_thread_save(self.event_loop, self.job.cancel())


def wrap_event_handler(event_handler: SyncEventHandler) -> EventHandler:
    async def async_event_handler(event: ChangeEvent):
        await asyncio.to_thread(event_handler, event)
    return async_event_handler

async def null_event_handler(_: ChangeEvent):
    pass

class SyncDataEndpoint(SyncEndpoint):
    event_handlers: dict[SyncEventHandler, EventHandler]

    def __init__(self, endpoint: DataEndpoint):
        super().__init__(endpoint)
        self.event_handlers = {}

    """ Event handlers """
    def add_account_event_handler(self, event_handler: SyncEventHandler):
        async_event_handler = wrap_event_handler(event_handler)
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.add_account_event_handler(async_event_handler)
        )
        self.event_handlers[event_handler] = async_event_handler


    def remove_account_event_handler(self, event_handler: SyncEventHandler):
        async_event_handler = self.event_handlers.pop(event_handler, null_event_handler)
        if async_event_handler is null_event_handler:
            return
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.remove_account_event_handler(async_event_handler)
        )

    def add_dataset_event_handler(self, dataset_uuid: str, event_handler: SyncEventHandler):
        async_event_handler = wrap_event_handler(event_handler)
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.add_dataset_event_handler(dataset_uuid, async_event_handler)
        )
        self.event_handlers[event_handler] = async_event_handler

    def remove_dataset_event_handler(self, dataset_uuid: str, event_handler: SyncEventHandler):
        async_event_handler = self.event_handlers.pop(event_handler, null_event_handler)
        if async_event_handler is null_event_handler:
            return
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.remove_dataset_event_handler(dataset_uuid, async_event_handler)
        )

    def remove_all_dataset_event_handlers(self, dataset_uuid: str):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.remove_all_dataset_event_handlers(dataset_uuid)
        )

    """ Model methods """

    def list_datasets(
            self,
            include_hero_asset: bool = False,
            modifiable_version_only: bool | None = None,
            account_uuid: str | None = None
    ) -> List[Dataset]:
        return run_coro_thread_save(self.event_loop, self.endpoint.list_datasets(  # type: ignore [no-any-return]
            include_hero_asset=include_hero_asset,
            modifiable_version_only=modifiable_version_only,
            account_uuid=account_uuid,
        ))

    def create_dataset(
            self, dataset: DatasetCreate,
            account_uuid: str | None = None
    ) -> Dataset:
        return run_coro_thread_save(self.event_loop, self.endpoint.create_dataset(  # type: ignore [no-any-return]
            dataset=dataset,
            account_uuid=account_uuid
        ))

    def get_dataset(self, dataset_uuid: str, dataset_version: int | None = None, include_stats: bool = False, modifiable_version_only: bool | None = None) -> Dataset:
        return run_coro_thread_save(self.event_loop, self.endpoint.get_dataset(dataset_uuid, dataset_version, include_stats, modifiable_version_only)) # type: ignore [no-any-return]

    def update_dataset(self, dataset_uuid: str, dataset: DatasetUpdate, start_auto_annotate: bool = True) -> Dataset:
        return run_coro_thread_save(self.event_loop, self.endpoint.update_dataset(dataset_uuid, dataset, start_auto_annotate)) # type: ignore [no-any-return]

    def delete_dataset(self, dataset_uuid: str) -> None:
        return run_coro_thread_save(self.event_loop, self.endpoint.delete_dataset(dataset_uuid)) # type: ignore [no-any-return]

    def analyze_dataset_version(self, dataset_uuid: str, dataset_version: int | None = None) -> None:
        return run_coro_thread_save(self.event_loop, self.endpoint.analyze_dataset_version(dataset_uuid, dataset_version)) # type: ignore [no-any-return]

    def auto_annotate_dataset_version(self, dataset_uuid: str, dataset_version: int | None = None, max_assets: int | None = None) -> None:
        return run_coro_thread_save(self.event_loop, self.endpoint.auto_annotate_dataset_version(dataset_uuid, dataset_version, max_assets)) # type: ignore [no-any-return]

    def create_auto_annotate_job(self, dataset_uuid: str, create: AutoAnnotateJobCreate,
                                 dataset_version: int | None = None) -> AutoAnnotateJob:
        return run_coro_thread_save(self.event_loop, # type: ignore [no-any-return]
                                    self.endpoint.create_auto_annotate_job(dataset_uuid, create, dataset_version))

    def list_auto_annotate_jobs(self, dataset_uuid: str, status: AutoAnnotateJobStatus | None = None,
                                limit: int = 100, offset: int = 0, sort: str = "created_at",
                                order: str = "desc") -> Page[AutoAnnotateJob]:
        return run_coro_thread_save(self.event_loop, # type: ignore [no-any-return]
                                    self.endpoint.list_auto_annotate_jobs(dataset_uuid, status, limit, offset,
                                                                          sort, order))

    def get_auto_annotate_job(self, job_uuid: str) -> AutoAnnotateJob:
        return run_coro_thread_save(self.event_loop, # type: ignore [no-any-return]
                                    self.endpoint.get_auto_annotate_job(job_uuid))

    def list_auto_annotate_job_items(self, job_uuid: str, status: AutoAnnotateJobItemStatus | None = None,
                                     limit: int = 100, offset: int = 0) -> Page[AutoAnnotateJobItem]:
        return run_coro_thread_save(self.event_loop, # type: ignore [no-any-return]
                                    self.endpoint.list_auto_annotate_job_items(job_uuid, status, limit, offset))

    def stop_auto_annotate_job(self, job_uuid: str) -> AutoAnnotateJob:
        return run_coro_thread_save(self.event_loop, # type: ignore [no-any-return]
                                    self.endpoint.stop_auto_annotate_job(job_uuid))

    def resume_auto_annotate_job(self, job_uuid: str) -> AutoAnnotateJob:
        return run_coro_thread_save(self.event_loop, # type: ignore [no-any-return]
                                    self.endpoint.resume_auto_annotate_job(job_uuid))

    def delete_auto_annotate_job(self, job_uuid: str) -> None:
        run_coro_thread_save(self.event_loop, self.endpoint.delete_auto_annotate_job(job_uuid))

    def wait_for_auto_annotate_job(self, job_uuid: str, timeout: float | None = None,
                                   poll_interval: float = 30.0) -> AutoAnnotateJob:
        return run_coro_thread_save(self.event_loop, # type: ignore [no-any-return]
                                    self.endpoint.wait_for_auto_annotate_job(job_uuid, timeout, poll_interval))

    def freeze_dataset_version(self, dataset_uuid: str, dataset_version: Optional[int] = None) -> Dataset:
        return run_coro_thread_save(self.event_loop, # type: ignore [no-any-return]
                                    self.endpoint.freeze_dataset_version(dataset_uuid, dataset_version))

    def delete_dataset_version(self, dataset_uuid: str, dataset_version: int) -> Dataset:
        return run_coro_thread_save(self.event_loop, # type: ignore [no-any-return]
                                    self.endpoint.delete_dataset_version(dataset_uuid, dataset_version))

    def delete_annotations(self, dataset_uuid: str, dataset_version: int,
                           user_reviews: typing.Sequence[UserReview] = (UserReview.unknown,)):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.delete_annotations(dataset_uuid, dataset_version, user_reviews)
        )

    def create_dataset_auto_annotate(
            self,
            auto_annotate_create: DatasetAutoAnnotateCreate,
            dataset_uuid: str,
            dataset_version: int | None = None,
    ):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.create_dataset_auto_annotate(
                auto_annotate_create=auto_annotate_create,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version
            )
        )

    def update_dataset_auto_annotate(
            self,
            auto_annotate_update: DatasetAutoAnnotateUpdate,
            dataset_uuid: str,
            auto_annotate: AutoAnnotate,
            source: str,
            dataset_version: int | None = None,
    ):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.update_dataset_auto_annotate(
                auto_annotate_update=auto_annotate_update,
                dataset_uuid=dataset_uuid,
                auto_annotate=auto_annotate,
                source=source,
                dataset_version=dataset_version
            )
        )

    def list_dataset_auto_annotates(
            self,
            dataset_uuid: str,
            dataset_version: int | None = None,
            auto_annotate: AutoAnnotate | None = None,
            source: str | None = None,
    ) -> typing.Sequence[DatasetAutoAnnotate]:
        return run_coro_thread_save( # type: ignore [no-any-return]
            self.event_loop,
            self.endpoint.list_dataset_auto_annotates(
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                auto_annotate=auto_annotate,
                source=source,
            )
        )

    """" Asset methods """

    def upload_asset_job(
            self, stream: BinaryIO,
            mime_type: str,
            dataset_uuid: str,
            dataset_version: int | None = None,
            external_id: str | None = None,
            sync_transform: bool | None = None,
            no_transform: bool | None = None,
            on_ready: Callable[[DataJob], None] | None = None,
            timeout: aiohttp.ClientTimeout | None = aiohttp.ClientTimeout(total=None, sock_read=600)
    ) -> DataJob | SyncDataJob:
        if on_ready is not None:
            raise TypeError("'on_ready' callback not supported for sync endpoints. "
                            "Use 'EyePopSdk.async_data()` to create "
                            "an endpoint with callback support")
        job = run_coro_thread_save(
            self.event_loop,
            self.endpoint.upload_asset_job(
                stream=stream,
                mime_type=mime_type,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                external_id=external_id,
                sync_transform=sync_transform,
                no_transform=no_transform,
                on_ready=None,
                timeout=timeout
            )
        )
        return SyncDataJob(job, self.event_loop)

    def import_asset_job(
            self,
            asset_import: AssetImport,
            dataset_uuid: str,
            dataset_version: Optional[int] = None,
            external_id: Optional[str] = None,
            partition: Optional[str] = None,
            sync_transform: bool | None = None,
            no_transform: bool | None = None,
            on_ready: Callable[[DataJob], None] | None = None,
            timeout: aiohttp.ClientTimeout | None = aiohttp.ClientTimeout(total=None, sock_read=600)
    ) -> DataJob | SyncDataJob:
        if on_ready is not None:
            raise TypeError("'on_ready' callback not supported for sync endpoints. "
                            "Use 'EyePopSdk.async_data()` to create "
                            "an endpoint with callback support")
        job = run_coro_thread_save(
            self.event_loop,
            self.endpoint.import_asset_job(
                asset_import=asset_import,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                external_id=external_id,
                partition=partition,
                sync_transform=sync_transform,
                no_transform=no_transform,
                on_ready=None,
                timeout=timeout
            )
        )
        return SyncDataJob(job, self.event_loop)

    def list_assets(
            self,
            dataset_uuid: str,
            dataset_version: Optional[int] = None,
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
    ) -> List[Asset]:
        return run_coro_thread_save( # type: ignore [no-any-return]
            self.event_loop,
            self.endpoint.list_assets(
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                include_annotations=include_annotations,
                inclusion_mode=inclusion_mode,
                annotation_inclusion_mode=annotation_inclusion_mode,
                include_partitions=include_partitions,
                include_auto_annotates=include_auto_annotates,
                include_sources=include_sources,
                stream_id=stream_id,
                source_id=source_id,
                captured_at_from_ns=captured_at_from_ns,
                captured_at_to_ns=captured_at_to_ns,
                include_tags=include_tags,
            )
        )

    def list_dataset_sources(
            self,
            dataset_uuid: str,
            group_by: SourceGrouping | None = None,
            dataset_version: int | None = None,
    ) -> list[DatasetSourceGroup]:
        return run_coro_thread_save( # type: ignore [no-any-return]
            self.event_loop,
            self.endpoint.list_dataset_sources(dataset_uuid, group_by=group_by, dataset_version=dataset_version),
        )

    def get_dataset_timeline(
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
        return run_coro_thread_save( # type: ignore [no-any-return]
            self.event_loop,
            self.endpoint.get_dataset_timeline(
                dataset_uuid, stream_id=stream_id, source_id=source_id, from_ns=from_ns, to_ns=to_ns, clock=clock,
                max_gap_ns=max_gap_ns, limit=limit, dataset_version=dataset_version,
            ),
        )

    def get_dataset_timeline_playlist(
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
        return run_coro_thread_save( # type: ignore [no-any-return]
            self.event_loop,
            self.endpoint.get_dataset_timeline_playlist(
                dataset_uuid, stream_id=stream_id, source_id=source_id, from_ns=from_ns, to_ns=to_ns, clock=clock,
                max_gap_ns=max_gap_ns, limit=limit, dataset_version=dataset_version, segment_urls=segment_urls,
            ),
        )

    def get_asset(self, asset_uuid: str, dataset_uuid: Optional[str] = None,
                  dataset_version: Optional[int] = None, include_annotations: bool = False,
                  include_sources: list[str] | None = None) -> Asset:
        return run_coro_thread_save( # type: ignore [no-any-return]
            self.event_loop,
            self.endpoint.get_asset(
                asset_uuid=asset_uuid,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                include_annotations=include_annotations,
                include_sources=include_sources)
        )

    def delete_asset(self, asset_uuid: str, dataset_uuid: Optional[str] = None,
                     dataset_version: Optional[int] = None):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.delete_asset(
                asset_uuid=asset_uuid,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version)
        )

    def resurrect_asset(self, asset_uuid: str, dataset_uuid: str, from_dataset_version: int,
                        into_dataset_version: Optional[int] = None):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.resurrect_asset(
                asset_uuid=asset_uuid,
                dataset_uuid=dataset_uuid,
                from_dataset_version=from_dataset_version,
                into_dataset_version=into_dataset_version)
        )

    def update_asset_ground_truth(self, asset_uuid: str, dataset_uuid: Optional[str] = None,
                                  dataset_version: Optional[int] = None,
                                  ground_truth: Optional[Prediction] = None):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.update_asset_ground_truth(
                asset_uuid=asset_uuid,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                ground_truth=ground_truth)
        )

    def delete_asset_ground_truth(self, asset_uuid: str, dataset_uuid: Optional[str] = None,
                                  dataset_version: Optional[int] = None):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.delete_asset_ground_truth(
                asset_uuid=asset_uuid,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version)
        )

    def update_asset_auto_annotation_status(self, asset_uuid: str, auto_annotate: AutoAnnotate,
                                            user_review: UserReview, dataset_uuid: Optional[str] = None,
                                            dataset_version: Optional[int] = None):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.update_asset_auto_annotation_status(
                asset_uuid=asset_uuid,
                auto_annotate=auto_annotate,
                user_review=user_review,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version)
        )

    def download_asset(
            self,
            asset_uuid: str,
            dataset_uuid: Optional[str] = None,
            dataset_version: Optional[int] = None,
            transcode_mode: TranscodeMode = TranscodeMode.original,
            start_timestamp: int | None = None,
            end_timestamp: int | None = None,
            url_type: AssetUrlType | None = None,
    ) -> typing.BinaryIO | DownloadResponse:
        result = run_coro_thread_save(
            self.event_loop,
            self.endpoint.download_asset(
                asset_uuid=asset_uuid,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                transcode_mode=transcode_mode,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                url_type=url_type
            )
        )
        if isinstance(result, DownloadResponse):
            return result
        else:
            return self._async_reader_to_sync_binary_io(result)

    def add_asset_annotation(
            self,
            asset_uuid: str,
            predictions: typing.Sequence[Prediction] = (),
            auto_annotate: AutoAnnotate | None = None,
            source: str | None = None,
            user_review: UserReview | None = None,
            approved_threshold: float | None = None,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
    ):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.add_asset_annotation(
                asset_uuid=asset_uuid,
                predictions=predictions,
                auto_annotate=auto_annotate,
                source=source,
                user_review=user_review,
                approved_threshold=approved_threshold,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
            )
        )

    def update_asset_annotation_approval(
            self,
            asset_uuid: str,
            auto_annotate: AutoAnnotate | None = None,
            source: str | None = None,
            user_review: UserReview | None = None,
            approved_threshold: float | None = None,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
    ):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.update_asset_annotation_approval(
                asset_uuid=asset_uuid,
                auto_annotate=auto_annotate,
                source=source,
                user_review=user_review,
                approved_threshold=approved_threshold,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
            )
        )

    def add_asset_roi(
            self,
            asset_uuid: str,
            roi: Roi,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
    ):
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.add_asset_roi(
                asset_uuid=asset_uuid,
                roi=roi,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
            )
        )

    def delete_asset_roi(
            self,
            asset_uuid: str,
            name: str,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None
    ) -> None:
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.delete_asset_roi(
                asset_uuid=asset_uuid,
                name=name,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
            )
        )

    """ Model methods """

    def list_models(self, account_uuid: str | None = None) -> List[Model]:
        return run_coro_thread_save(self.event_loop, self.endpoint.list_models(account_uuid=account_uuid)) # type: ignore [no-any-return]

    def create_model(self, model: ModelCreate, account_uuid: str | None = None) -> Model:
        return run_coro_thread_save(self.event_loop, self.endpoint.create_model(model=model, account_uuid=account_uuid)) # type: ignore [no-any-return]

    def upload_model_artifact(self, model_uuid: str, model_format: ModelExportFormat, artifact_name: str,
                                    stream: BinaryIO, mime_type: str = 'application/octet-stream',
                                    exported_by: ExportedBy = ExportedBy.eyepop,
                                    variant: dict[str, str | list[str]] | None = None):
        run_coro_thread_save(self.event_loop, self.endpoint.upload_model_artifact(model_uuid, model_format, artifact_name, stream, mime_type, exported_by, variant))

    def create_model_from_dataset(self, dataset_uuid: str, dataset_version: int, model: ModelCreate, start_training: bool = True) -> Model:
        return run_coro_thread_save(self.event_loop, self.endpoint.create_model_from_dataset(dataset_uuid, dataset_version, model, start_training)) # type: ignore [no-any-return]

    def get_model(self, model_uuid: str) -> Model:
        return run_coro_thread_save(self.event_loop, self.endpoint.get_model(model_uuid)) # type: ignore [no-any-return]

    def get_model_progress(self, model_uuid: str) -> ModelTrainingProgress:
        return run_coro_thread_save(self.event_loop, self.endpoint.get_model_progress(model_uuid)) # type: ignore [no-any-return]

    def update_model(self, model_uuid: str, model: ModelUpdate) -> Model:
        return run_coro_thread_save(self.event_loop, self.endpoint.update_model(model_uuid, model)) # type: ignore [no-any-return]

    def delete_model(self, model_uuid: str):
        run_coro_thread_save(self.event_loop, self.endpoint.delete_model(model_uuid))

    def train_model(self, model_uuid: str) -> Model:
        return run_coro_thread_save(self.event_loop, self.endpoint.train_model(model_uuid)) # type: ignore [no-any-return]

    def publish_model(self, model_uuid: str) -> Model:
        return run_coro_thread_save(self.event_loop, self.endpoint.publish_model(model_uuid)) # type: ignore [no-any-return]

    """ Model aliases methods """

    def list_model_aliases(self, account_uuid: str | None = None) -> list[ModelAlias]:
        return run_coro_thread_save(self.event_loop, self.endpoint.list_model_aliases(account_uuid=account_uuid)) # type: ignore [no-any-return]

    def create_model_alias(self, model_alias: ModelAliasCreate, dry_run: bool = False, account_uuid: str | None = None) -> ModelAlias:
        return run_coro_thread_save(self.event_loop, self.endpoint.create_model_alias(model_alias, dry_run=dry_run, account_uuid=account_uuid)) # type: ignore [no-any-return]

    def get_model_alias(self, name: str) -> ModelAlias:
        return run_coro_thread_save(self.event_loop, self.endpoint.get_model_alias(name)) # type: ignore [no-any-return]

    def delete_model_alias(self, name: str):
        run_coro_thread_save(self.event_loop, self.endpoint.delete_model_alias(name))

    def update_model_alias(self, name: str, model_alias: ModelAliasUpdate) -> ModelAlias:
        return run_coro_thread_save(self.event_loop, self.endpoint.update_model_alias(name, model_alias)) # type: ignore [no-any-return]

    def set_model_alias_tag(self, name: str, tag: str, model_uuid: str):
        run_coro_thread_save(self.event_loop, self.endpoint.set_model_alias_tag(name, tag, model_uuid))

    def delete_model_alias_tag(self, name: str, tag: str):
        run_coro_thread_save(self.event_loop, self.endpoint.delete_model_alias_tag(name, tag))

    """ Arrow im and export methods """

    def export_assets(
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
    ) -> typing.BinaryIO:
        async_stream_reader = run_coro_thread_save(
            self.event_loop,
            self.endpoint.export_assets(
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                asset_uuids=asset_uuids,
                model_uuid=model_uuid,
                transcode_mode=transcode_mode,
                asset_url_type=asset_url_type,
                inclusion_mode=inclusion_mode,
                annotation_inclusion_mode=annotation_inclusion_mode,
                include_external_ids=include_external_ids,
                freeze_dataset_version=freeze_dataset_version,
                include_partitions=include_partitions,
                include_auto_annotates=include_auto_annotates,
                include_sources=include_sources,
            )
        )
        sync_io = self._async_reader_to_sync_binary_io(async_stream_reader)
        return sync_io

    def import_assets(
            self,
            arrow_stream: BinaryIO,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
            model_uuid: str | None = None
    ) -> None:
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.import_assets(
                arrow_stream=arrow_stream,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                model_uuid=model_uuid
            )
        )

    def model_training_audits(
            self,
            model_uuids: list[str]
    ) -> list[ModelTrainingAuditRecord]:
        return run_coro_thread_save( # type: ignore [no-any-return]
            self.event_loop,
            self.endpoint.model_training_audits(
                model_uuids=model_uuids
            )
        )

    def export_model_urls(
            self,
            model_uuids: list[str],
            model_formats: list[ModelExportFormat],
            device_name: str | None = None,
            variant: dict[str, str] | None = None
    ) -> list[ExportedUrlResponse]:
        return run_coro_thread_save( # type: ignore [no-any-return]
            self.event_loop,
            self.endpoint.export_model_urls(
                model_uuids=model_uuids,
                model_formats=model_formats,
                device_name=device_name,
                variant=variant,
            )
        )

    def export_model_artifacts(
            self,
            model_uuids: list[str],
            model_formats: list[ModelExportFormat],
            device_name: str | None = None,
            artifact_type: ArtifactType | None = None,
            variant: dict[str, str] | None = None
    ) -> typing.BinaryIO:
        async_stream_reader = run_coro_thread_save(
            self.event_loop,
            self.endpoint.export_model_artifacts(
                model_uuids=model_uuids,
                model_formats=model_formats,
                device_name=device_name,
                artifact_type=artifact_type,
                variant=variant,
            )
        )
        sync_io = self._async_reader_to_sync_binary_io(async_stream_reader)
        return sync_io

    def resolve_aliases(self, aliases: list[str]) -> list[AliasResolution]:
        return run_coro_thread_save( self.event_loop,self.endpoint.resolve_aliases(aliases))

    def model_training_event(
            self,
            model_training_event: ModelTrainingEvent,
            model_uuid: str
    ) -> None:
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.model_training_event(
                model_training_event=model_training_event,
                model_uuid=model_uuid
            )
        )

    def qc_ai_hub_model_export(
            self,
            model_uuid: str,
            export_params: list[QcAiHubExportParams]
    ) -> None:
        run_coro_thread_save(
            self.event_loop,
            self.endpoint.qc_ai_hub_model_export(
                model_uuid=model_uuid,
                export_params=export_params
            )
        )

    # --- Workflow Endpoints ---
    def start_workflow(
        self,
        template_name: str,
        workflow_create: CreateWorkflowBody,
        account_uuid: str | None = None
    ):
        return run_coro_thread_save(
            self.event_loop,
            self.endpoint.start_workflow(
                template_name=template_name,
                workflow_create=workflow_create,
                account_uuid=account_uuid
            )
        )

    def get_workflow(
            self,
            workflow_id: str,
            account_uuid: str | None = None):
        return run_coro_thread_save(
            self.event_loop,
            self.endpoint.get_workflow(workflow_id, account_uuid=account_uuid)
        )

    def list_workflows(
        self,
        dataset_uuid: list[str] | None = None,
        model_uuid: list[str] | None = None,
        phase: list | None = None,
        account_uuid: str | None = None
    ):
        return run_coro_thread_save(
            self.event_loop,
            self.endpoint.list_workflows(
                dataset_uuid=dataset_uuid,
                model_uuid=model_uuid,
                phase=phase,
                account_uuid=account_uuid,
            )
        )

    """ VLM Api [EXPERIMENTAL] """

    def infer_asset(
            self,
            asset_uuid: str,
            infer_request: InferRequest,
            dataset_uuid: str | None = None,
            dataset_version: int | None = None,
            transcode_mode: TranscodeMode | None = None,
            start_timestamp: int | None = None,
            end_timestamp: int | None = None,
            priority: str | None = None,
    ) -> SyncInferJob:
        job = run_coro_thread_save(
            self.event_loop,
            self.endpoint.infer_asset(
                asset_uuid=asset_uuid,
                infer_request=infer_request,
                dataset_uuid=dataset_uuid,
                dataset_version=dataset_version,
                transcode_mode=transcode_mode,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                priority=priority,
            )
        )
        return SyncInferJob(job, self.event_loop)

    def evaluate_dataset(
            self,
            evaluate_request: EvaluateRequest,
    ) -> SyncEvaluateJob:
        job = run_coro_thread_save(
            self.event_loop,
            self.endpoint.evaluate_dataset(
                evaluate_request=evaluate_request,
            )
        )
        return SyncEvaluateJob(job, self.event_loop)

    """ Vlm Ability Management Api """
    def list_vlm_ability_groups(
            self,
            account_uuid: str | None = None,
    ) -> list[VlmAbilityGroupResponse]:
        return run_coro_thread_save(self.event_loop, self.endpoint.list_vlm_ability_groups(account_uuid))

    def create_vlm_ability_group(self, create: VlmAbilityGroupCreate, account_uuid: str | None = None) -> VlmAbilityGroupResponse:
        return run_coro_thread_save(self.event_loop, self.endpoint.create_vlm_ability_group(create, account_uuid))

    def get_vlm_ability_group(self, vlm_ability_group_uuid: str) -> VlmAbilityGroupResponse:
        return run_coro_thread_save(self.event_loop, self.endpoint.get_vlm_ability_group(vlm_ability_group_uuid))

    def update_vlm_ability_group(self, vlm_ability_group_uuid: str, update: VlmAbilityGroupUpdate) -> VlmAbilityGroupResponse:
        return run_coro_thread_save(self.event_loop, self.endpoint.update_vlm_ability_group(vlm_ability_group_uuid, update))

    def delete_vlm_ability_group(self, vlm_ability_group_uuid: str):
        run_coro_thread_save(self.event_loop, self.endpoint.delete_vlm_ability_group(vlm_ability_group_uuid))

    def list_vlm_abilities(
            self,
            account_uuid: str | None = None,
            vlm_ability_group_uuid: str | None = None,
    ) -> list[VlmAbilityResponse]:
        return run_coro_thread_save(self.event_loop, self.endpoint.list_vlm_abilities(account_uuid, vlm_ability_group_uuid))

    def create_vlm_ability(
            self,
            create: VlmAbilityCreate,
            account_uuid: str | None = None,
            vlm_ability_group_uuid: str | None = None,
    ) -> VlmAbilityResponse:
        _warn_if_worker_release(create, stacklevel=2)
        return run_coro_thread_save(self.event_loop, self.endpoint._create_vlm_ability(create, account_uuid, vlm_ability_group_uuid))

    def refine_vlm_ability(
            self,
            vlm_ability_uuid: str,
            auto_prompt: AutoPromptConfig | None = None,
            auto_task: AutoTask | None = None,
    ) -> VlmAbilityResponse:
        return run_coro_thread_save(self.event_loop, self.endpoint.refine_vlm_ability(
            vlm_ability_uuid=vlm_ability_uuid,
            auto_prompt=auto_prompt,
            auto_task=auto_task,
        ))

    def clone_vlm_ability(
            self,
            vlm_ability_uuid: str,
            account_uuid: str | None = None,
            name: str | None = None,
            default_alias_name: str | None = None,
    ) -> VlmAbilityResponse:
        return run_coro_thread_save(self.event_loop, self.endpoint.clone_vlm_ability(vlm_ability_uuid, account_uuid, name, default_alias_name))

    def get_vlm_ability(self, vlm_ability_uuid: str) -> VlmAbilityResponse:
        return run_coro_thread_save(self.event_loop, self.endpoint.get_vlm_ability(vlm_ability_uuid))

    def update_vlm_ability(self, vlm_ability_uuid: str, update: VlmAbilityUpdate) -> VlmAbilityResponse:
        _warn_if_worker_release(update, stacklevel=2)
        return run_coro_thread_save(self.event_loop, self.endpoint._update_vlm_ability(vlm_ability_uuid, update))

    def delete_vlm_ability(self, vlm_ability_uuid: str):
        run_coro_thread_save(self.event_loop, self.endpoint.delete_vlm_ability(vlm_ability_uuid))

    def publish_vlm_ability(
            self,
            vlm_ability_uuid: str,
            alias_name: str | None = None,
            tag_name: str | None = None,
    ) -> VlmAbilityResponse:
        return run_coro_thread_save(self.event_loop, self.endpoint.publish_vlm_ability(vlm_ability_uuid, alias_name, tag_name))

    def add_vlm_ability_alias(
            self,
            vlm_ability_uuid: str,
            alias_name: str,
            tag_name: str | None
    ) -> VlmAbilityResponse:
        return run_coro_thread_save(self.event_loop, self.endpoint.add_vlm_ability_alias(vlm_ability_uuid, alias_name, tag_name))

    def remove_vlm_ability_alias(
            self,
            vlm_ability_uuid: str,
            alias_name: str,
            tag_name: str,
    ) -> VlmAbilityResponse:
        return run_coro_thread_save(self.event_loop, self.endpoint.remove_vlm_ability_alias(vlm_ability_uuid, alias_name, tag_name))

    def list_vlm_ability_evaluations(self, vlm_ability_uuid: str) -> list[DatasetAutoAnnotate]:
        return run_coro_thread_save(self.event_loop, self.endpoint.list_vlm_ability_evaluations(vlm_ability_uuid))

    def get_vlm_ability_evaluation(self, vlm_ability_uuid: str, source: str) -> DatasetAutoAnnotate:
        return run_coro_thread_save(self.event_loop, self.endpoint.get_vlm_ability_evaluation(vlm_ability_uuid, source))

    def start_vlm_ability_evaluation(self, vlm_ability_uuid: str, evaluate_request: EvaluateRequest) -> DatasetAutoAnnotate:
        return run_coro_thread_save(self.event_loop, self.endpoint.start_vlm_ability_evaluation(vlm_ability_uuid, evaluate_request))


