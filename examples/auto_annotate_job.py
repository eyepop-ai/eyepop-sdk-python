"""Auto-annotate a dataset with a job: create it, watch it, read what it wrote, and stop it.

    EYEPOP_API_KEY=... EYEPOP_ACCOUNT_UUID=... python examples/auto_annotate_job.py \
        --dataset-uuid <uuid> --model-alias eyepop.person:latest --max-assets 20

With --wait the job runs to the end; without, it is stopped after its first annotated asset.
"""

import argparse
import asyncio

from eyepop import EyePopSdk
from eyepop.data.data_errors import DataApiError
from eyepop.data.data_types import (
    AutoAnnotateJob,
    AutoAnnotateJobCreate,
    AutoAnnotateJobItemStatus,
    ChangeEvent,
)


def _progress(job: AutoAnnotateJob) -> str:
    return (
        f"{job.status}: {job.succeeded_assets} succeeded, {job.failed_assets} failed, "
        f"{job.skipped_assets} skipped, {job.pending_assets} pending of {job.total_assets}, "
        f"{job.consumed_milli_compute_units} mCU"
    )


async def main(args: argparse.Namespace) -> None:
    async with EyePopSdk.async_data(disable_ws=False) as endpoint:
        try:
            job = await endpoint.create_auto_annotate_job(
                args.dataset_uuid,
                AutoAnnotateJobCreate(
                    auto_annotate=args.model_alias,
                    max_assets=args.max_assets,
                    max_milli_compute_units=args.max_milli_compute_units,
                ),
            )
        except DataApiError as error:
            raise SystemExit(f"the job was refused: {error.status} {error.code or ''} {error.detail}") from error
        print(f"job {job.uuid} on version {job.dataset_version}: {_progress(job)}")

        async def on_change(event: ChangeEvent) -> None:
            if event.auto_annotate_job_uuid == job.uuid:
                print(_progress(await endpoint.get_auto_annotate_job(job.uuid)))

        await endpoint.add_dataset_event_handler(args.dataset_uuid, on_change)

        async with asyncio.timeout(args.timeout):
            if not args.wait:
                while (job := await endpoint.get_auto_annotate_job(job.uuid)).succeeded_assets == 0:
                    if job.is_finished:
                        break
                    await asyncio.sleep(1)
                if not job.is_finished:
                    print("stopping")
                    await endpoint.stop_auto_annotate_job(job.uuid)
            job = await endpoint.wait_for_auto_annotate_job(job.uuid)
        await endpoint.remove_dataset_event_handler(args.dataset_uuid, on_change)
        print(f"finished {_progress(job)}, stop reason {job.stop_reason}, last error {job.last_error}")

        succeeded = await endpoint.list_auto_annotate_job_items(
            job.uuid, status=AutoAnnotateJobItemStatus.succeeded, limit=1
        )
        for item in succeeded.items:
            asset = await endpoint.get_asset(
                item.asset_uuid,
                dataset_uuid=args.dataset_uuid,
                dataset_version=job.dataset_version,
                include_annotations=True,
                include_sources=[job.annotation_source],
            )
            for annotation in asset.annotations:
                print(f"asset {asset.uuid}: annotation from {annotation.source}: {annotation.predictions}")

        failed = await endpoint.list_auto_annotate_job_items(job.uuid, status=AutoAnnotateJobItemStatus.failed)
        for item in failed.items:
            print(f"failed asset {item.asset_uuid} after {item.attempts} attempts: {item.error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-uuid", required=True)
    parser.add_argument("--model-alias", required=True, help="e.g. eyepop.person:latest")
    parser.add_argument("--max-assets", type=int, default=20)
    parser.add_argument("--max-milli-compute-units", type=int, default=None)
    parser.add_argument("--wait", action="store_true", help="let the job finish instead of stopping it")
    parser.add_argument("--timeout", type=float, default=1800)
    asyncio.run(main(parser.parse_args()))
