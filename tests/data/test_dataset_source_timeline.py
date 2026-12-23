"""A dataset's recorded sources and their timelines on the data endpoint, against a mocked Dataset API."""

import re
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import parse_qs

import pytest
from aioresponses import aioresponses
from yarl import URL

from eyepop import EyePopSdk
from eyepop.data.data_endpoint import DataEndpoint, _source_filter_query
from eyepop.data.data_types import SourceGrouping, TimelineClock, TimelineSegmentUrls

EYEPOP_URL = "http://example.test"
DATA_URL = "http://example-data.test"
ACCOUNT = "test_account_uuid"
SECRET_KEY = "test secret key"
DATASET = "dataset_uuid"
T0 = 1_766_397_600_000_000_000
MINUTE = 60_000_000_000


@pytest.fixture
def mock() -> aioresponses:
    with aioresponses() as mocked:
        mocked.get(f"{EYEPOP_URL}/configs?account_uuid={ACCOUNT}", payload={"dataset_api_url": DATA_URL}, repeat=True)
        mocked.post(
            f"{EYEPOP_URL}/authentication/token",
            payload={"expires_in": 3600, "token_type": "Bearer", "access_token": "token"},
        )
        yield mocked


@pytest.fixture
async def endpoint(mock: aioresponses) -> AsyncIterator[DataEndpoint]:
    async with EyePopSdk.async_data(eyepop_url=EYEPOP_URL, secret_key=SECRET_KEY, account_id=ACCOUNT) as data:
        yield data


def _requested(mock: aioresponses, method: str) -> list[URL]:
    return [url for (m, url) in mock.requests if m == method and url.host == "example-data.test"]


async def test_list_assets_sends_the_source_filters(mock: aioresponses, endpoint: DataEndpoint):
    # aioresponses matches the query too: answer any
    mock.get(re.compile(rf"^{re.escape(DATA_URL)}/assets\\?"), payload=[])

    await endpoint.list_assets(
        DATASET,
        stream_id="cam-1",
        source_id="run-1",
        captured_at_from_ns=T0,
        captured_at_to_ns=T0 + MINUTE,
        include_tags=["chunk-1", "chunk-2"],
    )

    [url] = _requested(mock, "GET")
    assert url.query["stream_id"] == "cam-1"
    assert url.query["source_id"] == "run-1"
    assert url.query["captured_at_from_ns"] == str(T0)
    assert url.query["captured_at_to_ns"] == str(T0 + MINUTE)
    assert url.query.getall("include_tag") == ["chunk-1", "chunk-2"]


def test_the_source_filters_encode_reserved_characters():
    # aioresponses re-encodes a recorded query, so the encoding is checked on the query the SDK builds
    query = _source_filter_query("cam 1&x", "run+1", None, None, ["chunk:1", "a=b"])

    assert query.endswith("&")
    assert parse_qs(query.rstrip("&")) == {"stream_id": ["cam 1&x"], "source_id": ["run+1"], "include_tag": ["chunk:1", "a=b"]}


async def test_an_asset_answers_its_source_metadata(mock: aioresponses, endpoint: DataEndpoint):
    asset: dict[str, Any] = {
        "uuid": "a1",
        "mime_type": "video/mp2t",
        "source_metadata": {
            "origin": "pipeline",
            "stream_id": "cam-1",
            "source_id": "run-1",
            "timestamp_ns": 0,
            "captured_at_ns": T0,
            "duration_ns": MINUTE,
            "tags": ["chunk:0"],
        },
    }
    mock.get(f"{DATA_URL}/assets/a1?dataset_uuid={DATASET}&include_annotations=false", payload=asset)

    got = await endpoint.get_asset("a1", DATASET)

    assert got.source_metadata is not None
    assert (got.source_metadata.stream_id, got.source_metadata.captured_at_ns, got.source_metadata.duration_ns) == (
        "cam-1",
        T0,
        MINUTE,
    )


async def test_list_dataset_sources(mock: aioresponses, endpoint: DataEndpoint):
    mock.get(
        f"{DATA_URL}/datasets/{DATASET}/sources?dataset_version=2&group_by=source",
        payload=[
            {
                "stream_id": "cam-1",
                "source_id": "run-1",
                "source_count": 1,
                "asset_count": 3,
                "video_count": 3,
                "image_count": 0,
                "uncaptured_count": 0,
                "first_captured_at_ns": T0,
                "last_captured_at_ns": T0 + 3 * MINUTE,
                "duration_ns": 3 * MINUTE,
            }
        ],
    )

    [group] = await endpoint.list_dataset_sources(DATASET, group_by=SourceGrouping.source, dataset_version=2)

    assert (group.stream_id, group.source_id, group.asset_count, group.last_captured_at_ns) == (
        "cam-1",
        "run-1",
        3,
        T0 + 3 * MINUTE,
    )


async def test_get_dataset_timeline_sends_only_the_members_given(mock: aioresponses, endpoint: DataEndpoint):
    chunk = {
        "asset_uuid": "a1",
        "mime_type": "video/mp2t",
        "source_id": "run-1",
        "start_ns": T0,
        "duration_ns": MINUTE,
        "timestamp_ns": 0,
        "discontinuity": False,
    }
    mock.get(
        f"{DATA_URL}/datasets/{DATASET}/timeline?stream_id=cam-1&from_ns={T0}&clock=captured_at",
        payload={
            "dataset_uuid": DATASET,
            "dataset_version": 1,
            "stream_id": "cam-1",
            "source_id": None,
            "clock": "captured_at",
            "from_ns": T0,
            "to_ns": None,
            "start_ns": T0,
            "end_ns": T0 + MINUTE,
            "spans": [{"start_ns": T0, "end_ns": T0 + MINUTE, "chunks": [chunk]}],
            "gaps": [],
            "overlapped": [],
            "stills": [],
            "unplaced_count": 0,
            "truncated": False,
        },
    )

    timeline = await endpoint.get_dataset_timeline(DATASET, stream_id="cam-1", from_ns=T0, clock=TimelineClock.captured_at)

    assert timeline.clock == TimelineClock.captured_at
    assert [c.asset_uuid for c in timeline.spans[0].chunks] == ["a1"]


async def test_get_dataset_timeline_playlist_answers_the_text(mock: aioresponses, endpoint: DataEndpoint):
    playlist = "#EXTM3U\n#EXT-X-ENDLIST\n"
    mock.get(
        f"{DATA_URL}/datasets/{DATASET}/timeline.m3u8?source_id=run-1&segment_urls=signed",
        body=playlist,
        content_type="application/vnd.apple.mpegurl",
    )

    text = await endpoint.get_dataset_timeline_playlist(DATASET, source_id="run-1", segment_urls=TimelineSegmentUrls.signed)

    assert text == playlist
