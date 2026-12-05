"""What a pipeline's dataset output writes to an asset, and how list_assets finds it (AIW-211, MTC-303)."""
import json
import re
from urllib.parse import parse_qs, unquote, urlsplit

from aioresponses import CallbackResult, aioresponses

from eyepop import EyePopSdk
from eyepop.data.data_types import Asset, AssetImport, AssetInclusionMode, AssetSourceMetadata
from tests.data.base_endpoint_test import BaseEndpointTest

METADATA = {
    "origin": "pipeline", "stream_id": "gate-1", "stream_name": "Gate 1", "source_id": "s-1",
    "media_id": "v1.abc", "timestamp_ns": 2_000_000_000, "captured_at_ns": 1_764_000_000_000_000_000,
    "pop": "people", "tags": ["site:berlin"],
}


def test_an_asset_carries_its_source_metadata():
    asset = Asset.model_validate({"uuid": "a", "source_metadata": METADATA})
    assert asset.source_metadata == AssetSourceMetadata(**METADATA)
    assert Asset(uuid="b").source_metadata is None
    assert AssetSourceMetadata(origin="pipeline").tags == []


def test_an_asset_import_sends_its_source_metadata():
    asset_import = AssetImport(url="https://i/a.jpg", source_metadata=AssetSourceMetadata(**METADATA))
    assert asset_import.model_dump(exclude_none=True)["source_metadata"] == METADATA
    assert "source_metadata" not in AssetImport(url="https://i/a.jpg").model_dump(exclude_none=True)


class TestListAssetsBySourceMetadata(BaseEndpointTest):

    @aioresponses()
    def test_list_assets_filters_by_tags_stream_source_and_capture_time(self, mock: aioresponses):
        self.setup_base_mock(mock)
        mock.post(f'{self.test_eyepop_url}/authentication/token', status=200, body=json.dumps(
            {'expires_in': 1000 * 1000, 'token_type': 'Bearer', 'access_token': self.test_access_token}))
        asked: list[str] = []

        def list_assets(url, **kwargs) -> CallbackResult:
            asked.append(str(url))
            return CallbackResult(status=200, body=json.dumps([{"uuid": "a", "source_metadata": METADATA}]))

        mock.get(re.compile(rf'{re.escape(self.test_data_url)}/assets\?.*'), callback=list_assets, repeat=True)

        with EyePopSdk.sync_data(eyepop_url=self.test_eyepop_url, secret_key=self.test_eyepop_secret_key,
                                 account_id=self.test_eyepop_account_id) as endpoint:
            assets = endpoint.list_assets(
                self.test_dataset_id, inclusion_mode=AssetInclusionMode.all_assets,
                include_tags=["site:berlin", "camera gate"], stream_id="gate-1", source_id="s-1",
                captured_at_from_ns=10, captured_at_to_ns=20)
            endpoint.list_assets(self.test_dataset_id)

        self.assertEqual(assets[0].source_metadata, AssetSourceMetadata(**METADATA))
        # The mock hands the callback the url quoted once more than aiohttp sends it.
        filtered, bare = ({name: [unquote(value) for value in values]
                           for name, values in parse_qs(urlsplit(url).query).items()} for url in asked)
        self.assertEqual(sorted(filtered["include_tag"]), ["camera gate", "site:berlin"])
        self.assertEqual((filtered["stream_id"], filtered["source_id"]), (["gate-1"], ["s-1"]))
        self.assertEqual((filtered["captured_at_from_ns"], filtered["captured_at_to_ns"]), (["10"], ["20"]))
        for name in ("include_tag", "stream_id", "source_id", "captured_at_from_ns", "captured_at_to_ns"):
            self.assertNotIn(name, bare)
