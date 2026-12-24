import asyncio
import io
import json
import re
import time
from importlib import resources
from typing import Any

import pytest
from aioresponses import CallbackResult, aioresponses

import tests
from eyepop import EyePopSdk
from eyepop.worker.worker_types import Pop
from tests.worker.base_endpoint_test import BaseEndpointTest
from tests.worker.payload_bytes import payload_bytes


class TestEndpointUploadGroup(BaseEndpointTest):
    test_source_id = 'test_group_source_id'
    test_file = resources.files(tests) / 'test.jpg'

    def _setup_auth_and_pop(self, mock: aioresponses):
        self.setup_base_mock(mock)
        mock.post(f'{self.test_eyepop_url}/authentication/token', status=200, body=json.dumps(
            {'expires_in': 1000 * 1000, 'token_type': 'Bearer', 'access_token': self.test_access_token}))

        def get_pop(url, **kwargs) -> CallbackResult:
            if kwargs['headers']['Authorization'] != f'Bearer {self.test_access_token}':
                return CallbackResult(status=401, reason='test auth token expired')
            return CallbackResult(status=200, body=json.dumps({'pop': Pop(components=[]).model_dump()}))

        mock.get(f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}', callback=get_pop)

    @aioresponses()
    def test_sync_upload_group_ok(self, mock: aioresponses):
        self._setup_auth_and_pop(mock)
        with EyePopSdk.sync_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            self.assertBaseMock(mock)
            test_timestamp = time.time() * 1000 * 1000 * 1000

            upload_called = 0

            def upload(url, **kwargs) -> CallbackResult:
                nonlocal upload_called
                upload_called += 1
                if kwargs['headers']['Authorization'] != f'Bearer {self.test_access_token}':
                    return CallbackResult(status=401, reason='test auth token expired')
                # A group is always sent as one multipart request (N 'file' parts),
                # so it carries no top-level image Content-Type header.
                return CallbackResult(status=200, body=json.dumps(
                    {'source_id': self.test_source_id, 'seconds': 0, 'system_timestamp': test_timestamp}))

            mock.post(
                f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}/source?mode=queue&processing=sync&version=3',
                callback=upload)

            job = endpoint.upload_group([self.test_file, self.test_file])
            result = job.predict()
            self.assertIsNotNone(result)
            self.assertEqual(result['source_id'], self.test_source_id)
            self.assertIsNone(job.predict())
            self.assertEqual(upload_called, 1)

    @aioresponses()
    @pytest.mark.asyncio
    async def test_async_upload_group_ok(self, mock: aioresponses):
        self._setup_auth_and_pop(mock)
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            self.assertBaseMock(mock)
            test_timestamp = time.time() * 1000 * 1000 * 1000

            upload_called = 0

            def upload(url, **kwargs) -> CallbackResult:
                nonlocal upload_called
                upload_called += 1
                if kwargs['headers']['Authorization'] != f'Bearer {self.test_access_token}':
                    return CallbackResult(status=401, reason='test auth token expired')
                return CallbackResult(status=200, body=json.dumps(
                    {'source_id': self.test_source_id, 'seconds': 0, 'system_timestamp': test_timestamp}))

            mock.post(
                f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}/source?mode=queue&processing=sync&version=3',
                callback=upload)

            job = await endpoint.upload_group([self.test_file, self.test_file, self.test_file])
            result = await job.predict()
            self.assertIsNotNone(result)
            self.assertEqual(result['source_id'], self.test_source_id)
            self.assertIsNone(await job.predict())
            self.assertEqual(upload_called, 1)

    @aioresponses()
    @pytest.mark.asyncio
    async def test_empty_group_rejected(self, mock: aioresponses):
        self._setup_auth_and_pop(mock)
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            with self.assertRaises(ValueError):
                await endpoint.upload_group([])


DATASET_UUID = '06b22d203f8f776b80006951157417ea'
GROUP_SOURCE = re.compile(r'.*/pipelines/test_pipeline_id/source\?.*')


def _part_names(writer: Any) -> list[str]:
    return [part.headers['Content-Disposition'].split('name="')[1].split('"')[0] for part, _, _ in writer._parts]


async def _dataset_part(writer: Any) -> Any:
    for part, _, _ in writer._parts:
        if 'name="dataset"' in part.headers['Content-Disposition']:
            return json.loads(await payload_bytes(part))
    return None


class TestEndpointUploadGroupDataset(BaseEndpointTest):
    """A session's multipart group upload carries `dataset` as one part and `mediaCacheSeconds` as a query member."""

    test_source_id = TestEndpointUploadGroup.test_source_id
    test_file = TestEndpointUploadGroup.test_file
    _setup_auth_and_pop = TestEndpointUploadGroup._setup_auth_and_pop

    def _capture(self, mock: aioresponses) -> list[tuple[Any, Any]]:
        seen: list[tuple[Any, Any]] = []

        def upload(url, **kwargs) -> CallbackResult:
            seen.append((url, kwargs['data']))
            return CallbackResult(status=200, body=json.dumps(
                {'source_id': self.test_source_id, 'seconds': 0, 'system_timestamp': time.time() * 1e9}))

        mock.post(GROUP_SOURCE, callback=upload, repeat=True)
        return seen

    async def _check(self, seen: list[tuple[Any, Any]], files: int):
        self.assertEqual(len(seen), 1)
        url, writer = seen[0]
        self.assertEqual(url.query['mediaCacheSeconds'], '900')
        self.assertEqual(_part_names(writer), ['dataset'] + ['file'] * files)
        self.assertEqual(await _dataset_part(writer), {'uuid': DATASET_UUID, 'popName': 'sdk-py'})

    @aioresponses()
    @pytest.mark.asyncio
    async def test_async_upload_group_sends_dataset_and_retention(self, mock: aioresponses):
        self._setup_auth_and_pop(mock)
        seen = self._capture(mock)
        async with EyePopSdk.async_worker(eyepop_url=self.test_eyepop_url, secret_key=self.test_eyepop_secret_key,
                                          pop_id=self.test_eyepop_pop_id) as endpoint:
            job = await endpoint.upload_group([self.test_file, self.test_file], media_cache_seconds=900,
                                              dataset={'uuid': DATASET_UUID, 'pop_name': 'sdk-py'})
            await job.predict()
            await self._check(seen, 2)

    @aioresponses()
    @pytest.mark.asyncio
    async def test_async_upload_stream_group_sends_dataset_and_retention(self, mock: aioresponses):
        self._setup_auth_and_pop(mock)
        seen = self._capture(mock)
        async with EyePopSdk.async_worker(eyepop_url=self.test_eyepop_url, secret_key=self.test_eyepop_secret_key,
                                          pop_id=self.test_eyepop_pop_id) as endpoint:
            job = await endpoint.upload_stream_group(
                [io.BytesIO(b'a'), io.BytesIO(b'b'), io.BytesIO(b'c')], mime_types=['image/jpeg'] * 3,
                media_cache_seconds=900, dataset={'uuid': DATASET_UUID, 'pop_name': 'sdk-py'})
            await job.predict()
            await self._check(seen, 3)

    @aioresponses()
    def test_sync_upload_group_and_stream_group_send_dataset_and_retention(self, mock: aioresponses):
        self._setup_auth_and_pop(mock)
        first = self._capture(mock)
        with EyePopSdk.sync_worker(eyepop_url=self.test_eyepop_url, secret_key=self.test_eyepop_secret_key,
                                   pop_id=self.test_eyepop_pop_id) as endpoint:
            endpoint.upload_group([self.test_file, self.test_file], media_cache_seconds=900,
                                  dataset={'uuid': DATASET_UUID, 'pop_name': 'sdk-py'}).predict()
            asyncio.run(self._check(first, 2))
            first.clear()
            with open(str(self.test_file), 'rb') as a, open(str(self.test_file), 'rb') as b:
                endpoint.upload_stream_group([a, b], media_cache_seconds=900,
                                             dataset={'uuid': DATASET_UUID, 'pop_name': 'sdk-py'}).predict()
            asyncio.run(self._check(first, 2))

    @aioresponses()
    @pytest.mark.asyncio
    async def test_async_upload_group_sends_the_stream_in_the_dataset_part(self, mock: aioresponses):
        self._setup_auth_and_pop(mock)
        seen = self._capture(mock)
        async with EyePopSdk.async_worker(eyepop_url=self.test_eyepop_url, secret_key=self.test_eyepop_secret_key,
                                          pop_id=self.test_eyepop_pop_id) as endpoint:
            await (await endpoint.upload_group([self.test_file, self.test_file], dataset={
                'uuid': DATASET_UUID, 'stream_id': 'cam-7', 'stream_name': 'Loading dock'})).predict()
            await (await endpoint.upload_stream_group([io.BytesIO(b'a')], mime_types=['image/jpeg'], dataset={
                'uuid': DATASET_UUID, 'streamId': 'cam-9'})).predict()
        self.assertEqual(len(seen), 2)
        self.assertEqual(await _dataset_part(seen[0][1]),
                         {'uuid': DATASET_UUID, 'streamId': 'cam-7', 'streamName': 'Loading dock'})
        self.assertEqual(await _dataset_part(seen[1][1]), {'uuid': DATASET_UUID, 'streamId': 'cam-9'})
