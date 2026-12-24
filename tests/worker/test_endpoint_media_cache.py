import io
import json
import time
import warnings
from importlib import resources

import aiohttp
import pytest
from aioresponses import CallbackResult, aioresponses

import tests
from eyepop import EyePopSdk
from eyepop.exceptions import DatasetRecordingException
from eyepop.worker.dataset import DatasetRecording
from eyepop.worker.session_backend import _asset_body, _multipart, _url_body
from eyepop.worker.worker_jobs import WorkerSource, _UploadSource
from eyepop.worker.worker_types import DEFAULT_PREDICTION_VERSION, Pop
from tests.worker.base_endpoint_test import BaseEndpointTest
from tests.worker.payload_bytes import payload_bytes

DATASET_UUID = '06b22d203f8f776b80006951157417ea'


class TestEndpointMediaCache(BaseEndpointTest):
    """A session's source records to the media cache with `media_cache_seconds` and `media_cache_reencode`.

    Both go in the source body with the instance's names (`api.SourceDef`), and only when set.
    """

    test_source_id = 'test_source_id'
    test_url = 'rtsp://camera.invalid/stream'

    def _setup_worker(self, mock: aioresponses):
        self.setup_base_mock(mock)
        mock.post(f'{self.test_eyepop_url}/authentication/token', status=200, body=json.dumps(
            {'expires_in': 1000 * 1000, 'token_type': 'Bearer', 'access_token': self.test_access_token}))
        mock.get(f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}',
                 body=json.dumps({'pop': Pop(components=[]).model_dump()}))

    def _mock_source(self, mock: aioresponses):
        def load_from(url, **kwargs) -> CallbackResult:
            return CallbackResult(status=200, body=json.dumps(
                {'source_id': self.test_source_id, 'seconds': 0,
                 'system_timestamp': time.time() * 1000 * 1000 * 1000}))

        mock.patch(f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}/source?mode=queue&processing=sync',
                   callback=load_from)

    def _assert_body(self, mock: aioresponses, expected: dict):
        mock.assert_called_with(
            f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}/source?mode=queue&processing=sync',
            method='PATCH',
            headers={
                'Accept': 'application/jsonl',
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {self.test_access_token}'
            },
            data=json.dumps(expected),
            timeout=aiohttp.ClientTimeout(total=None, sock_read=600))

    @aioresponses()
    def test_load_from_sends_the_recording(self, mock: aioresponses):
        self._setup_worker(mock)
        with EyePopSdk.sync_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            self._mock_source(mock)
            with warnings.catch_warnings():
                # The SDK's own warnings are UserWarning. Not every warning: aioresponses raises a
                # DeprecationWarning on Python 3.14 (asyncio.iscoroutinefunction) on each request.
                warnings.simplefilter("error", UserWarning)
                endpoint.load_from(self.test_url, media_cache_seconds=600, media_cache_reencode=True).predict()

            self._assert_body(mock, {
                'sourceType': 'URL',
                'url': self.test_url,
                'version': DEFAULT_PREDICTION_VERSION,
                'mediaCacheSeconds': 600,
                'mediaCacheReencode': True,
            })

    @aioresponses()
    def test_load_from_omits_the_recording_when_unset(self, mock: aioresponses):
        self._setup_worker(mock)
        with EyePopSdk.sync_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            self._mock_source(mock)
            endpoint.load_from(self.test_url).predict()

            self._assert_body(mock, {
                'sourceType': 'URL',
                'url': self.test_url,
                'version': DEFAULT_PREDICTION_VERSION,
            })

    @aioresponses()
    async def test_upload_warns_at_submit_that_reencode_has_no_effect(self, mock: aioresponses):
        # A session's upload routes take mediaCacheSeconds but not mediaCacheReencode: the call that
        # asks for it is warned, once, where it is made, and the upload goes on without it.
        self._setup_worker(mock)
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            mock.post(f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}'
                      f'/source?mode=queue&processing=sync&version={DEFAULT_PREDICTION_VERSION}',
                      body=json.dumps({'source_id': self.test_source_id, 'seconds': 0,
                                       'system_timestamp': time.time() * 1000 * 1000 * 1000}))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                job = await endpoint.upload(resources.files(tests) / 'test.jpg', media_cache_reencode=True)
                submitted = [w for w in caught if issubclass(w.category, UserWarning)]
                self.assertIsNotNone(await job.predict())
            self.assertEqual([str(w.message) for w in submitted], [
                'media_cache_reencode is not taken by a session for an upload, and has no effect; '
                'it applies to a url or an asset'])
            self.assertEqual(submitted[0].filename, __file__)
            self.assertEqual(len([w for w in caught if issubclass(w.category, UserWarning)]), 1)

    @aioresponses()
    def test_load_from_sends_the_dataset_in_the_source(self, mock: aioresponses):
        # the instance's source definition takes dataset as the pipeline API's setSource does (AIW-229)
        self._setup_worker(mock)
        with EyePopSdk.sync_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            self._mock_source(mock)
            endpoint.load_from(self.test_url, dataset={'uuid': DATASET_UUID, 'pop_name': 'sdk-py'}).predict()

            self._assert_body(mock, {
                'sourceType': 'URL',
                'url': self.test_url,
                'version': DEFAULT_PREDICTION_VERSION,
                'dataset': {'uuid': DATASET_UUID, 'popName': 'sdk-py'},
            })

    @aioresponses()
    def test_load_from_sends_the_stream_in_the_source(self, mock: aioresponses):
        self._setup_worker(mock)
        with EyePopSdk.sync_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            self._mock_source(mock)
            endpoint.load_from(self.test_url, dataset={
                'uuid': DATASET_UUID, 'stream_id': 'cam-7', 'stream_name': 'Loading dock'}).predict()
            self._assert_body(mock, {
                'sourceType': 'URL',
                'url': self.test_url,
                'version': DEFAULT_PREDICTION_VERSION,
                'dataset': {'uuid': DATASET_UUID, 'streamId': 'cam-7', 'streamName': 'Loading dock'},
            })

    @aioresponses()
    async def test_a_bad_stream_is_refused_before_any_request(self, mock: aioresponses):
        self._setup_worker(mock)
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            self._mock_source(mock)
            with pytest.raises(ValueError, match='stream_name needs a dataset.stream_id'):
                await endpoint.load_from(self.test_url, dataset={'uuid': DATASET_UUID, 'streamName': 'Loading dock'})
            with pytest.raises(ValueError, match='must not hold control characters'):
                await endpoint.load_from_group(['https://images.example/a.jpg'],
                                               dataset={'uuid': DATASET_UUID, 'streamId': 'cam\x7f7'})
            sent = [key for key in mock.requests if 'mode=queue' in str(key[1])]
            self.assertEqual(sent, [])

    @aioresponses()
    async def test_load_from_group_sends_the_dataset_and_retention_in_the_group(self, mock: aioresponses):
        # a group is recorded as any source is (AIW-231): dataset and mediaCacheSeconds on the group's own body
        self._setup_worker(mock)
        urls = ['https://images.example/a.jpg', 'https://images.example/b.jpg']
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            self._mock_source(mock)
            job = await endpoint.load_from_group(urls, media_cache_seconds=900, dataset={'uuid': DATASET_UUID})
            await job.predict()
            self._assert_body(mock, {
                'sourceType': 'GROUP',
                'sources': [{'sourceType': 'URL', 'url': url} for url in urls],
                'version': DEFAULT_PREDICTION_VERSION,
                'mediaCacheSeconds': 900,
                'dataset': {'uuid': DATASET_UUID},
            })

    @aioresponses()
    async def test_a_short_retention_is_refused_before_anything_is_sent(self, mock: aioresponses):
        self._setup_worker(mock)
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            with pytest.raises(ValueError, match='below the 600'):
                await endpoint.load_from(self.test_url, media_cache_seconds=599, dataset={'uuid': DATASET_UUID})
            # the connect's preempt aside, no source went to the instance
            self.assertFalse(any(url.query.get('mode') == 'queue' for _, url in mock.requests))

    @aioresponses()
    async def test_the_instances_dataset_refusal_is_typed_and_not_asked_again(self, mock: aioresponses):
        # the instance answers {error, reason, message}; a dataset code is raised as DatasetRecordingException
        # at once, though a 503 the instance could not answer is asked again
        self._setup_worker(mock)
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            mock.patch(f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}/source?mode=queue&processing=sync',
                       status=503, payload={'error': 'service unavailable', 'reason': 'dataset_not_configured',
                                            'message': 'this instance keeps no dataset recordings'})
            job = await endpoint.load_from(self.test_url, dataset={'uuid': DATASET_UUID})
            with pytest.raises(DatasetRecordingException) as raised:
                await job.predict()
        self.assertEqual((raised.value.code, raised.value.status, raised.value.message),
                         ('dataset_not_configured', 503, 'this instance keeps no dataset recordings'))
        patches = [url for method, url in mock.requests if method == 'PATCH' and url.query.get('mode') == 'queue']
        self.assertEqual(len(mock.requests[('PATCH', patches[0])]), 1)


    @aioresponses()
    async def test_a_dataset_unavailable_is_asked_again_but_a_refusal_is_not(self, mock: aioresponses):
        # dataset_unavailable is worth retrying: its 503 is asked again as any 503; dataset_refused is not
        self._setup_worker(mock)
        source_url = f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}/source?mode=queue&processing=sync'
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            mock.patch(source_url, status=503, payload={
                'error': 'service unavailable', 'reason': 'dataset_unavailable', 'message': 'retry'})
            self._mock_source(mock)
            job = await endpoint.load_from(self.test_url, dataset={'uuid': DATASET_UUID})
            await job.predict()
            mock.patch(source_url, status=503, payload={
                'error': 'unprocessable', 'reason': 'dataset_refused', 'message': 'no uploads for this token'})
            refused = await endpoint.load_from(self.test_url, dataset={'uuid': DATASET_UUID})
            with pytest.raises(DatasetRecordingException) as raised:
                await refused.predict()
        self.assertEqual(raised.value.code, 'dataset_refused')
        patches = [url for method, url in mock.requests if method == 'PATCH' and url.query.get('mode') == 'queue']
        self.assertEqual(len(mock.requests[('PATCH', patches[0])]), 3, 'unavailable, its retry, refused')

    @aioresponses()
    async def test_a_refusal_whose_body_is_not_json_stays_the_http_error(self, mock: aioresponses):
        self._setup_worker(mock)
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            mock.patch(f'{self.test_worker_url}/pipelines/{self.test_pipeline_id}/source?mode=queue&processing=sync',
                       status=400, body='<html>bad request</html>', content_type='text/html')
            job = await endpoint.load_from(self.test_url, dataset={'uuid': DATASET_UUID})
            with pytest.raises(aiohttp.ClientResponseError) as raised:
                await job.predict()
        self.assertNotIsInstance(raised.value, DatasetRecordingException)
        self.assertEqual(raised.value.status, 400)

    @aioresponses()
    async def test_an_asset_source_with_a_dataset_is_refused_before_it_is_sent(self, mock: aioresponses):
        self._setup_worker(mock)
        async with EyePopSdk.async_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            with pytest.raises(ValueError, match='cannot record an asset source'):
                await endpoint.load_asset('an-asset', dataset={'uuid': DATASET_UUID})
        # the connect's preempt aside, no source went to the instance
        self.assertFalse(any(url.query.get('mode') == 'queue' for _, url in mock.requests))

    @aioresponses()
    def test_the_sync_endpoint_refuses_an_asset_source_with_a_dataset(self, mock: aioresponses):
        self._setup_worker(mock)
        with EyePopSdk.sync_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            with pytest.raises(ValueError, match='cannot record an asset source'):
                endpoint.load_asset('an-asset', dataset=DatasetRecording(uuid=DATASET_UUID))
        # the connect's preempt aside, no source went to the instance
        self.assertFalse(any(url.query.get('mode') == 'queue' for _, url in mock.requests))

    @aioresponses()
    def test_the_sync_endpoint_sends_the_dataset_and_reads_its_status(self, mock: aioresponses):
        self._setup_worker(mock)
        with EyePopSdk.sync_worker(
                eyepop_url=self.test_eyepop_url,
                secret_key=self.test_eyepop_secret_key,
                pop_id=self.test_eyepop_pop_id,
        ) as endpoint:
            self._mock_source(mock)
            endpoint.load_from(self.test_url, dataset=DatasetRecording(uuid=DATASET_UUID, annotate=False)).predict()
            mock.get(f'{self.test_worker_url}/media/v2.a-recording/dataset', payload={
                'mediaId': 'v2.a-recording', 'datasetUuid': DATASET_UUID, 'annotate': False, 'popName': 'p',
                'credential': 'uploader', 'startedAt': '2026-12-15T10:00:00Z', 'endedAt': None,
                'lastSeenAt': '2026-12-15T10:00:00Z', 'coveredNs': None, 'lostFlushes': 0,
                'chunks': {'pending': 1, 'done': 0, 'dropped': 0}, 'drops': {}, 'assets': 0, 'bytesUploaded': 0})
            status = endpoint.dataset_status('v2.a-recording')
            self._assert_body(mock, {
                'sourceType': 'URL',
                'url': self.test_url,
                'version': DEFAULT_PREDICTION_VERSION,
                'dataset': {'uuid': DATASET_UUID, 'annotate': False},
            })
        self.assertEqual((status.media_id, status.chunks.pending), ('v2.a-recording', 1))


def test_an_asset_source_body_has_no_dataset_without_one():
    assert 'dataset' not in _asset_body(WorkerSource(asset_uuid='an-asset'))


async def test_an_upload_carries_the_dataset_as_a_part():
    # an upload's options go as parts of its multipart body, as roi and camera do; dataset forces multipart
    source = WorkerSource(uploads=[_UploadSource(lambda: io.BytesIO(b'jpeg'), 'image/jpeg')],
                          dataset=DatasetRecording(uuid=DATASET_UUID, pop_name='sdk-py'))
    parts = {part.headers['Content-Disposition'].split('name="')[1].split('"')[0]: part
             for part, _, _ in _multipart(source)._parts}
    assert set(parts) == {'dataset', 'file'}
    assert json.loads(await payload_bytes(parts['dataset'])) == {'uuid': DATASET_UUID, 'popName': 'sdk-py'}



STREAM = DatasetRecording(uuid=DATASET_UUID, stream_id='cam-7', stream_name='Loading dock')
STREAM_WIRE = {'uuid': DATASET_UUID, 'streamId': 'cam-7', 'streamName': 'Loading dock'}


def test_a_session_url_and_group_body_carry_the_stream():
    # the instance's source routes decode dataset strictly before eyepop-worker 4.34.37: unset is absent
    assert _url_body(WorkerSource(urls=['rtsp://camera.invalid/1'], dataset=STREAM))['dataset'] == STREAM_WIRE
    group = _url_body(WorkerSource(urls=['https://images.example/a.jpg', 'https://images.example/b.jpg'],
                                   dataset=STREAM))
    assert (group['sourceType'], group['dataset']) == ('GROUP', STREAM_WIRE)
    assert _url_body(WorkerSource(urls=['rtsp://camera.invalid/1'],
                                  dataset=DatasetRecording(uuid=DATASET_UUID)))['dataset'] == {'uuid': DATASET_UUID}
    assert _asset_body(WorkerSource(asset_uuid='an-asset', dataset=STREAM))['dataset'] == STREAM_WIRE


@pytest.mark.parametrize(('dataset', 'wire'), [
    (STREAM, STREAM_WIRE),
    (DatasetRecording(uuid=DATASET_UUID, stream_id='cam-9', stream_name=''), {'uuid': DATASET_UUID, 'streamId': 'cam-9'}),
    (DatasetRecording(uuid=DATASET_UUID), {'uuid': DATASET_UUID}),
])
async def test_an_upload_and_a_group_upload_carry_the_stream_in_the_dataset_part(dataset: DatasetRecording,
                                                                                 wire: dict[str, str]):
    for uploads in ([_UploadSource(lambda: io.BytesIO(b'jpeg'), 'image/jpeg')],
                    [_UploadSource(lambda: io.BytesIO(b'a'), 'image/jpeg'),
                     _UploadSource(lambda: io.BytesIO(b'b'), 'image/jpeg')]):
        parts = {part.headers['Content-Disposition'].split('name="')[1].split('"')[0]: part
                 for part, _, _ in _multipart(WorkerSource(uploads=uploads, dataset=dataset))._parts}
        assert json.loads(await payload_bytes(parts['dataset'])) == wire
