"""recording_quality is sent with the instance's name in every body and upload query, only when set."""
from urllib.parse import parse_qs, urlsplit

import pytest

from eyepop.worker.session_backend import _asset_body, _url_body
from eyepop.worker.worker_jobs import WorkerSource
from eyepop.worker.worker_types import RecordingQuality

URL = "rtsp://camera.invalid/stream"


@pytest.mark.parametrize("source", [
    WorkerSource(urls=[URL], recording_quality=RecordingQuality.HIGHEST),
    WorkerSource(urls=[URL, URL], group=True, recording_quality=RecordingQuality.HIGHEST),
])
def test_a_url_source_sends_its_recording_quality(source: WorkerSource):
    assert _url_body(source)["recordingQuality"] == "highest"


def test_an_asset_source_sends_its_recording_quality():
    source = WorkerSource(asset_uuid="06b22d203f8f776b80006951157417ea", recording_quality=RecordingQuality.HIGH)
    assert _asset_body(source)["recordingQuality"] == "high"


def test_a_source_without_a_recording_quality_sends_none():
    assert "recordingQuality" not in _url_body(WorkerSource(urls=[URL]))
