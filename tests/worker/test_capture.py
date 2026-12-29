"""`capture` names the mode a camera is opened in; it is sent only when set, and only for one source."""

import pytest
from pydantic import ValidationError

from eyepop.worker.session_backend import _url_body
from eyepop.worker.worker_jobs import WorkerSource
from eyepop.worker.worker_types import CameraCapture

CAMERA = "v4l2:///dev/video0"


def test_a_camera_source_sends_only_what_capture_asks():
    source = WorkerSource(urls=[CAMERA], capture=CameraCapture(fps="30000/1001"))
    assert _url_body(source)["capture"] == {"fps": "30000/1001"}


def test_a_size_and_rate_are_sent_together():
    capture = CameraCapture(width=1920, height=1080, fps="30")
    source = WorkerSource(urls=[CAMERA], capture=capture)
    assert _url_body(source)["capture"] == {"width": 1920, "height": 1080, "fps": "30"}


@pytest.mark.parametrize("exposure", ["auto", "8.3", "33"])
def test_an_exposure_is_sent_on_its_own(exposure: str):
    source = WorkerSource(urls=[CAMERA], capture=CameraCapture(exposure=exposure))
    assert _url_body(source)["capture"] == {"exposure": exposure}


def test_a_source_without_capture_sends_none():
    assert "capture" not in _url_body(WorkerSource(urls=[CAMERA]))


@pytest.mark.parametrize("asked", [
    {"width": 1920},
    {"height": 1080},
    {"width": 32, "height": 32},
    {"fps": "0"},
    {"fps": "fast"},
    {"format": "MJPG"},
    {"exposure": "0.0"},
    {"exposure": "8.33"},
    {"exposure": "8ms"},
])
def test_a_mode_no_camera_could_be_asked_for_is_refused(asked: dict):
    with pytest.raises(ValidationError):
        CameraCapture(**asked)
