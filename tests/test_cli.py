"""
Unit tests for Omni-Track CLI parsers and diagnostic tools.
"""

import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import test_cam


def test_parse_args_defaults():
    with patch.object(sys, "argv", ["test_cam.py"]):
        args = test_cam.parse_args()
        assert args.camera is None
        assert args.width == 1920
        assert args.height == 1080


def test_parse_args_custom_camera():
    with patch.object(sys, "argv", ["test_cam.py", "--camera", "2", "--width", "1280", "--height", "720"]):
        args = test_cam.parse_args()
        assert args.camera == 2
        assert args.width == 1280
        assert args.height == 720


def test_parse_args_refuses_negative_camera_and_empty_sizes(capsys):
    import pytest

    for argv in (["--camera", "-1"], ["--width", "0"], ["--height", "-720"], ["--camera", "one"]):
        with patch.object(sys, "argv", ["test_cam.py", *argv]), pytest.raises(SystemExit):
            test_cam.parse_args()
    assert "must be at least" in capsys.readouterr().err


class _DeadCamera:
    released = False

    def isOpened(self):
        return False

    def release(self):
        self.released = True


class _LiveCamera:
    def __init__(self):
        self.frames = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        import numpy as np
        self.frames += 1
        return True, np.zeros((8, 8, 3), np.uint8)

    def set(self, prop, value):
        return True

    def get(self, prop):
        return 8

    def release(self):
        self.released = True


def test_main_fails_when_no_camera_works():
    # A diagnostic must report failure through its exit code so scripts can react.
    with patch.object(sys, "argv", ["test_cam.py", "--camera", "7"]), \
            patch.object(test_cam.cv2, "VideoCapture", return_value=_DeadCamera()):
        assert test_cam.main() == 1


def test_stadium_args_are_validated():
    import pytest
    import stadium_elite

    args = stadium_elite.parse_args(["--conf", "0.3", "--slice-size", "512"])
    assert (args.conf, args.slice_size) == (0.3, 512)
    for bad in (["--conf", "0"], ["--conf", "1.5"], ["--slice-size", "0"]):
        with pytest.raises(SystemExit):
            stadium_elite.parse_args(bad)


def test_camera_backend_per_platform():
    assert test_cam.camera_backend("win32") == test_cam.cv2.CAP_DSHOW
    assert test_cam.camera_backend("linux") == test_cam.cv2.CAP_ANY
    assert test_cam.camera_backend("darwin") == test_cam.cv2.CAP_ANY


def test_app_does_not_hard_code_directshow():
    # app.py loads GPU models on import, so check its source instead.
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "cv2.CAP_DSHOW" not in source


def test_unopened_cameras_are_released():
    cams = []

    def make(*_):
        cams.append(_DeadCamera())
        return cams[-1]

    with patch.object(sys, "argv", ["test_cam.py"]), patch.object(test_cam.cv2, "VideoCapture", make):
        assert test_cam.main() == 1
    assert len(cams) == 4 and all(c.released for c in cams)


def test_feed_stops_when_the_window_is_closed():
    # Closing the window with its X button used to leave the loop running, reopening it.
    cam = _LiveCamera()
    with patch.object(sys, "argv", ["test_cam.py", "--camera", "0"]), \
            patch.object(test_cam.cv2, "VideoCapture", return_value=cam), \
            patch.object(test_cam.cv2, "imshow"), \
            patch.object(test_cam.cv2, "waitKey", return_value=-1), \
            patch.object(test_cam.cv2, "destroyAllWindows"), \
            patch.object(test_cam.cv2, "getWindowProperty", side_effect=[1.0, 1.0, 0.0]):
        assert test_cam.main() == 0
    assert cam.frames == 4  # the probe read, then three shown frames
    assert cam.released


def test_feed_stops_on_escape():
    cam = _LiveCamera()
    with patch.object(sys, "argv", ["test_cam.py", "--camera", "0"]), \
            patch.object(test_cam.cv2, "VideoCapture", return_value=cam), \
            patch.object(test_cam.cv2, "imshow"), \
            patch.object(test_cam.cv2, "waitKey", return_value=27), \
            patch.object(test_cam.cv2, "destroyAllWindows"), \
            patch.object(test_cam.cv2, "getWindowProperty", return_value=1.0):
        assert test_cam.main() == 0
    assert cam.frames == 2


class _DroppingCamera(_LiveCamera):
    """Streams the probe frame and one more, then stops (unplugged)."""

    def read(self):
        ok, frame = super().read()
        return (self.frames <= 2), frame


def test_feed_dropping_out_is_a_failure(capsys):
    cam = _DroppingCamera()
    with patch.object(sys, "argv", ["test_cam.py", "--camera", "0"]), \
            patch.object(test_cam.cv2, "VideoCapture", return_value=cam), \
            patch.object(test_cam.cv2, "imshow"), \
            patch.object(test_cam.cv2, "waitKey", return_value=-1), \
            patch.object(test_cam.cv2, "destroyAllWindows"), \
            patch.object(test_cam.cv2, "getWindowProperty", return_value=1.0):
        assert test_cam.main() == 1
    assert "stopped sending frames" in capsys.readouterr().out
    assert cam.released


def _live_functions():
    """fast_ai_thread from app.py, run against a fake model (app.py loads YOLO on import)."""
    import ast
    import types

    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fast_ai_thread"]
    module = types.ModuleType("live")
    module.time = __import__("time")
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "app.py", "exec"), module.__dict__)
    return module


def test_ai_thread_tracks_each_frame_once():
    import threading
    import time

    import numpy as np

    live = _live_functions()
    calls = []

    class FakeModel:
        def track(self, frame, **kw):
            calls.append(int(frame[0, 0, 0]))
            return [type("R", (), {"boxes": None})()]

    live.fast_model = FakeModel()
    live.is_running = True
    live.latest_frame, live.latest_frame_id = np.full((4, 4, 3), 1, np.uint8), 1
    t = threading.Thread(target=live.fast_ai_thread, daemon=True)
    t.start()
    time.sleep(0.2)
    assert calls == [1]  # the same frame is not tracked over and over
    live.latest_frame, live.latest_frame_id = np.full((4, 4, 3), 2, np.uint8), 2
    time.sleep(0.2)
    live.is_running = False
    t.join(timeout=1)
    assert calls == [1, 2]


def test_live_window_can_be_closed():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "window_closed(LIVE_WINDOW)" in source


class _SilentCamera(_DeadCamera):
    """Opens, but never delivers a frame (an idle virtual camera)."""

    def isOpened(self):
        return True

    def read(self):
        return False, None


def test_a_camera_that_opens_but_streams_nothing_is_skipped():
    made = {}

    def make(idx, _backend):
        made[idx] = _SilentCamera() if idx == 1 else _LiveCamera() if idx == 0 else _DeadCamera()
        return made[idx]

    with patch.object(test_cam.cv2, "VideoCapture", make):
        cap, idx = test_cam.open_first_working([1, 2, 3, 0], log=lambda _m: None)
    assert idx == 0 and cap is made[0]
    assert made[1].released and made[2].released and made[3].released
    assert not made[0].released

    with patch.object(test_cam.cv2, "VideoCapture", lambda *_: _SilentCamera()):
        assert test_cam.open_first_working([0, 1], log=lambda _m: None) == (None, -1)


def test_live_mode_uses_the_frame_checking_probe():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "open_first_working([1, 2, 3, 0]" in source


def test_readme_documents_every_option():
    """Every command-line option of the two scripts appears in the README."""
    import re

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    sources = [(REPO_ROOT / name).read_text(encoding="utf-8") for name in ("stadium_elite.py", "test_cam.py")]
    options = {opt for src in sources for opt in re.findall(r'add_argument\(\s*"(--[\w-]+)"', src)}
    assert options, "no options found"
    missing = sorted(opt for opt in options if f"`{opt}`" not in readme)
    assert not missing, f"options missing from the README: {missing}"
