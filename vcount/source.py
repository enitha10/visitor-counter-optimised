"""Video input. Every frame comes with its video time in seconds."""
import os
import threading
import time

import cv2


def open_source(src, grab_skip=1):
    return LiveSource(src) if "://" in src else VideoSource(src, grab_skip=grab_skip)


def open_stream(url, timeout_ms=5000):
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms,
        cv2.CAP_PROP_BUFFERSIZE, 1,
    ]
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class VideoSource:
    """Reads every frame of a video in order. Uses cap.grab() on skipped frames to avoid YUV->BGR decode."""

    def __init__(self, path, grab_skip=1):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        self.grab_skip = max(1, int(grab_skip))
        self.frames_read = 0
        self.ended = False

    def read(self, timeout=None):
        """(frame_or_None, video_time_s, read_time) or None at EOF. Skipped frames return frame=None."""
        if self.grab_skip > 1 and (self.frames_read % self.grab_skip) != 0:
            ok = self.cap.grab()
            if not ok:
                self.ended = True
                return None
            self.frames_read += 1
            return None, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, time.perf_counter()

        ok, frame = self.cap.read()
        if not ok:
            self.ended = True
            return None
        self.frames_read += 1
        return frame, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, time.perf_counter()

    def close(self):
        self.cap.release()


class LiveSource:
    """RTSP (or any live URL). A reader thread decodes continuously and keeps only the latest frame,
    so a slow pipeline skips frames instead of falling behind. Reconnects with exponential backoff."""

    def __init__(self, url, open_capture=open_stream, reconnect_s=0.25, max_reconnect_s=5.0):
        self.url = url
        self.open_capture = open_capture
        self.reconnect_s = float(reconnect_s)
        self.max_reconnect_s = float(max_reconnect_s)
        self.frames_read = 0
        self.ended = False  # a live stream never ends on its own
        self._latest = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        offset = 0.0  # keeps video time increasing across reconnects
        last_t = 0.0
        backoff = self.reconnect_s
        while not self._stop.is_set():
            cap = self.open_capture(self.url)
            first_pts = None
            got_frame = False
            if cap is not None and cap.isOpened():
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame is None or frame.size == 0:
                        continue
                    got_frame = True
                    backoff = self.reconnect_s
                    pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if pts <= 0.0 and first_pts is None:
                        pts = time.monotonic()
                    if first_pts is None:
                        first_pts = pts
                    last_t = offset + max(0.0, pts - first_pts)
                    with self._cond:
                        self._latest = (frame, last_t, time.perf_counter())
                        self.frames_read += 1
                        self._cond.notify()
            if cap is not None:
                cap.release()
            if got_frame:
                offset = last_t + 1e-3
            self._stop.wait(backoff)
            backoff = min(self.max_reconnect_s, backoff * 2.0)

    def read(self, timeout=0.5):
        """Latest frame not yet returned, or None if none arrived within timeout."""
        with self._cond:
            if self._latest is None:
                self._cond.wait(timeout)
            item, self._latest = self._latest, None
            return item

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)
