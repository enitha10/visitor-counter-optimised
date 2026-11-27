"""YOLOv8n-face detector: boxes, scores and 5 landmarks (eyes, nose, mouth corners)."""
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

REG_MAX = 16
STRIDES = (8, 16, 32)


@dataclass
class Detection:
    bbox: np.ndarray  # [x1, y1, x2, y2] float, source-frame pixels
    score: float
    kps: np.ndarray  # (5, 2): left eye, right eye, nose, left mouth, right mouth (image left/right)

    @property
    def size(self):
        return min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])


class Detector:
    def __init__(self, model_path, input_size, conf, nms_iou=0.45, session=None, interp="area"):
        if input_size % 32:
            raise ValueError("det_input_size must be a multiple of 32")
        self.model_path = model_path
        self.size = input_size
        self.conf = conf
        self.nms_iou = nms_iou
        self.interp = cv2.INTER_LINEAR if interp == "linear" else cv2.INTER_AREA
        if 0.0 < conf < 1.0:
            self._conf_logit = float(np.log(conf / (1.0 - conf)))
        elif conf <= 0.0:
            self._conf_logit = -np.inf
        else:
            self._conf_logit = np.inf
        self._dfl_bins = np.arange(REG_MAX, dtype=np.float32)
        self._canvas = None
        self._canvas_shape = None
        self._last_rh_rw = None
        self._anchors_cache = {}
        if session is None:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.log_severity_level = 3
            session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.session = session
        self.input_name = self.session.get_inputs()[0].name

    def _get_anchors(self, fh, fw):
        key = (fh, fw)
        anc = self._anchors_cache.get(key)
        if anc is None:
            ys, xs = np.mgrid[0:fh, 0:fw]
            anc = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) + 0.5
            self._anchors_cache[key] = anc
        return anc

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        # INTER_AREA averages every source pixel; plain bilinear skips most of them at a 4x shrink and
        # aliases fine detail, which costs the detector its smallest faces.
        rh, rw = round(h * scale), round(w * scale)
        resized = cv2.resize(frame, (rw, rh), interpolation=self.interp)

        # Pad only up to the next multiple of 32 instead of full square self.size x self.size,
        # preserving exact pixel resolution while avoiding wasted inference on empty padding rows.
        pad_h = max(32, ((rh + 31) // 32) * 32)
        pad_w = max(32, ((rw + 31) // 32) * 32)
        if self._canvas_shape != (pad_h, pad_w):
            self._canvas = np.full((pad_h, pad_w, 3), 114, np.uint8)
            self._canvas_shape = (pad_h, pad_w)
            self._last_rh_rw = None
        if self._last_rh_rw != (rh, rw):
            self._canvas.fill(114)
            self._last_rh_rw = (rh, rw)
        self._canvas[:rh, :rw] = resized
        # YOLO models are trained on RGB; swapRB converts the BGR frame.
        blob = cv2.dnn.blobFromImage(self._canvas, 1 / 255.0, swapRB=True)
        outputs = self.session.run(None, {self.input_name: blob})

        boxes, scores, kpss = [], [], []
        score_ch = 4 * REG_MAX
        for out in outputs:
            fh, fw = out.shape[2], out.shape[3]
            stride = pad_h // fh
            raw_scores = out[0, score_ch].ravel()
            idx = np.flatnonzero(raw_scores >= self._conf_logit)
            if idx.size == 0:
                continue
            score = 1.0 / (1.0 + np.exp(-raw_scores[idx]))
            p = out[0].reshape(out.shape[1], -1)[:, idx].T  # (kept, 64 + 1 + 15)
            anchor = self._get_anchors(fh, fw)[idx]
            dfl = p[:, :score_ch].reshape(-1, 4, REG_MAX)
            dfl = np.exp(dfl - dfl.max(axis=2, keepdims=True))
            dist = (dfl / dfl.sum(axis=2, keepdims=True)) @ self._dfl_bins
            box = np.concatenate([anchor - dist[:, :2], anchor + dist[:, 2:]], axis=1) * stride
            kps = p[:, score_ch + 1 :].reshape(-1, 5, 3)[:, :, :2]
            kps = (kps * 2.0 + (anchor[:, None, :] - 0.5)) * stride
            boxes.append(box)
            scores.append(score)
            kpss.append(kps)
        if not boxes:
            return []

        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        kpss = np.concatenate(kpss) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.nms_iou)
        return [Detection(boxes[i], float(scores[i]), kpss[i]) for i in np.array(idx).ravel()]
