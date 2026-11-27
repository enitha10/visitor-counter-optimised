"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort
import psutil

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    physical = psutil.cpu_count(logical=False) or os.cpu_count() or 4
    logical = os.cpu_count() or physical
    if num_threads and num_threads > 0:
        n = int(num_threads)
    elif logical > physical:
        # Leave ~1/3 of SMT threads free for background frame decode/OS to avoid spin contention.
        n = min(logical, max(physical, (logical * 2) // 3))
    else:
        n = physical
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    cv2.setNumThreads(n)
    return n


def create_session(path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "1")
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg.get("num_threads", 0))
    det_session = create_session(cfg["models"]["detector"], n)
    rec_session = create_session(cfg["models"]["recognizer"], n)
    detector = Detector(
        cfg["models"]["detector"],
        cfg["det_input_size"],
        cfg["det_conf"],
        session=det_session,
        interp=cfg.get("det_interp", "area"),
    )
    embedder = Embedder(rec_session)
    return detector, embedder
