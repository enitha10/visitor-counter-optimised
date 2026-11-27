"""ArcFace embeddings and the per-visitor gallery they are matched against."""
import cv2
import numpy as np


class Embedder:
    """InsightFace ArcFace (w600k_mbf). Takes an aligned 112x112 BGR crop, as InsightFace does."""

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def embed(self, aligned_bgr):
        # Same preprocessing as insightface ArcFaceONNX: (x - 127.5) / 127.5, BGR -> RGB via swapRB.
        blob = cv2.dnn.blobFromImage(aligned_bgr, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        out = self.session.run(None, {self.input_name: blob})
        v = out[0][0].astype(np.float32, copy=False)
        # Unit length, so the dot product of two embeddings is their cosine similarity.
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0.0 else v

    def embed_batch(self, aligned_bgr_list):
        """Embed a list of 112x112 BGR crops in one ONNX Runtime call. Returns (N, 512) unit float32 array."""
        if not aligned_bgr_list:
            return np.empty((0, 512), dtype=np.float32)
        if len(aligned_bgr_list) == 1:
            return self.embed(aligned_bgr_list[0])[None, :]
        blob = cv2.dnn.blobFromImages(
            aligned_bgr_list, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        out = self.session.run(None, {self.input_name: blob})[0].astype(np.float32, copy=False)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        return out / norms


class Gallery:
    """A few embeddings per face_id; a query matches the id holding its most similar embedding."""

    def __init__(self, threshold, max_per_id=8, emb_dim=512):
        # match_threshold is a cosine similarity. The default in config.json is a round starting
        # value for w600k_mbf, not tuned on any dataset.
        self.threshold = threshold
        self.max_per_id = max_per_id
        self.emb_dim = emb_dim
        self.embs = {}  # face_id -> list of unit float32 embeddings; index 0 is the registration embedding
        self._cap = 64
        self._count = 0
        self._ids = np.empty(self._cap, dtype=np.int64)
        self._mat = np.empty((self._cap, emb_dim), dtype=np.float32)
        self._dirty = False

    def _ensure_cap(self, needed):
        if needed <= self._cap:
            return
        new_cap = self._cap
        while new_cap < needed:
            new_cap *= 2
        new_ids = np.empty(new_cap, dtype=np.int64)
        new_mat = np.empty((new_cap, self.emb_dim), dtype=np.float32)
        if self._count > 0:
            new_ids[: self._count] = self._ids[: self._count]
            new_mat[: self._count] = self._mat[: self._count]
        self._ids = new_ids
        self._mat = new_mat
        self._cap = new_cap

    def _rebuild_matrix(self):
        total = sum(len(lst) for lst in self.embs.values())
        self._ensure_cap(total)
        pos = 0
        for fid, lst in self.embs.items():
            n = len(lst)
            self._ids[pos : pos + n] = fid
            for j, e in enumerate(lst):
                self._mat[pos + j] = e
            pos += n
        self._count = pos
        self._dirty = False

    def add(self, face_id, emb):
        e = np.asarray(emb, dtype=np.float32)
        norm = float(np.linalg.norm(e))
        if norm > 0.0 and abs(norm - 1.0) > 1e-5:
            e = e / norm
        lst = self.embs.setdefault(face_id, [])
        lst.append(e)
        if len(lst) > self.max_per_id:
            lst[:] = lst[:1] + lst[2:]  # keep the registration embedding, drop the oldest extra
            self._dirty = True
        elif not self._dirty:
            self._ensure_cap(self._count + 1)
            self._ids[self._count] = face_id
            self._mat[self._count] = e
            self._count += 1

    def similarity(self, face_id, emb):
        if face_id not in self.embs:
            return -1.0
        return float(np.max(np.stack(self.embs[face_id]) @ emb))

    def match(self, emb):
        """Best (face_id, similarity); face_id is None when nothing reaches the threshold."""
        if not self.embs:
            return None, -1.0
        if self._dirty:
            self._rebuild_matrix()
        sims = self._mat[: self._count] @ emb
        i = int(np.argmax(sims))
        best_id, best = int(self._ids[i]), float(sims[i])
        return (best_id if best >= self.threshold else None), best
