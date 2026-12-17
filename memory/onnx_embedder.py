"""ONNX Runtime embedding for BAAI/bge-small-zh-v1.5.

Same model and output contract as the SentenceTransformer path:
512 dimensions, CLS pooling, optional L2 normalization, 512-token
truncation, and BERT lower-casing.  This module deliberately does not
import torch, transformers, or sentence-transformers.

Deployment default: model files live in ``models/bge-small-zh-v1.5/``
under the repository (git-ignored, not committed).  SHIER_ONNX_MODEL /
SHIER_ONNX_TOKENIZER override the defaults.  Only the resident memory
embedding uses this light runtime; image/voice helpers can still be
started on demand, and PyTorch stays installed as the fallback.
"""
import os
from pathlib import Path

_DEFAULT_DIR = (
    Path(__file__).resolve().parents[1] / "models" / "bge-small-zh-v1.5"
)


def _default_model():
    candidate = _DEFAULT_DIR / "bge-small-zh-v1.5.onnx"
    return str(candidate) if candidate.is_file() else ""


def _default_tokenizer():
    candidate = _DEFAULT_DIR / "tokenizer.json"
    if candidate.is_file():
        return str(candidate)
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-small-zh-v1.5" / "snapshots"
    matches = sorted(hub.glob("*/tokenizer.json"))
    return str(matches[-1]) if matches else ""


class OnnxEmbedder:
    def __init__(self, model_path=None, tokenizer_path=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_path = (
            model_path or os.environ.get("SHIER_ONNX_MODEL", "") or _default_model()
        )
        tokenizer_path = (
            tokenizer_path
            or os.environ.get("SHIER_ONNX_TOKENIZER", "")
            or _default_tokenizer()
        )
        if not model_path or not Path(model_path).is_file():
            raise FileNotFoundError(f"ONNX embedding model not found: {model_path!r}")
        if not tokenizer_path or not Path(tokenizer_path).is_file():
            raise FileNotFoundError(f"ONNX tokenizer not found: {tokenizer_path!r}")
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=512)
        self._tokenizer.enable_padding()
        options = ort.SessionOptions()
        # Production encodes one text at a time.  Disabling the CPU arena
        # prevents a rare long batch from permanently inflating the process.
        options.enable_cpu_mem_arena = False
        options.intra_op_num_threads = 4
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        import numpy as np

        if isinstance(texts, str):
            texts = [texts]
        texts = [(t or "").lower() for t in texts]
        if not texts:
            return np.empty((0, 512), dtype=np.float32)
        encoded = self._tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array(
                [e.attention_mask for e in encoded], dtype=np.int64
            ),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        vectors = self._session.run(None, inputs)[0][:, 0, :].astype(np.float32)
        if normalize_embeddings:
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors
