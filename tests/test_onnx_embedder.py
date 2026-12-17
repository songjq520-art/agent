import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_onnx_embedder_contract():
    model = os.environ.get("SHIER_ONNX_MODEL")
    if not model or not os.path.isfile(model):
        pytest.skip("SHIER_ONNX_MODEL not set")
    # Run in a fresh interpreter: other tests in a full suite may already
    # have imported torch, which must not mask this module's own imports.
    child = """
import sys
import numpy as np
from memory.onnx_embedder import OnnxEmbedder

embedder = OnnxEmbedder()
vectors = embedder.encode(
    ["我喜欢在清晨喝热茶", "", "Hello 世界 123", "长句子。" * 200],
    normalize_embeddings=True,
)
assert vectors.shape == (4, 512), vectors.shape
assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
assert "torch" not in sys.modules
assert "sentence_transformers" not in sys.modules
assert "transformers" not in sys.modules
print("ONNX_OK")
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", child],
        cwd=root,
        env=os.environ.copy(),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ONNX_OK" in result.stdout
