# tests/test_embedder_warmup_20261206.py（A+B 第 5 包·杂项 2）
# 嵌入模型启动预热：以前 bge-small-zh 首次查询才懒加载，冷启动首轮
# 检索等 21–25 秒。新行为：SQLiteStore.start_embedder_warmup() 起
# 后台守护线程提前加载，不阻塞调用方；加载失败只置失败标记、
# 不抛错（查询路照旧走懒加载/失败兜底）。

import threading
import time

import memory.sqlite_store as sqlite_store_mod
from memory.sqlite_store import SQLiteStore


def _store(tmp_path):
    return SQLiteStore(memory_dir=str(tmp_path / "memory"))


def test_warmup_loads_embedder_in_background(tmp_path, monkeypatch):
    store = _store(tmp_path)
    assert store._embedder is None

    class FakeEmbedder:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer", FakeEmbedder
    )
    thread = store.start_embedder_warmup()
    assert thread is not None
    thread.join(timeout=10)
    assert store._embedder is not None
    assert store._embedder_failed is False


def test_warmup_does_not_block_caller(tmp_path, monkeypatch):
    """模型加载慢（卡住）时 start_embedder_warmup 也立刻返回。"""
    store = _store(tmp_path)
    release = threading.Event()

    class SlowEmbedder:
        def __init__(self, *args, **kwargs):
            release.wait(timeout=30)

    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer", SlowEmbedder
    )
    started = time.monotonic()
    thread = store.start_embedder_warmup()
    elapsed = time.monotonic() - started
    assert elapsed < 2.0
    release.set()
    thread.join(timeout=10)
    assert store._embedder is not None


def test_warmup_failure_only_marks_failed(tmp_path, monkeypatch):
    """预热加载失败：不抛错、置 _embedder_failed，查询路仍可走（返回 None）。"""
    store = _store(tmp_path)

    class BrokenEmbedder:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("模型文件坏了")

    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer", BrokenEmbedder
    )
    thread = store.start_embedder_warmup()
    assert thread is not None
    thread.join(timeout=10)
    assert store._embedder is None
    assert store._embedder_failed is True
    # 失败后查询走兜底：不抛错、返回 None。
    assert store._embed_text("任意一句话") is None


def test_warmup_is_idempotent_after_loaded(tmp_path, monkeypatch):
    """已加载后重复叫预热：不再起新线程。"""
    store = _store(tmp_path)

    class FakeEmbedder:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer", FakeEmbedder
    )
    first = store.start_embedder_warmup()
    first.join(timeout=10)
    assert store.start_embedder_warmup() is None
    assert sqlite_store_mod is not None  # 模块可正常导入（占位断言防误删导入）
