"""Motor birim testleri. Çalıştırma (python/ klasöründe):  python -m pytest tests -q
İlk çalıştırmada küçük bir test modeli (sshleifer/tiny-gpt2, ~2 MB) indirilir."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.chat_template import _normalize, build_prompt  # noqa: E402
from engine.generate import Generator  # noqa: E402
from engine.loader import ModelHolder  # noqa: E402
from engine import memory  # noqa: E402


def test_normalize_folds_system_and_tool():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A"}, {"role": "tool", "content": "T"}]
    out = _normalize(msgs, allow_system=False, allow_tool=False)
    assert out[0] == {"role": "user", "content": "S\n\nU"}
    assert out[-1]["role"] == "user" and "<tool_response>" in out[-1]["content"]


def test_estimate_and_fit():
    need = memory.estimate_vram(7e9, "4bit")
    assert 4 * memory.GB < need < 6 * memory.GB
    assert memory.fit_label(need, 8 * memory.GB) == "uygun"
    assert memory.fit_label(need, 4 * memory.GB) == "uygun değil"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download("sshleifer/tiny-gpt2", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.bin"],
                                 local_dir=tmp_path_factory.mktemp("m") / "tiny")
    except Exception as e:  # noqa: BLE001 — çevrimdışı ortamda motor testleri atlanır, diğerleri çalışır
        pytest.skip(f"Test modeli indirilemedi (ağ yok?): {e}")
    holder = ModelHolder()
    has_st = any(Path(path).glob("*.safetensors"))
    lm = holder.load("tiny", Path(path), quantization="none", trust_remote_code=not has_st)
    yield lm
    holder.unload()


def test_prompt_fallback_template(tiny):
    prompt, native = build_prompt(tiny.tokenizer, [{"role": "user", "content": "merhaba"}])
    assert "merhaba" in prompt and native is False


def test_generate_stream_and_stop(tiny):
    gen = Generator()
    events = list(gen.stream(tiny, [{"role": "user", "content": "hi"}], max_new_tokens=8, temperature=0))
    assert events[-1]["type"] == "done"
    assert events[-1]["stats"]["completion_tokens"] <= 8


def test_context_is_clamped_to_model_limit(tiny):
    """contextLength modelin max_position_embeddings değerini aşsa bile üretim hata vermeden tamamlanır."""
    mpe = tiny.extra.get("max_position_embeddings")
    assert isinstance(mpe, int) and mpe < 32768
    gen = Generator()
    long_msg = "kelime " * (mpe * 2)
    events = list(gen.stream(tiny, [{"role": "user", "content": long_msg}], max_new_tokens=4096, temperature=0,
                             context_length=32768))
    assert events[-1]["type"] == "done", events[-1]
    stats = events[-1]["stats"]
    assert stats["truncated_input"] is True
    assert stats["prompt_tokens"] + stats["completion_tokens"] <= mpe


def test_busy_lock_is_released_and_second_stream_runs(tiny):
    gen = Generator()
    first = list(gen.stream(tiny, [{"role": "user", "content": "a"}], max_new_tokens=4, temperature=0))
    second = list(gen.stream(tiny, [{"role": "user", "content": "b"}], max_new_tokens=4, temperature=0))
    assert first[-1]["type"] == second[-1]["type"] == "done"
    assert not gen.busy.locked()


def test_cancel(tiny):
    gen = Generator()
    it = gen.stream(tiny, [{"role": "user", "content": "hi"}], max_new_tokens=200, temperature=0)
    gen.cancel_event.set()
    events = list(it)
    assert events[-1]["type"] in ("done", "error")
