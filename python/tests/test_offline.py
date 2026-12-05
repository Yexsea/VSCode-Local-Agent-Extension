"""Ağ ve GPU gerektirmeyen birim testleri (indirme güvenliği, model tarama, donanım önerileri, sunucu yardımcıları).
Çalıştırma (python/ klasöründe):  python -m pytest tests -q"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from download import hf  # noqa: E402
from download.url import (  # noqa: E402
    Cancelled, Progress, cleanup_cancelled_dir, download_file, filename_from_url, inside, maybe_extract, safe_name,
)
from engine import memory  # noqa: E402
from engine.chat_template import build_prompt, supports_tools  # noqa: E402
from engine.gguf_runner import find_primary_gguf, gguf_block_count, guess_gguf_quant  # noqa: E402
from registry import local_index  # noqa: E402


# ---------------------------------------------------------------- indirme güvenliği

@pytest.mark.parametrize("raw,expected", [
    ("benim-modelim", "benim-modelim"),
    ("..", "model"),
    ("../../etc", "_.._etc"),
    ("a\\b/c", "a_b_c"),
    ("  .gizli. ", "gizli"),
    ("C:evil", "C_evil"),
    ("", "model"),
    (None, "model"),
])
def test_safe_name_never_escapes(raw, expected, tmp_path):
    name = safe_name(raw)
    assert name == expected
    assert (tmp_path / name).resolve().parent == tmp_path.resolve()


def test_inside_rejects_traversal_and_prefix_siblings(tmp_path):
    base = tmp_path / "models"
    base.mkdir()
    assert inside(base, base / "a" / "b.bin") == (base / "a" / "b.bin").resolve()
    with pytest.raises(ValueError):
        inside(base, base / ".." / "x")
    # eski startswith denetimi "models-evil" kardeş klasörünü içeride sayıyordu
    with pytest.raises(ValueError):
        inside(base, tmp_path / "models-evil" / "x")


def test_zip_slip_blocked(tmp_path):
    z = tmp_path / "m" / "kotu.zip"
    z.parent.mkdir()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../disari.txt", "x")
    with pytest.raises(ValueError):
        maybe_extract(z)
    assert not (tmp_path / "disari.txt").exists()


def test_zip_extract_ok(tmp_path):
    z = tmp_path / "m" / "iyi.zip"
    z.parent.mkdir()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("config.json", "{}")
    out = maybe_extract(z)
    assert (out / "config.json").exists() and not z.exists()


def test_cleanup_cancelled_dir_removes_parts_and_keeps_weights(tmp_path):
    empty_dl = tmp_path / "yarim-iptal"
    empty_dl.mkdir()
    (empty_dl / ".yerel-ajan.json").write_text('{"complete": false}', encoding="utf-8")
    (empty_dl / "model.gguf.part").write_bytes(b"123")
    cleanup_cancelled_dir(empty_dl)
    assert not empty_dl.exists()

    partial_with_weights = tmp_path / "kismi"
    partial_with_weights.mkdir()
    (partial_with_weights / "done.safetensors").write_bytes(b"ok")
    (partial_with_weights / "shard2.safetensors.part").write_bytes(b"yarim")
    cleanup_cancelled_dir(partial_with_weights)
    assert partial_with_weights.exists()
    assert (partial_with_weights / "done.safetensors").exists()
    assert not (partial_with_weights / "shard2.safetensors.part").exists()


def test_filename_from_url_is_sanitized():
    assert filename_from_url("https://x.test/a/b/model.Q4_K_M.gguf?download=true") == "model.Q4_K_M.gguf"
    resp = SimpleNamespace(headers={"content-disposition": 'attachment; filename="..\\..\\evil.gguf"'})
    assert filename_from_url("https://x.test/f", resp) == "evil.gguf"
    assert filename_from_url("https://x.test/") == "download.bin"


@pytest.fixture()
def http_dir(tmp_path):
    """tmp_path/srv klasörünü yerel bir HTTP sunucusundan yayınlar."""
    root = tmp_path / "srv"
    root.mkdir()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):  # test çıktısını kirletme
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_download_file_sha256(http_dir, tmp_path):
    root, base = http_dir
    data = b"yerel-ajan" * 5000
    (root / "w.bin").write_bytes(data)
    good = hashlib.sha256(data).hexdigest()

    p = Progress(len(data))
    dest = download_file(f"{base}/w.bin", tmp_path / "out" / "w.bin", p, threading.Event(),
                         sha256=good.upper(), expected_size=len(data))
    assert dest.read_bytes() == data and p.done == len(data)
    assert not dest.with_name("w.bin.part").exists()

    with pytest.raises(ValueError):
        download_file(f"{base}/w.bin", tmp_path / "out2" / "w.bin", Progress(), threading.Event(), sha256="0" * 64)
    assert not (tmp_path / "out2" / "w.bin").exists()
    assert not (tmp_path / "out2" / "w.bin.part").exists()


def test_download_404_fails_fast_and_cancel(http_dir, tmp_path):
    root, base = http_dir
    import requests
    with pytest.raises(requests.HTTPError):  # kalıcı hata: 8 kez üstel beklemeyle yeniden denenmemeli
        download_file(f"{base}/yok.bin", tmp_path / "o" / "yok.bin", Progress(), threading.Event())
    (root / "b.bin").write_bytes(b"x" * 10)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        download_file(f"{base}/b.bin", tmp_path / "o" / "b.bin", Progress(), cancel)


# ---------------------------------------------------------------- Hugging Face yardımcıları

def _sib(name, size=1, sha=None):
    return SimpleNamespace(rfilename=name, size=size, lfs={"sha256": sha} if sha else None)


def test_split_repo_quant_and_folder_name():
    assert hf.split_repo_quant("Qwen/Qwen3-30B-A3B-GGUF:q4_k_m") == ("Qwen/Qwen3-30B-A3B-GGUF", "q4_k_m")
    assert hf.split_repo_quant("Qwen/Qwen3-8B") == ("Qwen/Qwen3-8B", None)
    assert hf.folder_name("Qwen/X-GGUF:q4_k_m") == "Qwen__X-GGUF__q4_k_m"


def test_pick_gguf_prefers_hint_then_q4_k_m_and_keeps_shards_together():
    sha = "a" * 64
    sibs = [_sib("m-Q8_0.gguf", 80), _sib("m-Q4_K_M.gguf", 40, sha), _sib("m-Q3_K_M.gguf", 30),
            _sib("mmproj-m-f16.gguf", 5), _sib("README.md", 1)]
    assert hf._pick_gguf_files(sibs) == [{"path": "m-Q4_K_M.gguf", "size": 40, "sha256": sha}]
    assert hf._pick_gguf_files(sibs, "Q3_K_M")[0]["path"] == "m-Q3_K_M.gguf"
    shards = [_sib("big-Q4_K_M-00001-of-00002.gguf", 10), _sib("big-Q4_K_M-00002-of-00002.gguf", 10)]
    assert [f["path"] for f in hf._pick_gguf_files(shards)] == [s.rfilename for s in shards]
    assert hf._pick_gguf_files([_sib("config.json")]) == []


def test_lfs_sha_validation():
    assert hf._lfs_sha256(_sib("a", sha="AB" * 32)) == "ab" * 32
    assert hf._lfs_sha256(_sib("a", sha="kisa")) is None
    assert hf._lfs_sha256(_sib("a")) is None


def test_compatibility_flags_unsupported_formats():
    bad = hf.analyze_compatibility("mlx-community/Qwen2.5-7B-4bit", ["mlx", "safetensors"], False, 8 * memory.GB)
    assert bad["compat"] == "bad" and bad["fit"] == "uygun değil"
    ok = hf.analyze_compatibility("Qwen/Qwen2.5-Coder-1.5B-Instruct", ["safetensors"], False, 8 * memory.GB)
    assert ok["compat"] == "ok" and ok["params_b"] == 1.5


# ---------------------------------------------------------------- bellek / donanım önerileri

def test_detect_moe():
    assert memory.detect_moe("Qwen/Qwen3-30B-A3B-GGUF")["active_params_b"] == 3.0
    assert memory.detect_moe("x/y", {"num_local_experts": 8, "num_experts_per_tok": 2})["is_moe"] is True
    assert memory.detect_moe("Qwen/Qwen2.5-Coder-7B-Instruct")["is_moe"] is False


def test_recommend_for_hardware_tiers():
    gb = memory.GB
    small = memory.recommend_for_hardware(1.5e9, 8 * gb, ram_total=16 * gb, model_id="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    assert small["recommended_quant"] == "none" and small["execution_mode"].startswith("Tam GPU")
    mid = memory.recommend_for_hardware(7.6e9, 8 * gb, ram_total=16 * gb, model_id="Qwen/Qwen2.5-Coder-7B-Instruct")
    assert mid["recommended_quant"] == "4bit" and mid["execution_mode"] == "Tam GPU"
    big = memory.recommend_for_hardware(32e9, 8 * gb, ram_total=32 * gb, model_id="x/big-32B")
    assert big["execution_mode"] == "Hibrit (GPU + RAM)"
    huge = memory.recommend_for_hardware(400e9, 8 * gb, ram_total=16 * gb, model_id="x/huge-400B")
    assert huge["execution_mode"] == "Bellek Yetersiz"
    cpu = memory.recommend_for_hardware(1.5e9, 0, ram_total=16 * gb, model_id="x/tiny-1.5B")
    assert cpu["execution_mode"] == "CPU + RAM"


def test_fit_label_hybrid():
    gb = memory.GB
    assert memory.fit_label(None, 8 * gb) == "bilinmiyor"
    assert memory.fit_label(8.2 * gb, 8 * gb) == "zor"
    assert memory.fit_label(12 * gb, 8 * gb) == "uygun değil"
    assert memory.fit_label(12 * gb, 8 * gb, allow_hybrid=True) in ("hibrit (GPU+RAM)", "uygun değil")


def test_supports_tools_detection():
    assert supports_tools(SimpleNamespace(chat_template="{% if tools %}<tool_call>{% endif %}")) is True
    assert supports_tools(SimpleNamespace(chat_template="{{ messages }}")) is False
    assert supports_tools(SimpleNamespace(chat_template=None)) is False


def test_build_prompt_passes_enable_thinking():
    seen = {}

    class DummyTok:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            seen.update(kw)
            return f"PROMPT(thinking={kw.get('enable_thinking')})"

    p_off, _ = build_prompt(DummyTok(), [{"role": "user", "content": "merhaba"}], enable_thinking=False)
    assert seen.get("enable_thinking") is False and "thinking=False" in p_off


# ---------------------------------------------------------------- GGUF

def test_guess_quant_and_primary_gguf(tmp_path):
    assert guess_gguf_quant("qwen-Q4_K_M.gguf") == "Q4_K_M"
    assert guess_gguf_quant("model-iq3_m.gguf") == "IQ3_M"
    assert guess_gguf_quant("model.gguf") == "GGUF"
    for n in ("mmproj-x.gguf", "x-00002-of-00002.gguf", "x-00001-of-00002.gguf"):
        (tmp_path / n).write_bytes(b"0")
    assert find_primary_gguf(tmp_path).name == "x-00001-of-00002.gguf"
    assert find_primary_gguf(tmp_path / "yok") is None


def test_gguf_block_count_reads_metadata(tmp_path):
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "tiny.gguf"
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(24)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    assert gguf_block_count(path) == 24
    (tmp_path / "bozuk.gguf").write_bytes(b"gguf degil")
    assert gguf_block_count(tmp_path / "bozuk.gguf") is None


# ---------------------------------------------------------------- yerel model tarama

@pytest.fixture()
def models(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf-bos"))  # gerçek HF önbelleği teste karışmasın
    d = tmp_path / "models"
    d.mkdir()
    st = d / "Qwen__Minik-1.5B"
    st.mkdir()
    (st / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    (st / ".yerel-ajan.json").write_text(json.dumps({"repo_id": "Qwen/Minik-1.5B", "complete": True}), encoding="utf-8")
    (d / "tek-7B-Q4_K_M.gguf").write_bytes(b"0" * 64)
    half = d / "yarim"
    half.mkdir()
    (half / ".yerel-ajan.json").write_text(json.dumps({"repo_id": "a/yarim", "complete": False, "total_bytes": 100_000}),
                                           encoding="utf-8")
    (half / "w.safetensors.part").write_bytes(b"0" * 25_000)
    return d


def test_list_and_resolve_local_models(models):
    items = {m["id"]: m for m in local_index.list_local(models, 8 * memory.GB)}
    assert set(items) == {"Qwen/Minik-1.5B", "tek-7B-Q4_K_M.gguf", "a/yarim"}
    assert items["tek-7B-Q4_K_M.gguf"]["gguf"] is True and items["tek-7B-Q4_K_M.gguf"]["params"] == 7_000_000_000
    assert items["a/yarim"]["incomplete"] is True and 25.0 <= items["a/yarim"]["progress"] < 25.5
    assert items["Qwen/Minik-1.5B"]["incomplete"] is False
    assert local_index.resolve(models, "Qwen/Minik-1.5B") == models / "Qwen__Minik-1.5B"
    assert local_index.resolve(models, "tek-7B-Q4_K_M") == models / "tek-7B-Q4_K_M.gguf"
    assert local_index.resolve(models, "yok/model") is None


def test_external_links_survive_unplugged_disk(models, tmp_path):
    ext = tmp_path / "harici" / "m.gguf"
    ext.parent.mkdir()
    ext.write_bytes(b"0")
    local_index.add_external_link(models, str(ext), "disk/m")
    gone = tmp_path / "cikarilan-disk" / "n.gguf"
    raw = local_index._read_links(models) + [{"id": "disk/n", "path": str(gone), "name": "n.gguf"}]
    (models / local_index.LINKS_FILE).write_text(json.dumps(raw), encoding="utf-8")

    assert [x["id"] for x in local_index.load_external_links(models)] == ["disk/m"]  # erişilemeyen listelenmez
    assert local_index.remove_external_link(models, "disk/m") is True
    # ...ama başka bir bağlantı eklenip silinince kayıttan da düşmez
    assert [x["id"] for x in local_index._read_links(models)] == ["disk/n"]
    assert local_index.remove_external_link(models, "disk/m") is False
    with pytest.raises(ValueError):
        (tmp_path / "bos").mkdir()
        local_index.add_external_link(models, str(tmp_path / "bos"))


def test_recommended_catalog_is_valid(models):
    items = local_index.recommended(models, 8 * memory.GB)
    assert len(items) >= 10 and len({m["id"] for m in items}) == len(items)
    for m in items:
        assert m["params_b"] > 0 and m["size_gb"] > 0 and m["name"] and m["category"]
        assert set(m["fit"]) == {"4bit", "8bit", "none"} and m["installed"] is False


# ---------------------------------------------------------------- sunucu yardımcıları

@pytest.fixture()
def server(models, monkeypatch):
    pytest.importorskip("fastapi")
    import server as srv
    monkeypatch.setattr(srv, "ARGS", argparse.Namespace(token="t" * 48, models_dir=str(models)), raising=False)
    return srv


def test_delete_is_limited_to_models_dir_and_hf_cache(server, models, tmp_path):
    assert server._deletable(models / "Qwen__Minik-1.5B") is True
    assert server._deletable(models / "tek-7B-Q4_K_M.gguf") is True
    assert server._deletable(models) is False  # kökün kendisi silinemez
    assert server._deletable(tmp_path / "harici" / "m.gguf") is False
    assert server._deletable(local_index.hf_hub_dir() / "models--a--b") is True


def test_delete_refuses_paths_outside(server, tmp_path):
    from fastapi import HTTPException
    outside = tmp_path / "onemli-proje"
    outside.mkdir()
    (outside / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(HTTPException) as e:
        server.models_delete(str(outside))  # mutlak yol kimliği çözülür ama silinmez
    assert e.value.status_code == 403 and outside.exists()


def test_delete_local_model(server, models):
    assert server.models_delete("Qwen/Minik-1.5B") == {"ok": True}
    assert not (models / "Qwen__Minik-1.5B").exists()
    assert server.models_delete("tek-7B-Q4_K_M.gguf") == {"ok": True}
    assert not (models / "tek-7B-Q4_K_M.gguf").exists()


def test_url_validation(server):
    from fastapi import HTTPException
    assert server._require_http_url(" https://x.test/a.gguf ") == "https://x.test/a.gguf"
    for bad in (None, "", "file:///C:/Windows/win.ini", "ftp://x/y", "javascript:alert(1)"):
        with pytest.raises(HTTPException):
            server._require_http_url(bad)


def test_model_exclusive_waits_for_running_generation(server):
    gen = server.generator
    assert gen.busy.acquire(blocking=False)
    released = threading.Event()

    def finish_generation():
        gen.cancel_event.wait(5)  # "üretim" iptal bayrağını görünce biter
        released.set()
        gen.busy.release()

    threading.Thread(target=finish_generation, daemon=True).start()
    with server.model_exclusive(timeout=5):
        assert released.is_set()  # kilit, üretim bittikten sonra alınmış olmalı
        assert gen.busy.locked()
    assert not gen.busy.locked()


def test_session_register_and_unregister(server):
    server.client_pids.clear()
    r1 = server.session_register(server.SessionReq(pid=11111))
    r2 = server.session_register(server.SessionReq(pid=22222))
    assert r1["clients"] == 1 and r2["clients"] == 2
    u1 = server.session_unregister(server.SessionReq(pid=11111))
    assert u1["clients"] == 1
    u2 = server.session_unregister(server.SessionReq(pid=22222))
    assert u2["clients"] == 0
