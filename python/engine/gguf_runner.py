"""Saf Python GGUF yardımcıları:
1. Klasördeki ana .gguf dosyasını tespit eder.
2. Python ortamında `llama_cpp` (llama-cpp-python) kuruluysa doğrudan Python içinde çalıştırır;
   kurulu değilse `loader.py` model ağırlıklarını saf Python `transformers` + `gguf` paketiyle PyTorch üzerinden yükler.
Hiçbir harici süreç başlatılmaz ve sistemin dahili GPU/ekran sürücülerine müdahale edilmez.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Iterator

from . import memory

log = logging.getLogger("yerel-ajan.gguf")

_dll_dirs_added = False


def _ensure_cuda_dlls() -> None:
    """Windows'ta llama.dll'in PyTorch içindeki CUDA DLL'lerini (cudart/cublas) bulmasını sağlar.
    Böylece başka bir bilgisayarda harici CUDA Toolkit kurulu olmasa bile GPU hızlandırması çalışır."""
    global _dll_dirs_added
    if _dll_dirs_added:
        return
    try:
        import torch
        if os.name == "nt":
            torch_lib = Path(torch.__file__).resolve().parent / "lib"
            if torch_lib.is_dir():
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(str(torch_lib))
                    except Exception:
                        pass
                path_env = os.environ.get("PATH", "")
                if str(torch_lib) not in path_env:
                    os.environ["PATH"] = f"{torch_lib}{os.pathsep}{path_env}"
        _dll_dirs_added = True
    except Exception:
        pass


def find_primary_gguf(model_dir: Path) -> Path | None:
    """Klasördeki ana .gguf dosyasını döndürür (parçalıysa 00001-of-XXXXX olanı seçer, mmproj yardımcısını atlar)."""
    if model_dir.is_file() and model_dir.suffix.lower() == ".gguf":
        return model_dir
    if not model_dir.is_dir():
        return None
    ggufs = [
        g for g in sorted(model_dir.glob("*.gguf"))
        if not re.match(r"^(?:mmproj|imatrix|vocab)", g.name, re.I)
    ]
    if not ggufs:
        ggufs = [
            g for g in sorted(model_dir.rglob("*.gguf"))
            if not re.match(r"^(?:mmproj|imatrix|vocab)", g.name, re.I)
        ]
    if not ggufs:
        return None
    for g in ggufs:
        if re.search(r"-00001-of-\d+\.gguf$", g.name, re.I):
            return g
    return ggufs[0]


def guess_gguf_quant(filename: str) -> str:
    m = re.search(r"((?:IQ|Q)\d_[A-Z0-9_]+|F16|BF16|F32)", filename, re.I)
    return m.group(1).upper() if m else "GGUF"


DEFAULT_BLOCK_COUNT = 36


def gguf_block_count(gguf_path: Path) -> int | None:
    """GGUF üstverisinden transformer katman sayısını (<mimari>.block_count) okur; okunamazsa None.
    Hibrit modda GPU'ya kaç katman sığacağını gerçek katman sayısına göre hesaplamak için kullanılır."""
    try:
        from gguf import GGUFReader
        reader = GGUFReader(str(gguf_path))
        for key, fld in reader.fields.items():
            if key.endswith(".block_count"):
                return int(fld.parts[fld.data[0]][0])
    except Exception as e:  # noqa: BLE001
        log.debug("GGUF block_count okunamadı (%s): %s", gguf_path.name, e)
    return None


def has_llama_cpp_python() -> bool:
    _ensure_cuda_dlls()
    try:
        import llama_cpp  # noqa: F401
        return True
    except (ImportError, RuntimeError, OSError) as e:
        log.warning("llama_cpp kullanılamıyor: %s", e)
        return False


def _gguf_total_size(gguf_path: Path) -> int:
    """Parçalı GGUF'ta (-00001-of-0000N) tüm parçaların toplam boyutu; tek dosyada kendi boyutu."""
    if not gguf_path.exists():
        return 0
    m = re.search(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", gguf_path.name, re.I)
    if not m:
        return gguf_path.stat().st_size
    pat = re.compile(rf"^{re.escape(m.group(1))}-\d{{5}}-of-{m.group(2)}\.gguf$", re.I)
    return sum(f.stat().st_size for f in gguf_path.parent.glob("*.gguf") if pat.match(f.name)) or gguf_path.stat().st_size


class PythonLlamaCppModel:
    """llama-cpp-python kurulu olduğunda GGUF modelini saf Python içinde (GPU veya Hibrit GPU+RAM) çalıştırır."""

    def __init__(self, gguf_path: Path, context_len: int = 8192):
        _ensure_cuda_dlls()
        from llama_cpp import Llama
        self.gguf_path = gguf_path
        self.context_len = max(2048, context_len)
        self.quant_label = guess_gguf_quant(gguf_path.name)

        gpu = memory.gpu_info()
        gguf_size = _gguf_total_size(gguf_path)
        vram_total = int(gpu.get("vram_total") or 0)
        # Çıktı katmanı da GPU'ya alınabildiği için +1; üstveri okunamazsa tipik değer kullanılır
        layers = (gguf_block_count(gguf_path) or DEFAULT_BLOCK_COUNT) + 1

        if not gpu.get("available") or vram_total <= 0:
            n_gpu_layers = 0
            self.device_used = "cpu (llama-cpp)"
            est_vram = 0
        elif gguf_size + int(0.6 * memory.GB) <= vram_total:
            n_gpu_layers = -1
            self.device_used = "cuda (llama-cpp)"
            est_vram = min(vram_total, int(gguf_size + 0.45 * memory.GB))
        else:
            usable_vram = max(int(1.2 * memory.GB), int(vram_total - 0.9 * memory.GB))
            ratio = min(0.95, usable_vram / max(1, gguf_size))
            n_gpu_layers = max(1, int(layers * ratio))
            self.device_used = "cuda+cpu hibrit (llama-cpp)"
            est_vram = usable_vram

        try:
            self.llm = Llama(
                model_path=str(gguf_path),
                n_ctx=self.context_len,
                n_gpu_layers=n_gpu_layers,
                flash_attn=True,
                verbose=False,
            )
        except Exception:
            try:
                self.llm = Llama(
                    model_path=str(gguf_path),
                    n_ctx=self.context_len,
                    n_gpu_layers=n_gpu_layers,
                    flash_attn=False,
                    verbose=False,
                )
            except Exception:
                if n_gpu_layers == -1 and vram_total > 0:
                    fallback_layers = max(1, int(layers * 0.75 * min(1.0, (vram_total * 0.75) / max(1, gguf_size))))
                    self.llm = Llama(
                        model_path=str(gguf_path),
                        n_ctx=min(self.context_len, 4096),
                        n_gpu_layers=fallback_layers,
                        flash_attn=False,
                        verbose=False,
                    )
                    self.device_used = "cuda+cpu hibrit (llama-cpp)"
                    est_vram = int(vram_total * 0.75)
                else:
                    raise

        memory.set_gguf_vram_used(est_vram)

    def close(self) -> None:
        if getattr(self, "llm", None) is not None:
            try:
                self.llm.close()
            except Exception:
                pass
            self.llm = None
        memory.set_gguf_vram_used(0)


def _count_gguf_tokens(runner: PythonLlamaCppModel, chat_msgs: list[dict]) -> int:
    """GGUF modelinin kendi tokenizer'ı ile mesajların yaklaşık token sayısını hesaplar."""
    try:
        raw = "\n".join(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>" for m in chat_msgs)
        return len(runner.llm.tokenize(raw.encode("utf-8", errors="replace"), add_bos=True)) + 4
    except Exception:
        chars = sum(len(m.get("content", "")) for m in chat_msgs)
        return int(chars / 2.6) + 8 * len(chat_msgs)


def _fit_gguf_messages(runner: PythonLlamaCppModel, chat_msgs: list[dict], max_new_tokens: int) -> tuple[list[dict], int, bool]:
    """Mesajlar GGUF n_ctx sınırını aşıyorsa eski mesajları kırparak llama.cpp bağlam taşmasını önler."""
    msgs = [dict(m) for m in chat_msgs]
    budget = max(256, runner.context_len - min(max_new_tokens, runner.context_len // 2) - 32)
    tokens = _count_gguf_tokens(runner, msgs)
    if tokens <= budget:
        return msgs, tokens, False

    truncated = True
    # Sistem promptu (varsa 0. indeks) ve son mesaj korunarak aradaki en eski mesajlar çıkarılır
    keep_head = 1 if (msgs and msgs[0].get("role") == "system") else 0
    while len(msgs) > keep_head + 1 and tokens > budget:
        msgs.pop(keep_head)
        tokens = _count_gguf_tokens(runner, msgs)

    if tokens > budget and msgs:
        # Tek bir mesaj bütçeden büyükse ortasını kısalt
        target = msgs[-1]
        content = target.get("content", "")
        keep_chars = max(400, int(budget * 2.2))
        if len(content) > keep_chars:
            half = keep_chars // 2
            target["content"] = content[:half] + "\n... [kısaltıldı: bağlam sınırı] ...\n" + content[-half:]
            tokens = _count_gguf_tokens(runner, msgs)
    return msgs, tokens, truncated


def stream_python_gguf_chat(
    runner: PythonLlamaCppModel,
    messages: list[dict],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    stop: list[str] | None,
    tools: list[dict] | None,
    cancel_event: threading.Event,
    enable_thinking: bool = True,
) -> Iterator[dict]:
    """Python llama_cpp.Llama akışını yerel-ajan SSE olaylarına dönüştürür."""
    chat_msgs = _inject_tools_for_gguf(messages, tools, enable_thinking=enable_thinking, model_name=runner.gguf_path.name)
    chat_msgs, prompt_tokens, truncated_input = _fit_gguf_messages(runner, chat_msgs, max_new_tokens)
    effective_max_tokens = max(64, min(max_new_tokens, runner.context_len - prompt_tokens - 16))
    t0 = time.time()
    t_first: float | None = None
    t_last: float | None = None
    n_tokens = 0
    last_progress = 0.0
    stopped_by = "eos"

    try:
        stream = runner.llm.create_chat_completion(
            messages=chat_msgs,
            max_tokens=effective_max_tokens,
            temperature=float(temperature) if temperature and temperature > 0 else 0.0,
            top_p=float(top_p),
            stop=[s for s in (stop or []) if s] or None,
            stream=True,
        )
        for chunk in stream:
            if cancel_event.is_set():
                stopped_by = "cancel"
                break
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                fr = c0["finish_reason"]
                stopped_by = "length" if fr == "length" else "eos"
            delta = c0.get("delta") or {}
            piece = delta.get("content") or ""
            if piece:
                now = time.time()
                if t_first is None:
                    t_first = now
                t_last = now
                n_tokens += 1
                yield {"type": "token", "text": piece}
                if now - last_progress >= 0.5:
                    last_progress = now
                    tps = (n_tokens - 1) / (t_last - t_first) if n_tokens > 1 and t_last > t_first else 0.0
                    yield {
                        "type": "progress",
                        "tokens": n_tokens,
                        "tokens_per_second": round(tps, 1),
                        "prefill_seconds": round((t_first or now) - t0, 2),
                        "cached_tokens": 0,
                        "prompt_tokens": prompt_tokens,
                    }
    except Exception as e:
        if not cancel_event.is_set():
            yield {"type": "error", "message": f"Python GGUF üretim hatası: {e}"}
            return

    dt = time.time() - t0
    prefill = (t_first or time.time()) - t0
    tps = (n_tokens - 1) / (t_last - t_first) if (n_tokens > 1 and t_first and t_last and t_last > t_first) else (n_tokens / dt if dt > 0 else None)
    yield {
        "type": "done",
        "stats": {
            "prompt_tokens": prompt_tokens,
            "cached_tokens": 0,
            "completion_tokens": n_tokens,
            "seconds": round(dt, 2),
            "prefill_seconds": round(prefill, 2),
            "time_to_first_token": round(prefill, 2),
            "tokens_per_second": round(tps, 1) if tps else None,
            "stopped_by": "cancel" if cancel_event.is_set() else stopped_by,
            "truncated_input": truncated_input,
            "native_tools": False,
            "vram_used": memory.gpu_info().get("vram_used"),
        },
    }


def _inject_tools_for_gguf(
    messages: list[dict],
    tools: list[dict] | None,
    enable_thinking: bool = True,
    model_name: str = "",
) -> list[dict]:
    """Ajan modunun <tool_call> etiketlerini üretebilmesi için araç tanımlarını ve düşünme anahtarını ekler."""
    out = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "tool":
            out.append({"role": "user", "content": f"<tool_response>\n{content}\n</tool_response>"})
        else:
            out.append({"role": role, "content": content})
    if tools:
        tool_json = json.dumps(tools, ensure_ascii=False, indent=2)
        tool_inst = (
            "\n\n# Tools\n"
            "When you need to call a tool, output EXACTLY this format:\n"
            "<tool_call>\n{\"name\": \"tool_name\", \"arguments\": {...}}\n</tool_call>\n"
            f"Available tools:\n{tool_json}"
        )
        if out and out[0]["role"] == "system":
            if "<tool_call>" not in out[0]["content"]:
                out[0] = {"role": "system", "content": out[0]["content"] + tool_inst}
        else:
            out.insert(0, {"role": "system", "content": tool_inst.strip()})
    if not enable_thinking and "qwen3" in model_name.lower():
        for i in range(len(out) - 1, -1, -1):
            if out[i]["role"] == "user" and "/no_think" not in out[i]["content"]:
                out[i] = {"role": "user", "content": out[i]["content"] + " /no_think"}
                break
    return out
