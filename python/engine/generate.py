"""Akışlı üretim: Saf Python Transformers (TextIteratorStreamer + önek KV önbelleği)
veya Python GGUF akışı, stop dizileri, iptal ve canlı hız ölçümü."""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Iterator

from .chat_template import build_prompt
from .gguf_runner import PythonLlamaCppModel, stream_python_gguf_chat
from .loader import LoadedModel
from . import memory

log = logging.getLogger("yerel-ajan.generate")

OOM_HINT = ("GPU belleği yetmedi (CUDA OOM). Daha küçük bir model seçin, 4-bit / GGUF sürümünü "
            "deneyin ya da bağlam uzunluğunu / maxNewTokens değerini küçültün.")

PROGRESS_INTERVAL = 0.5
MIN_REUSE_TOKENS = 32
BUSY_WAIT_SECONDS = 10.0


def _make_streamer(tok):
    from transformers import TextIteratorStreamer

    class CountingStreamer(TextIteratorStreamer):
        """Üretilen token sayısını ve zamanlarını tutar."""

        def __init__(self):
            super().__init__(tok, skip_prompt=True, skip_special_tokens=True, timeout=PROGRESS_INTERVAL)
            self.n = 0
            self.t_first: float | None = None
            self.t_last: float | None = None
            self._prompt_seen = False

        def put(self, value):
            if not self._prompt_seen:
                self._prompt_seen = True
            else:
                now = time.time()
                if self.t_first is None:
                    self.t_first = now
                self.t_last = now
                self.n += int(value.numel())
            super().put(value)

        def decode_tps(self) -> float | None:
            if self.n < 2 or not self.t_first or not self.t_last or self.t_last <= self.t_first:
                return None
            return (self.n - 1) / (self.t_last - self.t_first)

    return CountingStreamer()


class Generator:
    def __init__(self):
        self.cancel_event = threading.Event()
        self.busy = threading.Lock()
        self._cache = None
        self._cache_ids: list[int] = []
        self._cache_owner: int | None = None

    def cancel(self) -> None:
        self.cancel_event.set()

    def reset_cache(self) -> None:
        self._cache = None
        self._cache_ids = []
        self._cache_owner = None

    def _prepare_cache(self, model, ids: list[int]):
        """Ortak önek uzunluğunu döndürür ve kırpılmış önbelleği hazırlar (yoksa yeni boş önbellek)."""
        from transformers import DynamicCache

        if self._cache is not None and self._cache_owner == id(model) and self._cache_ids:
            try:
                lcp = 0
                for a, b in zip(self._cache_ids, ids):
                    if a != b:
                        break
                    lcp += 1
                cached = self._cache.get_seq_length()
                reuse = min(lcp, len(ids) - 1, cached)
                if reuse >= MIN_REUSE_TOKENS:
                    if cached > reuse:
                        self._cache.crop(-(cached - reuse))
                    return self._cache, reuse
            except Exception as e:
                log.debug("KV önbelleği kırpılamadı, sıfırlanıyor: %s", e)
        self.reset_cache()
        memory.free_memory()
        try:
            cache = DynamicCache(config=model.config)
        except TypeError:
            cache = DynamicCache()
        self._cache, self._cache_owner = cache, id(model)
        return cache, 0

    def stream(self, lm: LoadedModel, messages: list[dict], max_new_tokens: int = 2048,
               temperature: float = 0.2, top_p: float = 0.95, stop: list[str] | None = None,
               context_length: int = 8192, tools: list[dict] | None = None,
               enable_thinking: bool = True) -> Iterator[dict]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        # Kısa bekleme: önceki akış "done" olayını gönderdikten hemen sonra kilidi bırakır; ajan döngüsü
        # bir sonraki adımı o arada isteyebilir. Durdurulan akışın boşalması da birkaç yüz ms sürebilir.
        if not self.busy.acquire(timeout=BUSY_WAIT_SECONDS):
            yield {"type": "error", "message": "Model şu anda başka bir yanıt üretiyor."}
            return
        self.cancel_event.clear()
        try:
            py_gguf: PythonLlamaCppModel | None = lm.extra.get("py_gguf")
            if py_gguf is not None:
                yield from stream_python_gguf_chat(
                    py_gguf, messages, max_new_tokens, temperature, top_p, stop, tools, self.cancel_event,
                    enable_thinking=enable_thinking,
                )
                return

            tok, model = lm.tokenizer, lm.model
            prompt, native_tools = build_prompt(tok, messages, tools, enable_thinking=enable_thinking)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"]
            # Modelin mimari sınırını (max_position_embeddings) aşan bağlam ayarı çıktıyı bozar ya da hata verir
            mpe = lm.extra.get("max_position_embeddings")
            if isinstance(mpe, int) and 0 < mpe < context_length:
                context_length = mpe
                max_new_tokens = max(1, min(max_new_tokens, context_length - min(256, context_length // 2)))
            budget = max(min(256, context_length // 2), context_length - max_new_tokens)
            truncated = False
            if input_ids.shape[1] > budget:
                input_ids = input_ids[:, -budget:]
                truncated = True
            ids_list = input_ids[0].tolist()
            cache, cached_tokens = self._prepare_cache(model, ids_list)
            attn = torch.ones_like(input_ids)
            device = next(model.parameters()).device
            input_ids, attn = input_ids.to(device), attn.to(device)
            prompt_tokens = int(input_ids.shape[1])

            streamer = _make_streamer(tok)
            cancel_event = self.cancel_event

            class _Cancel(StoppingCriteria):
                def __call__(self, ids, scores, **kw):
                    return cancel_event.is_set()

            gen_kwargs = dict(
                input_ids=input_ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                streamer=streamer, stopping_criteria=StoppingCriteriaList([_Cancel()]),
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                past_key_values=cache, use_cache=True,
            )
            if temperature and temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
            else:
                gen_kwargs.update(do_sample=False)

            result: dict = {}

            def run():
                try:
                    with torch.inference_mode():
                        out = model.generate(**gen_kwargs)
                    result["new_tokens"] = int(out.shape[1] - prompt_tokens)
                    result["ids"] = out[0].tolist()
                except torch.cuda.OutOfMemoryError:
                    result["error"] = OOM_HINT
                    self.reset_cache()
                    memory.free_memory()
                except Exception as e:  # noqa: BLE001
                    log.exception("generate hatası")
                    result["error"] = f"{type(e).__name__}: {e}"
                    self.reset_cache()
                finally:
                    streamer.end()

            t0 = time.time()
            th = threading.Thread(target=run, daemon=True)
            th.start()

            stops = [s for s in (stop or []) if s]
            hold = max((len(s) for s in stops), default=1) - 1
            text = ""
            emitted = 0
            stopped_by = None
            last_progress = 0.0

            def progress_event():
                return {"type": "progress", "tokens": streamer.n,
                        "tokens_per_second": round(streamer.decode_tps() or 0, 1),
                        "prefill_seconds": round((streamer.t_first or time.time()) - t0, 2),
                        "cached_tokens": cached_tokens, "prompt_tokens": prompt_tokens}

            it = iter(streamer)
            while True:
                try:
                    piece = next(it)
                except StopIteration:
                    break
                except queue.Empty:
                    piece = None
                now = time.time()
                if now - last_progress >= PROGRESS_INTERVAL:
                    last_progress = now
                    yield progress_event()
                if not piece:
                    continue
                text += piece
                if stops:
                    cut = -1
                    for s in stops:
                        i = text.find(s, emitted)
                        if i != -1 and (cut == -1 or i < cut):
                            cut, stopped_by = i, s
                    if cut != -1:
                        if cut > emitted:
                            yield {"type": "token", "text": text[emitted:cut]}
                        emitted = cut
                        text = text[:cut]
                        self.cancel_event.set()
                        break
                safe = len(text) - hold if stops else len(text)
                if safe > emitted:
                    yield {"type": "token", "text": text[emitted:safe]}
                    emitted = safe
            if stopped_by is None and len(text) > emitted:
                yield {"type": "token", "text": text[emitted:]}
            th.join()
            if "error" in result:
                yield {"type": "error", "message": result["error"]}
                return
            self._cache_ids = result.get("ids", [])
            dt = time.time() - t0
            new_tokens = result.get("new_tokens", 0)
            prefill = (streamer.t_first or time.time()) - t0
            tps = streamer.decode_tps()
            yield {
                "type": "done",
                "stats": {
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "completion_tokens": new_tokens,
                    "seconds": round(dt, 2),
                    "prefill_seconds": round(prefill, 2),
                    "time_to_first_token": round(prefill, 2),
                    "tokens_per_second": round(tps, 1) if tps else (round(new_tokens / dt, 1) if dt > 0 else None),
                    "stopped_by": stopped_by or ("cancel" if self.cancel_event.is_set() else
                                                 "length" if new_tokens >= max_new_tokens else "eos"),
                    "truncated_input": truncated,
                    "native_tools": native_tools,
                    "vram_used": memory.gpu_info().get("vram_used"),
                },
            }
        except Exception as e:  # noqa: BLE001
            log.exception("stream hatası")
            self.reset_cache()
            yield {"type": "error", "message": f"{type(e).__name__}: {e}"}
        finally:
            self.busy.release()
