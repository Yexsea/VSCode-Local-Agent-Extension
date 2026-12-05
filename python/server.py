"""Yerel Ajan backend: transformers + PyTorch ve llama.cpp (GGUF) ile yerel LLM çalıştıran FastAPI sunucusu.

Sadece 127.0.0.1'e bağlanır; her istek X-Yerel-Token başlığıyla doğrulanır.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from download import hf  # noqa: E402
from download.url import (  # noqa: E402
    Cancelled, Progress, cleanup_cancelled_dir, download_file, head_size, maybe_extract, safe_name,
)
from engine import memory  # noqa: E402
from engine.chat_template import supports_tools  # noqa: E402
from engine.generate import OOM_HINT, Generator  # noqa: E402
from engine.loader import ModelHolder  # noqa: E402
from registry import local_index  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    stream=sys.stdout)
log = logging.getLogger("yerel-ajan")

ARGS: argparse.Namespace
holder = ModelHolder()
generator = Generator()
jobs: dict[str, dict] = {}
client_pids_lock = threading.Lock()
client_pids: set[int] = set()

VERSION = "0.1.6"  # package.json "version" ile aynı tutulur
TOKEN_ENV = "YEREL_AJAN_TOKEN"
HEARTBEAT_SECONDS = 15.0

app = FastAPI(title="Yerel Ajan Backend", version=VERSION)


@app.middleware("http")
async def auth(request: Request, call_next):
    got = request.headers.get("x-yerel-token") or ""
    if not hmac.compare_digest(got.encode("utf-8"), ARGS.token.encode("utf-8")):
        return JSONResponse({"detail": "yetkisiz"}, status_code=401)
    return await call_next(request)


@contextlib.contextmanager
def model_exclusive(timeout: float = 30.0):
    """Süren üretimi iptal eder ve bitene kadar bekleyip üretim kilidini tutar.
    Model yüklenirken/boşaltılırken başka bir iş parçacığının aynı modelle üretim yapmasını engeller."""
    generator.cancel()
    got = generator.busy.acquire(timeout=timeout)
    if not got:
        log.warning("Üretim %s sn içinde durmadı; model işlemi yine de sürdürülüyor.", timeout)
    try:
        yield
    finally:
        if got:
            generator.busy.release()


def _require_http_url(url: str | None) -> str:
    if not url or not re.match(r"^https?://", url.strip(), re.I):
        raise HTTPException(400, "Geçerli bir http(s) indirme adresi girin.")
    return url.strip()


def models_dir() -> Path:
    p = Path(ARGS.models_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------- durum

@app.get("/health")
def health():
    g = memory.gpu_info()
    cur = holder.current
    return {
        "status": "ok",
        "gpu": g,
        "vram_total": g.get("vram_total", 0),
        "vram_used": g.get("vram_used", 0),
        "loading": holder.loading,
        "busy": generator.busy.locked(),
        "loaded_model": None if cur is None else {
            "id": cur.model_id, "path": cur.path, "quantization": cur.quantization, "dtype": cur.dtype,
            "device": cur.device, "load_seconds": round(cur.load_seconds, 1),
            "vram_after_load": cur.vram_after_load,
            "native_tools": False if cur.tokenizer is None else supports_tools(cur.tokenizer),
        },
        "models_dir": str(models_dir()),
        "hf_endpoint": hf.endpoint(),
        "python": sys.version.split()[0],
        "clients": len(client_pids),
    }


class SessionReq(BaseModel):
    pid: int


@app.post("/session/register")
def session_register(req: SessionReq):
    if req.pid > 0:
        with client_pids_lock:
            client_pids.add(req.pid)
    return {"ok": True, "clients": len(client_pids)}


@app.post("/session/unregister")
def session_unregister(req: SessionReq):
    with client_pids_lock:
        client_pids.discard(req.pid)
        remaining = len(client_pids)
    return {"ok": True, "clients": remaining}


@app.post("/shutdown")
def shutdown():
    """Kullanıcı 'Motoru Kapat' dediğinde ya da son pencere boşta kaldığında modeli boşaltıp süreci kapatır."""
    def _exit_soon():
        time.sleep(0.25)
        try:
            with model_exclusive(timeout=5.0):
                generator.reset_cache()
                holder.unload()
        except Exception:
            pass
        lock_file = getattr(ARGS, "lock_file", None)
        if lock_file:
            Path(lock_file).unlink(missing_ok=True)
        os._exit(0)

    threading.Thread(target=_exit_soon, daemon=True).start()
    return {"ok": True}


# ---------------------------------------------------------------- modeller

@app.get("/models/local")
def models_local(context_len: int = 8192):
    return local_index.list_local(models_dir(), memory.gpu_info().get("vram_total", 0), context_len)


@app.get("/models/recommended")
def models_recommended(context_len: int = 8192):
    return local_index.recommended(models_dir(), memory.gpu_info().get("vram_total", 0), context_len)


class LoadReq(BaseModel):
    model_id: str
    quantization: str = "4bit"
    dtype: str = "auto"
    trust_remote_code: bool = False
    context_length: int = 8192


@app.post("/models/load")
async def models_load(req: LoadReq):
    if holder.loading:
        raise HTTPException(409, f"Şu anda zaten bir model yükleniyor: {holder.loading}")
    path = local_index.resolve(models_dir(), req.model_id)
    if path is None:
        raise HTTPException(404, f"Model diskte bulunamadı: {req.model_id}")
    result: dict = {}

    def work():
        try:
            # Olay döngüsünü bloklamamak için iptal+bekleme bu iş parçacığında yapılır
            with model_exclusive():
                generator.reset_cache()
                lm = holder.load(req.model_id, path, req.quantization, req.dtype, req.trust_remote_code,
                                 req.context_length)
            result["ok"] = {
                "id": lm.model_id,
                "path": lm.path,
                "quantization": lm.quantization,
                "dtype": lm.dtype,
                "device": lm.device,
                "load_seconds": round(lm.load_seconds, 1),
                "vram_after_load": lm.vram_after_load,
                "native_tools": False if lm.tokenizer is None else supports_tools(lm.tokenizer),
            }
        except Exception as e:  # noqa: BLE001
            log.exception("Model yüklenemedi")
            msg = f"{type(e).__name__}: {e}"
            if "OutOfMemory" in msg or "out of memory" in msg.lower():
                msg = OOM_HINT
            result["error"] = msg

    th = threading.Thread(target=work, daemon=True)
    th.start()

    async def events():
        t0 = time.time()
        yield sse({"type": "status", "message": f"{req.model_id} yükleniyor ({req.quantization})..."})
        while th.is_alive():
            await asyncio.sleep(1.0)
            yield sse({"type": "status", "elapsed": round(time.time() - t0),
                       "vram_used": memory.gpu_info().get("vram_used")})
        if "error" in result:
            yield sse({"type": "error", "message": result["error"]})
        else:
            yield sse({"type": "done", "model": result["ok"]})

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/models/unload")
def models_unload():
    with model_exclusive():
        generator.reset_cache()
        holder.unload()
    return {"ok": True}


class BenchmarkReq(BaseModel):
    model_id: str | None = None
    quantization: str = "4bit"
    dtype: str = "auto"
    trust_remote_code: bool = False
    context_length: int = 8192
    max_new_tokens: int = 64


@app.post("/models/benchmark")
def models_benchmark(req: BenchmarkReq):
    """Yüklü (veya belirtilen) modelde 64 tokenlık standart bir kodlama testi çalıştırıp TTFT ve tok/sn hızını ölçer."""
    lm = holder.current
    if req.model_id and (lm is None or lm.model_id != req.model_id):
        if holder.loading:
            raise HTTPException(409, f"Şu anda başka bir model yükleniyor: {holder.loading}")
        path = local_index.resolve(models_dir(), req.model_id)
        if path is None:
            raise HTTPException(404, f"Model diskte bulunamadı: {req.model_id}")
        with model_exclusive():
            generator.reset_cache()
            lm = holder.load(req.model_id, path, req.quantization, req.dtype, req.trust_remote_code,
                             req.context_length)
    if lm is None:
        raise HTTPException(409, "Test edilecek yüklü model yok.")

    generator.reset_cache()
    bench_messages = [
        {"role": "system", "content": "You are a concise coding assistant."},
        {"role": "user", "content": "Write a fast Python function `fib(n)` using iteration and explain its time complexity in one sentence."},
    ]
    stats: dict | None = None
    err_msg: str | None = None
    for ev in generator.stream(lm, bench_messages, max_new_tokens=req.max_new_tokens, temperature=0.0,
                               top_p=1.0, stop=[], context_length=req.context_length, tools=None):
        if ev.get("type") == "error":
            err_msg = ev.get("message")
        elif ev.get("type") == "done":
            stats = ev.get("stats")

    if err_msg:
        raise HTTPException(500, err_msg)
    if not stats:
        raise HTTPException(500, "Hız testi tamamlanamadı.")

    ttft_s = float(stats.get("time_to_first_token") or stats.get("prefill_seconds") or 0.0)
    tps = float(stats.get("tokens_per_second") or 0.0)
    return {
        "model_id": lm.model_id,
        "device": lm.device,
        "quantization": lm.quantization,
        "tokens": int(stats.get("completion_tokens") or 0),
        "seconds": float(stats.get("seconds") or 0.0),
        "ttft_ms": round(ttft_s * 1000),
        "tokens_per_second": round(tps, 1),
        "vram_used": stats.get("vram_used") or memory.gpu_info().get("vram_used"),
    }


class LinkReq(BaseModel):
    path: str
    id: str | None = None


@app.post("/models/link")
def models_link(req: LinkReq):
    try:
        entry = local_index.add_external_link(models_dir(), req.path, req.id)
        return {"ok": True, "entry": entry}
    except Exception as e:
        raise HTTPException(400, str(e))


def _deletable(path: Path) -> bool:
    """Yalnızca model klasörünün ya da HF önbelleğinin İÇİNDEKİ yollar silinebilir (köklerin kendisi değil)."""
    target = path.resolve()
    for root in (models_dir(), local_index.hf_hub_dir()):
        try:
            if root.resolve() in target.parents:
                return True
        except OSError:
            continue
    return False


@app.delete("/models/local/{model_id:path}")
def models_delete(model_id: str):
    if local_index.remove_external_link(models_dir(), model_id):
        if holder.current and holder.current.model_id == model_id:
            with model_exclusive():
                generator.reset_cache()
                holder.unload()
        return {"ok": True, "unlinked": True}
    path = local_index.resolve(models_dir(), model_id)
    if path is None:
        raise HTTPException(404, "Model bulunamadı")
    resolved_path = path.resolve()
    # Eğer model Hugging Face önbelleğindeyse (models--org--repo/snapshots/hash), üstteki models--* klasörünü sil
    for parent in [resolved_path, *resolved_path.parents]:
        if parent.name.startswith("models--") and parent.parent.name == "hub":
            path = parent
            break
    if not _deletable(path):
        raise HTTPException(403, "Bu model Yerel Ajan'ın model klasörünün ve Hugging Face önbelleğinin dışında; "
                                 "diskten silinmedi.")
    for jid, j in list(jobs.items()):
        if j.get("key") == model_id or j.get("label") == model_id or j.get("result") == str(path):
            j["cancel"].set()
            jobs.pop(jid, None)
    cur_path = Path(holder.current.path).resolve() if holder.current else None
    if cur_path is not None and (cur_path == path.resolve() or path.resolve() in cur_path.parents):
        with model_exclusive():
            generator.reset_cache()
            holder.unload()
    for attempt in range(5):
        try:
            if path.is_file():
                for gf in local_index._gguf_group_files(path):
                    gf.unlink(missing_ok=True)
            else:
                shutil.rmtree(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.3)
    return {"ok": True}


# ---------------------------------------------------------------- sohbet

class ChatReq(BaseModel):
    messages: list[dict]
    max_new_tokens: int = 2048
    temperature: float = 0.2
    top_p: float = 0.95
    stop: list[str] = Field(default_factory=list)
    context_length: int = 8192
    tools: list[dict] | None = None
    enable_thinking: bool = True


@app.post("/chat")
async def chat(req: ChatReq, request: Request):
    lm = holder.current
    if lm is None:
        raise HTTPException(409, "Yüklü model yok. Önce bir model seçin.")
    gen = generator.stream(lm, req.messages, req.max_new_tokens, req.temperature, req.top_p,
                           req.stop, req.context_length, req.tools, enable_thinking=req.enable_thinking)
    sentinel = object()
    pull_lock = threading.Lock()
    started = False
    completed = False

    def pull():
        nonlocal started, completed
        with pull_lock:  # jeneratör aynı anda iki iş parçacığından ilerletilemez
            started = True
            ev = next(gen, sentinel)
            if ev is sentinel:
                completed = True
            return ev

    def finish():
        if completed:
            return  # normal bitti: iptal bayrağına dokunma (sıradaki isteği yanlışlıkla iptal etmesin)
        generator.cancel()
        with pull_lock:
            if not started:
                gen.close()  # hiç başlamadıysa çalıştırma: boşuna tam bir yanıt üretilmesin
                return
            if completed:
                return
            generator.cancel()  # süren pull() başlangıçta bayrağı temizlemiş olabilir
            for _ in gen:  # jeneratörü bitir ki üretim kilidi serbest kalsın
                pass

    async def events():
        try:
            while True:
                task = asyncio.ensure_future(asyncio.to_thread(pull))
                # Uzun ön-işlemede (büyük istem, hibrit/CPU modu) dakikalarca olay gelmeyebilir. Boş SSE yorum
                # satırı bağlantıyı canlı tutar (istemcinin gövde zaman aşımı akışı koparıp sessizce bitirmesin)
                # ve istemci gittiyse üretimin beklemeden iptal edilmesini sağlar.
                while True:
                    done, _ = await asyncio.wait({task}, timeout=HEARTBEAT_SECONDS)
                    if done:
                        break
                    yield ": ping\n\n"
                    if await request.is_disconnected():
                        generator.cancel()
                ev = task.result()
                if ev is sentinel:
                    break
                yield sse(ev)
                if await request.is_disconnected():
                    generator.cancel()
        finally:
            await asyncio.to_thread(finish)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/chat/cancel")
def chat_cancel():
    generator.cancel()
    return {"ok": True}


# ---------------------------------------------------------------- indirme

@app.get("/hf/search")
def hf_search(request: Request, q: str = "", quantization: str = "4bit", context_len: int = 8192):
    try:
        vram_total = memory.gpu_info().get("vram_total", 0)
        return hf.search(q, request.headers.get("x-hf-token"), vram_total=vram_total,
                         quantization=quantization, context_len=context_len)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Hugging Face araması başarısız: {e}")


@app.get("/hf/whoami")
def hf_whoami(request: Request):
    return hf.whoami(request.headers.get("x-hf-token"))


class PlanReq(BaseModel):
    source: str = "hf"
    repo_id: str | None = None
    revision: str | None = None
    allow_patterns: list[str] | None = None
    url: str | None = None
    name: str | None = None


@app.post("/download/plan")
def download_plan(req: PlanReq, request: Request):
    token = request.headers.get("x-hf-token")
    vram_total = memory.gpu_info().get("vram_total", 0)
    if req.source == "hf":
        if not (req.repo_id or "").strip():
            raise HTTPException(400, "Hugging Face repo kimliği gerekli (örn. Qwen/Qwen2.5-Coder-7B-Instruct).")
    else:
        req.url = _require_http_url(req.url)
    try:
        if req.source == "hf":
            p = hf.plan(req.repo_id, req.revision, token, req.allow_patterns)
            is_gguf = bool(p.get("gguf"))
            params = (p["weights_bytes"] / 0.58 if is_gguf else p["weights_bytes"] / 2) if p["weights_bytes"] else None
            target = models_dir() / hf.folder_name(req.repo_id)
        else:
            size, fname = head_size(req.url)
            is_gguf = fname.lower().endswith(".gguf")
            p = {"url": req.url, "files": [{"path": fname, "size": size or 0}], "total_bytes": size or 0, "gguf": is_gguf}
            params = (size / 0.58) if (size and is_gguf) else ((size / 2) if size and fname.endswith(".safetensors") else None)
            target = models_dir() / safe_name(req.name or Path(fname).stem)
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"{type(e).__name__}: {e}")
    already = memory.dir_size(target) if target.exists() else 0
    gguf_bytes = p.get("weights_bytes") or p.get("total_bytes") if p.get("gguf") else None
    est = {q: memory.estimate_vram(params, q, gguf_bytes=gguf_bytes) for q in ("4bit", "8bit", "none")}
    p.update({
        "target": str(target),
        "already_bytes": already,
        "disk_free": memory.disk_free(str(models_dir())),
        "vram_total": vram_total,
        "params_estimate": params,
        "vram_estimate": est,
        "fit": {q: memory.fit_label(v, vram_total, allow_hybrid=True) for q, v in est.items()},
    })
    return p


class DownloadReq(PlanReq):
    sha256: str | None = None


@app.post("/download")
def download_start(req: DownloadReq, request: Request):
    token = request.headers.get("x-hf-token")
    if req.source == "hf":
        if not (req.repo_id or "").strip():
            raise HTTPException(400, "Hugging Face repo kimliği gerekli.")
    else:
        req.url = _require_http_url(req.url)
    for j in jobs.values():
        if j["status"] == "running" and j["key"] == (req.repo_id or req.url):
            return {"id": j["id"], "existing": True}
    job_id = uuid.uuid4().hex[:10]
    cancel = threading.Event()
    progress = Progress()
    job = {"id": job_id, "key": req.repo_id or req.url, "label": req.repo_id or req.name or req.url,
           "source": req.source, "repo_id": req.repo_id, "url": req.url, "name": req.name, "sha256": req.sha256,
           "status": "running", "error": None, "result": None, "cancel": cancel, "progress": progress,
           "paused": False}
    jobs[job_id] = job

    def work():
        partial_folder: Path | None = None
        try:
            if req.source == "hf":
                p = hf.plan(req.repo_id, req.revision, token, req.allow_patterns)
                partial_folder = models_dir() / hf.folder_name(p["repo_id"])
                target = hf.download(p, models_dir(), token, progress, cancel)
            else:
                size, fname = head_size(req.url)
                progress.total = size or 0
                progress.current_file = fname
                folder = models_dir() / safe_name(req.name or Path(fname).stem)
                partial_folder = folder
                folder.mkdir(parents=True, exist_ok=True)
                meta = folder / ".yerel-ajan.json"
                meta_data = {"source": "url", "url": req.url, "name": req.name, "total_bytes": size,
                             "gguf": fname.lower().endswith(".gguf")}
                meta.write_text(json.dumps({**meta_data, "complete": False}), encoding="utf-8")
                path = download_file(req.url, folder / fname, progress, cancel, sha256=req.sha256,
                                     expected_size=size)
                target = maybe_extract(path)
                meta.write_text(json.dumps({**meta_data, "complete": True}), encoding="utf-8")
            job["result"] = str(target)
            job["status"] = "done"
            log.info("İndirme tamamlandı: %s -> %s", job["label"], target)
        except Cancelled:
            job["status"] = "paused" if job["paused"] else "cancelled"
            if not job["paused"] and partial_folder is not None:
                cleanup_cancelled_dir(partial_folder)
        except Exception as e:  # noqa: BLE001
            log.exception("İndirme hatası")
            job["status"] = "error"
            job["error"] = str(e)

    threading.Thread(target=work, daemon=True).start()
    return {"id": job_id}


def _job_view(j: dict) -> dict:
    return {"id": j["id"], "label": j["label"], "source": j.get("source", "hf"),
            "repo_id": j.get("repo_id"), "url": j.get("url"), "name": j.get("name"), "sha256": j.get("sha256"),
            "status": j["status"], "error": j["error"],
            "result": j["result"], **j["progress"].snapshot()}


@app.get("/downloads")
def downloads():
    return [_job_view(j) for j in jobs.values()]


@app.get("/download/{job_id}")
async def download_progress(job_id: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "İş bulunamadı")

    async def events():
        while True:
            yield sse(_job_view(j))
            if j["status"] != "running":
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/download/{job_id}/cancel")
def download_cancel(job_id: str, pause: bool = False):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "İş bulunamadı")
    j["paused"] = pause
    j["cancel"].set()
    return {"ok": True}


# ---------------------------------------------------------------- giriş

def watch_clients():
    """Bağlı editör pencerelerini (PID) izler; tüm bağlı pencereler kapandığında sunucuyu sonlandırır."""
    import psutil
    empty_checks = 0
    while True:
        time.sleep(3)
        with client_pids_lock:
            dead = [p for p in client_pids if not psutil.pid_exists(p)]
            for p in dead:
                client_pids.discard(p)
            active = len(client_pids)
        if active == 0:
            empty_checks += 1
            if empty_checks >= 2:
                log.info("Bağlı tüm editör pencereleri kapandı, backend sonlanıyor.")
                lock_file = getattr(ARGS, "lock_file", None)
                if lock_file:
                    Path(lock_file).unlink(missing_ok=True)
                os._exit(0)
        else:
            empty_checks = 0


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    # Token tercihen ortam değişkeniyle verilir: komut satırı argümanları diğer yerel süreçlerce görülebilir
    ap.add_argument("--token", default=None)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--parent-pid", type=int, default=0)
    ap.add_argument("--lock-file", default=None)
    ARGS = ap.parse_args()
    ARGS.token = ARGS.token or os.environ.pop(TOKEN_ENV, None)
    if not ARGS.token:
        ap.error(f"--token ya da {TOKEN_ENV} ortam değişkeni gerekli")
    # Önceki oturumdan kalmış olabilecek geçici offload dosyalarını temizle
    shutil.rmtree(Path(tempfile.gettempdir()) / "yerel-ajan-offload", ignore_errors=True)
    if ARGS.parent_pid:
        with client_pids_lock:
            client_pids.add(ARGS.parent_pid)
        threading.Thread(target=watch_clients, daemon=True).start()
    g = memory.gpu_info()
    log.info("GPU: %s | VRAM %.1f GB | RAM %.1f GB | torch %s | CUDA %s",
             g.get("name") or "yok (CPU)",
             (g.get("vram_total") or 0) / memory.GB,
             (g.get("ram_total") or 0) / memory.GB,
             g.get("torch"), g.get("cuda"))
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=ARGS.port, log_level="warning")


if __name__ == "__main__":
    main()
