"""Hugging Face: arama, her donanıma uyumlu dinamik uyumluluk/MoE/ayar analizi, token doğrulama ve ilerlemeli indirme."""
from __future__ import annotations

import fnmatch
import json
import os
import re
import threading
from pathlib import Path

from engine import memory
from .url import Progress, download_file, inside

DEFAULT_PATTERNS = ["*.safetensors", "*.json", "tokenizer*", "*.model", "*.txt", "*.tiktoken", "*.py"]
# .py yalnızca trust_remote_code gerektiren modeller için indirilir; varsayılan olarak çalıştırılmaz.


def endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def split_repo_quant(repo_id: str) -> tuple[str, str | None]:
    """'Qwen/Qwen2.5-Coder-32B-Instruct-GGUF:q3_k_m' biçimindeki repo_id'yi ayırır."""
    if ":" in repo_id:
        base, q = repo_id.split(":", 1)
        return base.strip(), q.strip() or None
    return repo_id.strip(), None


def folder_name(repo_id: str) -> str:
    return repo_id.replace("/", "__").replace(":", "__")


def resolve_token(header_token: str | None = None) -> tuple[str | None, str]:
    """Token kaynağını sırasıyla çözer: istek başlığı -> ortam değişkeni -> yerel HF CLI önbelleği."""
    if header_token and header_token.strip():
        return header_token.strip(), "extension"
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val, f"env:{env_key}"
    try:
        from huggingface_hub import get_token
        cached = get_token()
        if cached and cached.strip():
            return cached.strip(), "hf_cache"
    except Exception:
        pass
    return None, "none"


def _api(token: str | None):
    from huggingface_hub import HfApi
    resolved, _ = resolve_token(token)
    return HfApi(endpoint=endpoint(), token=resolved or None)


def whoami(token: str | None = None) -> dict:
    """Mevcut HF token durumunu ve kullanıcı adını doğrular."""
    resolved, source = resolve_token(token)
    if not resolved:
        return {"has_token": False, "valid": False, "username": None, "source": "none", "error": None}
    try:
        info = _api(resolved).whoami()
        return {
            "has_token": True,
            "valid": True,
            "username": info.get("name"),
            "fullname": info.get("fullname"),
            "source": source,
            "error": None,
        }
    except Exception as e:  # noqa: BLE001
        return {
            "has_token": True,
            "valid": False,
            "username": None,
            "source": source,
            "error": f"Token doğrulanamadı: {e}",
        }


def _lfs_sha256(sibling) -> str | None:
    """Depo dosyasının LFS SHA256 özeti (varsa); indirme sonrası bütünlük doğrulaması için."""
    lfs = getattr(sibling, "lfs", None)
    if not lfs:
        return None
    sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    return sha.lower() if isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sha) else None


def _file_entry(sibling) -> dict:
    entry = {"path": sibling.rfilename, "size": sibling.size or 0}
    sha = _lfs_sha256(sibling)
    if sha:
        entry["sha256"] = sha
    return entry


def _pick_gguf_files(siblings: list, quant_hint: str | None = None) -> list[dict]:
    """GGUF deposundaki tüm varyantları indirmek yerine en uygun (veya istenen) quant dosyasını seçer."""
    ggufs = []
    for s in siblings:
        name = s.rfilename
        if not name.lower().endswith(".gguf"):
            continue
        low = os.path.basename(name).lower()
        if "mmproj" in low or "imatrix" in low or "vocab" in low:
            continue
        ggufs.append({**_file_entry(s), "low": low})
    if not ggufs:
        return []

    prefs = []
    if quant_hint:
        prefs.append(quant_hint.lower().replace("-", "_"))
    prefs.extend(["q4_k_m", "q4_k_s", "q4_0", "q3_k_m", "iq4_xs", "iq3_m", "q3_k_s", "q5_k_m", "q8_0", "f16"])

    chosen_group: list[dict] = []
    for pref in prefs:
        matches = [g for g in ggufs if pref in g["low"].replace("-", "_")]
        if matches:
            shards = [g for g in matches if re.search(r"-\d{5}-of-\d{5}\.gguf$", g["low"])]
            if shards:
                first_prefix = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", shards[0]["low"])
                chosen_group = [g for g in shards if g["low"].startswith(first_prefix)]
            else:
                matches.sort(key=lambda x: x["size"] or 0)
                chosen_group = [matches[0]]
            break

    if not chosen_group:
        ggufs.sort(key=lambda x: x["size"] or 0)
        chosen_group = [ggufs[0]]

    return [{k: v for k, v in g.items() if k != "low"} for g in chosen_group]


def _extract_params_b(model_id: str, tags: list[str], safetensors_meta: object = None) -> float | None:
    """Model kimliği, etiketler veya safetensors üstverisinden yaklaşık parametre sayısını (milyar) tahmin eder."""
    if safetensors_meta is not None:
        total = getattr(safetensors_meta, "total", None)
        if isinstance(total, (int, float)) and total > 0:
            return round(total / 1e9, 2)
        if isinstance(safetensors_meta, dict) and isinstance(safetensors_meta.get("total"), (int, float)):
            return round(safetensors_meta["total"] / 1e9, 2)
    text = f"{model_id} {' '.join(tags)}"
    moe = re.search(r"(?:^|[^a-zA-Z0-9])(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB](?:$|[^a-zA-Z0-9])", text)
    if moe:
        return round(float(moe.group(1)) * float(moe.group(2)) * 0.85, 1)
    m = re.search(r"(?:^|[-_/ ])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_/ .])", model_id)
    if m:
        val = float(m.group(1))
        if 0.05 <= val <= 500:
            return val
    m_m = re.search(r"(?:^|[-_/ ])(\d{2,4})\s*[mM](?:$|[-_/ .])", model_id)
    if m_m:
        return round(float(m_m.group(1)) / 1000.0, 2)
    return None


def analyze_compatibility(model_id: str, tags: list[str], gated: bool, vram_total: int = 0,
                          quantization: str = "4bit", context_len: int = 8192,
                          safetensors_meta: object = None) -> dict:
    """HF modelinin Yerel Ajan Python motoru ve mevcut sistemin GPU/RAM kapasitesi ile uyumluluğunu analiz eder."""
    low_id = model_id.lower()
    low_tags = {t.lower() for t in tags}

    is_gguf = "gguf" in low_tags or low_id.endswith("-gguf") or ".gguf" in low_id or "_gguf" in low_id

    incompat_reasons: list[str] = []
    if "mlx" in low_tags or "-mlx" in low_id or low_id.startswith("mlx-community/"):
        incompat_reasons.append("Apple Silicon (MLX) formatı — Windows/Linux CUDA üzerinde çalışmaz")
    if "exl2" in low_tags or "exl2" in low_id or "exllamav2" in low_tags:
        incompat_reasons.append("ExLlamaV2 (EXL2) formatı — Safetensors veya GGUF sürümünü seçin")
    if ("onnx" in low_tags and "safetensors" not in low_tags and not is_gguf) or low_id.endswith("-onnx"):
        incompat_reasons.append("ONNX formatı — Safetensors veya GGUF sürümünü seçin")
    if "openvino" in low_tags or low_id.endswith("-ov"):
        incompat_reasons.append("OpenVINO formatı — Safetensors veya GGUF sürümünü seçin")
    if "awq" in low_tags or "-awq" in low_id:
        incompat_reasons.append("AWQ kuantalaması — 4-bit NF4 (Safetensors) veya GGUF sürümünü tercih edin")
    if ("gptq" in low_tags or "-gptq" in low_id) and not is_gguf:
        incompat_reasons.append("GPTQ kuantalaması — Safetensors veya GGUF sürümünü tercih edin")

    params_b = _extract_params_b(model_id, tags, safetensors_meta)
    est_bytes = int(params_b * 1e9 * 0.56) if (is_gguf and params_b) else None
    vram_est = memory.estimate_vram(params_b * 1e9 if params_b else None, quantization, context_len, gguf_bytes=est_bytes)
    fit = memory.fit_label(vram_est, vram_total, allow_hybrid=True)
    moe_info = memory.detect_moe(model_id)
    hw_rec = memory.recommend_for_hardware(
        params_b * 1e9 if params_b else None,
        vram_total,
        is_gguf=is_gguf,
        gguf_bytes=est_bytes,
        pre_quantized=is_gguf,
        moe_info=moe_info,
        model_id=model_id,
    )
    extra_meta = {
        "is_moe": hw_rec["is_moe"],
        "moe_label": hw_rec["moe_label"],
        "arch_label": hw_rec["arch_label"],
        "capabilities": hw_rec["capabilities"],
        "note": hw_rec["description"],
        "recommended_settings": hw_rec["summary"],
    }

    if incompat_reasons:
        return {
            "compat": "bad",
            "compat_label": "Uyumsuz Format",
            "compat_reason": incompat_reasons[0],
            "params_b": params_b,
            "vram_estimate": vram_est,
            "fit": "uygun değil",
            **extra_meta,
        }

    has_st = "safetensors" in low_tags
    vram_gb = f"~{vram_est / memory.GB:.1f} GB" if vram_est else None
    total_gb = f"{vram_total / memory.GB:.0f} GB" if vram_total else None

    if fit == "uygun değil" and vram_gb and total_gb:
        return {
            "compat": "warn",
            "compat_label": "Bellek Aşımı Riski",
            "compat_reason": f"Tahmini bellek {vram_gb} (GPU {total_gb} + Sistem RAM sınırını aşıyor) — Daha küçük veya Q3/Q4 GGUF sürümünü deneyin",
            "params_b": params_b,
            "vram_estimate": vram_est,
            "fit": fit,
            **extra_meta,
        }

    if is_gguf:
        if fit.startswith("hibrit"):
            reason = f"GGUF Hibrit (GPU + RAM): {vram_gb or ''} model katmanları GPU VRAM ve Sistem RAM arasında paylaştırılır · {hw_rec['summary']}"
        else:
            reason = f"GGUF: {vram_gb + ' bellek — ' if vram_gb else ''}{hw_rec['summary']}"
        if gated:
            reason += " · Gated (HF Token gerekir)"
        return {
            "compat": "ok",
            "compat_label": "Uyumlu (GGUF · Hibrit)" if fit.startswith("hibrit") else "Uyumlu (GGUF)",
            "compat_reason": reason,
            "params_b": params_b,
            "vram_estimate": vram_est,
            "fit": fit,
            **extra_meta,
        }

    if fit.startswith("hibrit") and vram_gb:
        return {
            "compat": "ok",
            "compat_label": "Uyumlu (Hibrit GPU+RAM)",
            "compat_reason": f"Tahmini {vram_gb} ({quantization}) — {hw_rec['summary']}",
            "params_b": params_b,
            "vram_estimate": vram_est,
            "fit": fit,
            **extra_meta,
        }

    if fit == "zor" and vram_gb and total_gb:
        return {
            "compat": "warn",
            "compat_label": "Sınırda VRAM",
            "compat_reason": f"Tahmini {vram_gb} VRAM ({quantization}) — {total_gb} GPU belleğinde sınırda çalışır · {hw_rec['summary']}",
            "params_b": params_b,
            "vram_estimate": vram_est,
            "fit": fit,
            **extra_meta,
        }

    if has_st:
        reason = f"Safetensors · {vram_gb + ' VRAM (' + quantization + ')' if vram_gb else 'Doğrudan GPU destekli'} · {hw_rec['summary']}"
        if gated:
            reason += " · Gated (HF Token gerekir)"
        return {
            "compat": "ok",
            "compat_label": "Uyumlu (Safetensors)",
            "compat_reason": reason,
            "params_b": params_b,
            "vram_estimate": vram_est,
            "fit": fit,
            **extra_meta,
        }

    return {
        "compat": "warn",
        "compat_label": "Kontrol Edin",
        "compat_reason": f"Safetensors/GGUF etiketi belirtilmemiş (.bin ağırlıklar trustRemoteCode gerektirebilir) · {hw_rec['summary']}",
        "params_b": params_b,
        "vram_estimate": vram_est,
        "fit": fit,
        **extra_meta,
    }


def search(query: str, token: str | None = None, limit: int = 35, vram_total: int = 0,
           quantization: str = "4bit", context_len: int = 8192) -> list[dict]:
    api = _api(token)
    out = []
    for m in api.list_models(search=query or None, filter="text-generation", sort="downloads", limit=limit):
        raw_tags = list(getattr(m, "tags", None) or [])
        gated = bool(getattr(m, "gated", False))
        st_meta = getattr(m, "safetensors", None)
        compat = analyze_compatibility(m.id, raw_tags, gated, vram_total, quantization, context_len, st_meta)
        clean_tags = [
            t for t in raw_tags
            if not t.startswith(("region:", "license:", "arxiv:", "dataset:", "base_model:"))
        ][:8]
        out.append({
            "id": m.id,
            "downloads": getattr(m, "downloads", None),
            "likes": getattr(m, "likes", None),
            "gated": gated,
            "tags": clean_tags,
            **compat,
        })
    order = {"ok": 0, "warn": 1, "bad": 2}
    out.sort(key=lambda x: (order.get(x["compat"], 1), -(x.get("downloads") or 0)))
    return out


def plan(repo_id: str, revision: str | None, token: str | None,
         allow_patterns: list[str] | None = None) -> dict:
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
    clean_repo, quant_hint = split_repo_quant(repo_id)
    api = _api(token)
    try:
        info = api.model_info(clean_repo, revision=revision, files_metadata=True)
    except GatedRepoError as e:
        raise PermissionError(
            f"'{clean_repo}' erişimi kısıtlı (gated). Hugging Face'te model sayfasında lisansı kabul edin "
            "ve Model Yöneticisi'nden veya 'Yerel Ajan: Hugging Face Token Ayarla' komutuyla token girin.") from e
    except RepositoryNotFoundError as e:
        raise FileNotFoundError(f"Hugging Face'te '{clean_repo}' bulunamadı (ya da özel/gated model için token gerekiyor).") from e

    siblings = info.siblings or []
    gguf_picked = _pick_gguf_files(siblings, quant_hint)
    is_gguf = len(gguf_picked) > 0 and not any(s.rfilename.endswith(".safetensors") for s in siblings)

    if is_gguf:
        files = gguf_picked
        for s in siblings:
            if s.rfilename in ("config.json", "tokenizer_config.json", "README.md"):
                files.append(_file_entry(s))
        total = sum(f["size"] for f in files)
        weights = sum(f["size"] for f in files if f["path"].lower().endswith(".gguf"))
        return {
            "repo_id": repo_id,
            "clean_repo_id": clean_repo,
            "revision": revision or info.sha,
            "sha": info.sha,
            "gated": bool(getattr(info, "gated", False)),
            "files": files,
            "total_bytes": total,
            "weights_bytes": weights,
            "safetensors": True,
            "gguf": True,
            "pipeline_tag": getattr(info, "pipeline_tag", None),
        }

    patterns = allow_patterns or DEFAULT_PATTERNS
    skip_prefixes = ("original/", "onnx/", "gguf/", "coreml/")
    files = []
    for s in siblings:
        name = s.rfilename
        if name.startswith(skip_prefixes):
            continue
        if any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(os.path.basename(name), p) for p in patterns):
            files.append(_file_entry(s))
    names ={f["path"] for f in files}
    if "model.safetensors.index.json" in names:
        files = [f for f in files if f["path"] != "consolidated.safetensors"]
    has_st = any(f["path"].endswith(".safetensors") for f in files)
    if not has_st:
        for s in siblings:
            if not s.rfilename.startswith(skip_prefixes) and s.rfilename.endswith(".bin") and "pytorch_model" in s.rfilename:
                files.append(_file_entry(s))
    total = sum(f["size"] for f in files)
    weights = sum(f["size"] for f in files if f["path"].endswith((".safetensors", ".bin")))
    return {
        "repo_id": repo_id,
        "clean_repo_id": clean_repo,
        "revision": revision or info.sha,
        "sha": info.sha,
        "gated": bool(getattr(info, "gated", False)),
        "files": files,
        "total_bytes": total,
        "weights_bytes": weights,
        "safetensors": has_st,
        "gguf": False,
        "pipeline_tag": getattr(info, "pipeline_tag", None),
    }


def download(p: dict, models_dir: Path, token: str | None, progress: Progress,
             cancel: threading.Event) -> Path:
    from huggingface_hub import hf_hub_url
    target = models_dir / folder_name(p["repo_id"])
    target.mkdir(parents=True, exist_ok=True)
    resolved_tok, _ = resolve_token(token)
    headers = {"Authorization": f"Bearer {resolved_tok}"} if resolved_tok else {}
    progress.total = p["total_bytes"]
    is_gguf = bool(p.get("gguf"))
    clean_repo = p.get("clean_repo_id") or split_repo_quant(p["repo_id"])[0]
    params_est = (p["weights_bytes"] / 0.58 if is_gguf else p["weights_bytes"] / 2) if p["weights_bytes"] else None
    meta = {
        "source": "hf",
        "repo_id": p["repo_id"],
        "clean_repo_id": clean_repo,
        "revision": p["revision"],
        "total_bytes": p["total_bytes"],
        "params_estimate": params_est,
        "gguf": is_gguf,
    }
    _write_meta(target, {**meta, "complete": False})
    for f in p["files"]:
        progress.current_file = f["path"]
        url = hf_hub_url(clean_repo, f["path"], revision=p["revision"], endpoint=endpoint())
        dest = inside(target, target / f["path"])  # depo yolu hedef klasörün dışına çıkamaz
        download_file(url, dest, progress, cancel, headers=headers,
                      sha256=f.get("sha256"), expected_size=f["size"] or None)
    _write_meta(target, {**meta, "complete": True})
    return target


def _write_meta(target: Path, meta: dict) -> None:
    (target / ".yerel-ajan.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
