"""GPU / VRAM ve Sistem RAM bilgisi, her donanıma uyumlu dinamik bellek/ayar önerileri ve model profili analizi."""
from __future__ import annotations

import gc
import json
import os
import re
import struct
from pathlib import Path

GB = 1024 ** 3


def ram_info() -> dict:
    """Sistem RAM bilgisini döndürür (hibrit CPU+GPU offload hesabı için)."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"ram_total": int(vm.total), "ram_available": int(vm.available)}
    except Exception:
        return {"ram_total": 16 * GB, "ram_available": 8 * GB}


_gguf_vram_used: int = 0


def set_gguf_vram_used(n_bytes: int) -> None:
    global _gguf_vram_used
    _gguf_vram_used = max(0, int(n_bytes))


def gpu_info() -> dict:
    ram = ram_info()
    try:
        import torch
    except ImportError:
        return {"available": False, "name": None, "vram_total": 0, "vram_used": 0, "torch": None, **ram}
    if not torch.cuda.is_available():
        return {"available": False, "name": None, "vram_total": 0, "vram_used": 0,
                "torch": torch.__version__, "cuda": None, **ram}
    # get_device_properties ve memory_reserved/allocated çağrıları GPU üzerinde CUDA Compute Context
    # başlatmaz; böylece bir model yüklenene kadar ekran kartı uyandırılmaz ve 0 B VRAM kullanılır.
    props = torch.cuda.get_device_properties(0)
    total = int(props.total_memory)
    reserved = int(torch.cuda.memory_reserved(0))
    allocated = int(torch.cuda.memory_allocated(0))
    used = max(reserved, allocated, _gguf_vram_used)
    return {
        "available": True,
        "name": props.name,
        "vram_total": total,
        "vram_used": used,
        "vram_reserved_by_us": max(reserved, _gguf_vram_used),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "bf16": bool(props.major >= 8),
        **ram,
    }


def free_memory() -> None:
    set_gguf_vram_used(0)
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available() and (torch.cuda.memory_reserved(0) > 0 or torch.cuda.memory_allocated(0) > 0):
            clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if clear:
                clear()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def _safetensors_param_count(path: Path) -> int:
    """Safetensors başlığını okuyarak parametre sayısını bulur (ağırlıkları yüklemeden)."""
    count = 0
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    for k, v in header.items():
        if k == "__metadata__":
            continue
        numel = 1
        for d in v["shape"]:
            numel *= d
        count += numel
    return count


def model_param_count(model_dir: Path) -> int | None:
    m = re.search(r"(?:^|[-_ ])(?:[eE])?(\d+(?:\.\d+)?)\s*[bB](?:$|[-_ .])", model_dir.name)
    if model_dir.is_file():
        if m:
            return int(float(m.group(1)) * 1e9)
        if model_dir.suffix.lower() == ".gguf":
            return int(model_dir.stat().st_size / 0.58)
        return None
    files = list(model_dir.glob("*.safetensors"))
    if files:
        try:
            return sum(_safetensors_param_count(f) for f in files)
        except Exception:
            pass
    if m:
        return int(float(m.group(1)) * 1e9)
    ggufs = list(model_dir.glob("*.gguf"))
    if ggufs:
        total_bytes = sum(f.stat().st_size for f in ggufs)
        return int(total_bytes / 0.58)
    return None


def detect_moe(model_id: str, cfg: dict | None = None) -> dict:
    """Model kimliği veya config.json üzerinden mimariyi (MoE veya Yoğun/Dense) ve aktif parametreyi tespit eder."""
    cfg = cfg or {}
    low = (model_id or "").lower()
    arch = " ".join(cfg.get("architectures") or []).lower()
    mtype = str(cfg.get("model_type") or "").lower()

    num_experts = (
        cfg.get("num_local_experts")
        or cfg.get("num_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("moe_num_experts")
    )
    experts_per_tok = (
        cfg.get("num_experts_per_tok")
        or cfg.get("num_selected_experts")
        or cfg.get("top_k")
    )

    active_match = re.search(r"-a(\d+(?:\.\d+)?)b\b", low)
    active_b = float(active_match.group(1)) if active_match else None

    nxm = re.search(r"(\d+)x(\d+(?:\.\d+)?)b\b", low)
    is_moe = bool(
        num_experts
        or active_b
        or nxm
        or "moe" in low
        or "moe" in arch
        or "moe" in mtype
        or "mixtral" in low
        or "mixtral" in mtype
    )
    if not is_moe:
        return {
            "is_moe": False,
            "moe_label": None,
            "arch_label": "Yoğun (Dense)",
            "active_params_b": None,
        }

    if active_b:
        label = f"MoE ({active_b:g}B aktif)"
    elif num_experts and experts_per_tok:
        label = f"MoE ({experts_per_tok}/{num_experts} uzman)"
    elif num_experts:
        label = f"MoE ({num_experts} uzman)"
    elif nxm:
        label = f"MoE ({nxm.group(0).upper()})"
    else:
        label = "MoE (Uzman Karışımı)"
    return {
        "is_moe": True,
        "moe_label": label,
        "arch_label": label,
        "active_params_b": active_b,
    }


def analyze_model_profile(
    model_id: str,
    params: float | None = None,
    cfg: dict | None = None,
    catalog_note: str | None = None,
    moe_info: dict | None = None,
) -> dict:
    """Sadece MoE değil, tüm modeller (Dense, Coder, Reasoning, Instruct) için mimari, yetenek ve Türkçe açıklama üretir."""
    cfg = cfg or {}
    low = (model_id or "").lower()
    moe_info = moe_info or detect_moe(model_id, cfg)
    is_moe = bool(moe_info.get("is_moe"))
    arch_label = moe_info.get("arch_label") or ("MoE (Uzman Karışımı)" if is_moe else "Yoğun (Dense)")

    is_coder = any(k in low for k in ("coder", "codellama", "starcoder", "codestral", "codeqwen", "deepseek-coder", "devstral"))
    is_reasoning = any(k in low for k in ("deepseek-r1", "qwq", "qwen3", "reasoning", "-r1", "think", "marco-o1", "openthinker"))
    has_tools = any(
        k in low
        for k in ("qwen2.5", "qwen3", "llama-3", "mistral", "mixtral", "phi-4", "Hermes", "hermes", "function", "instruct", "coder")
    ) and not ("deepseek-r1-distill" in low)

    capabilities: list[str] = []
    if is_coder:
        capabilities.append("Kodlama")
    if has_tools:
        capabilities.append("Ajan / Araç")
    if is_reasoning:
        capabilities.append("Düşünme (<think>)")
    if not capabilities:
        capabilities.append("Genel Sohbet")

    # Önerilen sıcaklık (Temp)
    if is_reasoning and not is_coder:
        rec_temp = 0.6
        temp_label = "Temp 0.6 (Akıl Yürütme)"
    elif is_coder or has_tools:
        rec_temp = 0.2
        temp_label = "Temp 0.2 (Kodlama/Ajan)"
    else:
        rec_temp = 0.4
        temp_label = "Temp 0.4 (Dengeli)"

    # Eğer katalogda özel bir not varsa onu da koru ama mimari bilgisini de ekle; yoksa dinamik Türkçe açıklama üret
    params_b = round(params / 1e9, 1) if params else None
    size_desc = f"{params_b:g}B parametreli " if params_b else ""

    if catalog_note:
        description = catalog_note
    else:
        if is_moe:
            act = f" (her token için yalnız ~{moe_info['active_params_b']:g}B aktif)" if moe_info.get("active_params_b") else ""
            arch_sent = f"Uzman Karışımı (MoE) mimarili {size_desc}model{act}."
        else:
            arch_sent = f"Yoğun (Dense) mimarili {size_desc}model (tüm parametreler aktif)."

        if is_coder and is_reasoning:
            role_sent = "Adım adım düşünme (<think>), yazılım geliştirme, hata ayıklama ve ajan araçlarını kullanma görevlerinde üst düzey başarı sunar."
        elif is_coder:
            if params_b and params_b <= 2.5:
                role_sent = "Çok düşük gecikmeyle anlık kod tamamlama, hızlı sorular, dosya okuma/düzenleme ve hafif ajan görevleri için idealdir."
            elif params_b and params_b <= 9.5:
                role_sent = "Kod yazma, refaktör, hata ayıklama ve ajan modunda dosya/terminal araçlarını yüksek doğrulukla kullanmak için dengeli ana modeldir."
            else:
                role_sent = "Karmaşık yazılım mimarisi, çoklu dosya düzenleme ve ileri seviye ajan görevleri için yüksek kapasiteli kodlama modelidir."
        elif is_reasoning:
            role_sent = "Karmaşık algoritma, matematik ve mantık problemlerini <think> bloğu içinde adım adım analiz ederek çözer."
        elif has_tools:
            role_sent = "Hem Türkçe/çok dilli sohbet hem de kodlama ve ajan modunda dosya/araç çağırma görevleri için çok yönlü modeldir."
        else:
            role_sent = "Genel amaçlı metin üretimi, özetleme ve soru-cevap görevleri için uygundur."

        description = f"{arch_sent} {role_sent}"

    return {
        "is_moe": is_moe,
        "moe_label": moe_info.get("moe_label"),
        "arch_label": arch_label,
        "capabilities": capabilities,
        "recommended_temp": rec_temp,
        "temp_label": temp_label,
        "description": description,
    }


def estimate_vram(params: float | None, quantization: str, context_len: int = 8192,
                  gguf_bytes: int | None = None) -> float | None:
    """Tahmini bellek ihtiyacı (bayt). params: parametre sayısı."""
    if gguf_bytes and gguf_bytes > 0:
        est_params = params or (gguf_bytes / 0.58)
        overhead = 0.45 * GB + (est_params / 1e9) * 0.03 * GB * (context_len / 8192)
        return float(gguf_bytes + overhead)
    if not params:
        return None
    per_param = {"4bit": 0.56, "8bit": 1.05, "none": 2.0}.get(quantization, 2.0)
    weights = params * per_param
    overhead = 0.6 * GB + (params / 1e9) * 0.05 * GB * (context_len / 8192)
    return weights + overhead


def fit_label(need: float | None, vram_total: int, allow_hybrid: bool = False) -> str:
    if not need:
        return "bilinmiyor"
    if not vram_total:
        ram_total = ram_info().get("ram_total", 0)
        return "CPU+RAM" if (allow_hybrid and ram_total and need <= ram_total * 0.78) else "bilinmiyor"
    if need <= vram_total * 0.85:
        return "uygun"
    if need <= vram_total * 1.05:
        return "zor"
    if allow_hybrid:
        ram_total = ram_info().get("ram_total", 0)
        hybrid_budget = (vram_total * 0.85) + (ram_total * 0.78)
        if need <= hybrid_budget:
            return "hibrit (GPU+RAM)"
    return "uygun değil"


def recommend_for_hardware(
    params: float | None,
    vram_total: int,
    ram_total: int | None = None,
    is_gguf: bool = False,
    gguf_bytes: int | None = None,
    pre_quantized: bool = False,
    moe_info: dict | None = None,
    model_id: str = "",
    cfg: dict | None = None,
    catalog_note: str | None = None,
) -> dict:
    """Herhangi bir sistemdeki mevcut GPU VRAM ve Sistem RAM miktarına göre (Dense ve MoE tüm modeller için)
    en uygun hassasiyet, bağlam uzunluğu, sıcaklık, çalışma modu ve model açıklamasını hesaplar."""
    if ram_total is None:
        ram_total = ram_info().get("ram_total", 16 * GB)
    profile = analyze_model_profile(model_id, params=params, cfg=cfg, catalog_note=catalog_note, moe_info=moe_info)
    is_moe = profile["is_moe"]
    arch_label = profile["arch_label"]
    temp_label = profile["temp_label"]

    if not params and not gguf_bytes:
        return {
            **profile,
            "recommended_quant": "4bit",
            "recommended_ctx": 8192,
            "execution_mode": "Otomatik",
            "summary": f"Mimari: {arch_label} · Önerilen: 4-bit · 8K Bağlam · {temp_label}",
        }

    need_4bit = estimate_vram(params, "4bit", 8192, gguf_bytes=gguf_bytes if is_gguf else None) or 0
    need_8bit = estimate_vram(params, "8bit", 8192, gguf_bytes=gguf_bytes if is_gguf else None) or 0
    need_fp16 = estimate_vram(params, "none", 8192, gguf_bytes=gguf_bytes if is_gguf else None) or 0

    # CPU-only sistem
    if not vram_total:
        if need_4bit <= ram_total * 0.75:
            return {
                **profile,
                "recommended_quant": "4bit",
                "recommended_ctx": 4096,
                "execution_mode": "CPU + RAM",
                "summary": f"Mimari: {arch_label} · Önerilen: CPU Modu · 4K Bağlam · {temp_label}",
            }
        return {
            **profile,
            "recommended_quant": "4bit",
            "recommended_ctx": 4096,
            "execution_mode": "Bellek Sınırda",
            "summary": f"Mimari: {arch_label} · Sistem RAM sınırını aşıyor",
        }

    # 1) Tam hassasiyet (bf16/fp16) GPU'ya rahat sığıyorsa (ör. 24 GB VRAM'de 7B model veya 8 GB VRAM'de 1.5B model)
    if not is_gguf and not pre_quantized and need_fp16 <= vram_total * 0.72:
        ctx = 32768 if (vram_total - need_fp16) >= 4 * GB else 16384
        ctx_str = f"{ctx // 1024}K"
        return {
            **profile,
            "recommended_quant": "none",
            "recommended_ctx": ctx,
            "execution_mode": "Tam GPU (bf16)",
            "summary": f"Mimari: {arch_label} · Önerilen: Tam Hassasiyet (bf16) veya 4-bit · {ctx_str} Bağlam · {temp_label} · Tam GPU",
        }

    # 2) 8-bit GPU'ya rahat sığıyorsa
    if not is_gguf and not pre_quantized and need_8bit <= vram_total * 0.78:
        ctx = 16384 if (vram_total - need_8bit) >= 2.5 * GB else 8192
        ctx_str = f"{ctx // 1024}K"
        return {
            **profile,
            "recommended_quant": "8bit",
            "recommended_ctx": ctx,
            "execution_mode": "Tam GPU",
            "summary": f"Mimari: {arch_label} · Önerilen: 8-bit (veya hızlı 4-bit) · {ctx_str} Bağlam · {temp_label} · Tam GPU",
        }

    # 3) 4-bit (veya GGUF) doğrudan GPU'ya sığıyorsa
    if need_4bit <= vram_total * 0.88:
        headroom = vram_total - need_4bit
        ctx = 16384 if headroom >= 2.2 * GB else 8192
        ctx_str = f"{ctx // 1024}K"
        q_label = "GGUF" if is_gguf else ("Önceden Quantize" if pre_quantized else "4-bit NF4")
        return {
            **profile,
            "recommended_quant": "4bit",
            "recommended_ctx": ctx,
            "execution_mode": "Tam GPU",
            "summary": f"Mimari: {arch_label} · Önerilen: {q_label} · {ctx_str} Bağlam · {temp_label} · Tam GPU",
        }

    # 4) Sınırda GPU (88% - 105% VRAM)
    if need_4bit <= vram_total * 1.05:
        q_label = "GGUF" if is_gguf else "4-bit NF4"
        return {
            **profile,
            "recommended_quant": "4bit",
            "recommended_ctx": 4096,
            "execution_mode": "Sınırda GPU",
            "summary": f"Mimari: {arch_label} · Önerilen: {q_label} · 4K Bağlam · {temp_label} (VRAM sınırda)",
        }

    # 5) GPU VRAM'i aşıyor ama GPU VRAM + Sistem RAM (Hibrit CPU Offload) bütçesine sığıyorsa
    hybrid_budget = (vram_total * 0.85) + (ram_total * 0.78)
    if need_4bit <= hybrid_budget:
        q_label = "GGUF Hibrit" if is_gguf else "4-bit Hibrit"
        speed_hint = " · MoE sayesinde yüksek hız" if is_moe else ""
        ctx = 8192 if (hybrid_budget - need_4bit) >= 3 * GB else 4096
        ctx_str = f"{ctx // 1024}K"
        return {
            **profile,
            "recommended_quant": "4bit",
            "recommended_ctx": ctx,
            "execution_mode": "Hibrit (GPU + RAM)",
            "summary": f"Mimari: {arch_label} · Önerilen: {q_label} (GPU+RAM Offload) · {ctx_str} Bağlam · {temp_label}{speed_hint}",
        }

    return {
        **profile,
        "recommended_quant": "4bit",
        "recommended_ctx": 4096,
        "execution_mode": "Bellek Yetersiz",
        "summary": f"Mimari: {arch_label} · Bu sistemin VRAM + RAM kapasitesini aşıyor",
    }


def disk_free(path: str) -> int:
    import shutil
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(str(p)).free


def dir_size(path: Path) -> int:
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total
