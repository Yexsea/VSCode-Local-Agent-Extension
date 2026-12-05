"""İndirilmiş modelleri tarama (Safetensors, GGUF, Hugging Face Önbelleği, Harici Disk Bağlantıları)
ve mevcut ekran kartına göre tüm modeller için dinamik açıklama ve ayar/uyumluluk önerileri."""
from __future__ import annotations

import json
import os
from pathlib import Path

from engine import memory

REGISTRY = Path(__file__).with_name("models.json")
LINKS_FILE = ".yerel-ajan-links.json"


def _catalog_notes() -> dict[str, str]:
    try:
        items = json.loads(REGISTRY.read_text(encoding="utf-8"))
        out = {}
        for m in items:
            mid = m.get("id", "")
            note = m.get("note")
            if mid and note:
                out[mid.lower()] = note
                out[mid.split(":")[0].lower()] = note
        return out
    except Exception:
        return {}


def _meta(d: Path) -> dict:
    if d.is_file():
        return {}
    f = d / ".yerel-ajan.json"
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _links_path(models_dir: Path) -> Path:
    return models_dir / LINKS_FILE


def _read_links(models_dir: Path) -> list[dict]:
    """Kayıtlı tüm bağlantılar (o an erişilemeyen, ör. takılı olmayan disktekiler dahil)."""
    f = _links_path(models_dir)
    if not f.exists():
        return []
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        return [x for x in data if isinstance(x, dict) and x.get("path")]
    except Exception:
        return []


def load_external_links(models_dir: Path) -> list[dict]:
    """Farklı disk/klasörlerden bağlanan ve şu anda erişilebilen modellerin listesi."""
    return [x for x in _read_links(models_dir) if Path(x["path"]).exists()]


def add_external_link(models_dir: Path, target_path: str, custom_id: str | None = None) -> dict:
    """Farklı bir sürücüdeki (ör. D:\\Modeller\\...) model klasörünü veya .gguf dosyasını kopyalamadan bağlar."""
    p = Path(target_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Seçilen yol bulunamadı: {target_path}")
    if p.is_file() and p.suffix.lower() != ".gguf":
        raise ValueError("Tek dosya olarak yalnızca .gguf uzantılı modeller bağlanabilir (veya model klasörü seçin).")
    if p.is_dir():
        has_weights = (
            any(p.glob("*.gguf"))
            or any(p.glob("*.safetensors"))
            or any(p.glob("pytorch_model*.bin"))
            or (p / "config.json").exists()
        )
        if not has_weights:
            raise ValueError("Seçilen klasörde .gguf, .safetensors veya config.json bulunamadı.")

    # Ham liste kullanılır: geçici olarak erişilemeyen (takılı olmayan disk) bağlantılar silinmesin
    links = _read_links(models_dir)
    model_id = custom_id or f"disk/{p.stem if p.is_file() else p.name}"
    links = [x for x in links if Path(x["path"]).resolve() != p and x.get("id") != model_id]
    entry = {"id": model_id, "path": str(p), "name": p.name}
    links.append(entry)
    models_dir.mkdir(parents=True, exist_ok=True)
    _links_path(models_dir).write_text(json.dumps(links, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def remove_external_link(models_dir: Path, model_id: str) -> bool:
    """Harici disk bağlantısını kaldırır (orijinal dosyaları silmez!)."""
    links = _read_links(models_dir)
    new_links =[x for x in links if x.get("id") != model_id]
    if len(new_links) == len(links):
        return False
    _links_path(models_dir).write_text(json.dumps(new_links, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def hf_hub_dir() -> Path:
    """Hugging Face önbellek kökü (HF_HUB_CACHE > HF_HOME/hub > ~/.cache/huggingface/hub)."""
    return Path(
        os.environ.get("HF_HUB_CACHE")
        or os.path.join(os.environ.get("HF_HOME") or os.path.join(Path.home(), ".cache", "huggingface"), "hub")
    )


def _hf_cache_dirs() -> list[tuple[str, Path]]:
    """~/.cache/huggingface/hub altındaki daha önce indirilmiş modelleri kopyalamadan keşfeder."""
    hub_dir = hf_hub_dir()
    if not hub_dir.exists():
        return []
    found: list[tuple[str, Path]] = []
    for repo_dir in sorted(hub_dir.glob("models--*")):
        snaps = repo_dir / "snapshots"
        if not snaps.exists():
            continue
        repo_id = repo_dir.name[len("models--"):].replace("--", "/")
        if "tiny-gpt2" in repo_id:
            continue
        snap_dirs = sorted([d for d in snaps.iterdir() if d.is_dir()], key=lambda x: x.stat().st_mtime, reverse=True)
        for sd in snap_dirs:
            if any(sd.glob("*.safetensors")) or any(sd.glob("*.gguf")):
                found.append((repo_id, sd))
                break
    return found


def _is_primary_gguf(p: Path) -> bool:
    """Yardımcı dosyaları (mmproj, imatrix, vocab) ve parçalı GGUF'ların 2+ parçalarını eler."""
    low = p.name.lower()
    if not low.endswith(".gguf"):
        return False
    if any(skip in low for skip in ("mmproj", "imatrix", "vocab")):
        return False
    import re
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", low)
    if m and int(m.group(1)) != 1:
        return False
    return True


def _gguf_group_files(primary: Path) -> list[Path]:
    """Parçalı GGUF ise (-00001-of-00003.gguf) tüm parçalarını, tek dosya ise kendisini döndürür."""
    import re
    m = re.search(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", primary.name, re.I)
    if not m:
        return [primary]
    prefix = m.group(1).lower()
    total_parts = m.group(2)
    pat = re.compile(rf"^{re.escape(prefix)}-\d{{5}}-of-{total_parts}\.gguf$", re.I)
    return sorted([f for f in primary.parent.glob("*.gguf") if pat.match(f.name)]) or [primary]


def model_id_for(d: Path, models_dir: Path) -> str:
    if d.is_file():
        try:
            return d.relative_to(models_dir).as_posix().replace("__", "/")
        except ValueError:
            return d.name
    meta = _meta(d)
    if meta.get("repo_id"):
        return meta["repo_id"]
    return d.relative_to(models_dir).as_posix().replace("__", "/")


def find_model_dirs(models_dir: Path) -> list[Path]:
    if not models_dir.exists():
        return []
    out: list[Path] = []
    # 1) Doğrudan models_dir kök klasörüne atılmış .gguf dosyaları (örn. D:\Yerel Yapay Zeka Modelleri\*.gguf)
    for g in sorted(models_dir.glob("*.gguf")):
        if g.is_file() and _is_primary_gguf(g):
            out.append(g)

    # 2) Alt klasörlerdeki modeller (Safetensors, PyTorch bin veya GGUF klasörleri)
    candidates = {
        p.parent
        for pat in ("*/config.json", "*/*/config.json", "*/.yerel-ajan.json", "*/*.gguf", "*/*/*.gguf")
        for p in models_dir.glob(pat)
        if p.parent != models_dir
    }
    for d in sorted(candidates):
        downloading = _meta(d).get("complete") is False
        has_st_or_bin = any(d.glob("*.safetensors")) or any(d.glob("pytorch_model*.bin")) or (d / "config.json").exists()
        primary_ggufs = [g for g in sorted(d.glob("*.gguf")) if _is_primary_gguf(g)]
        if downloading or has_st_or_bin:
            out.append(d)
        elif len(primary_ggufs) == 1 or (d / ".yerel-ajan.json").exists():
            if primary_ggufs or downloading:
                out.append(d)
        elif len(primary_ggufs) > 1:
            # Aynı alt klasöre birden fazla bağımsız .gguf atılmışsa her birini ayrı model olarak listele
            out.extend(primary_ggufs)
    return out


def resolve(models_dir: Path, model_id: str) -> Path | None:
    for d in find_model_dirs(models_dir):
        if model_id_for(d, models_dir) == model_id or d.name == model_id or (d.is_file() and d.stem == model_id):
            return d
    for link in load_external_links(models_dir):
        if link.get("id") == model_id or link.get("name") == model_id:
            return Path(link["path"])
    for hf_id, snap_dir in _hf_cache_dirs():
        if hf_id == model_id or f"hf-cache/{hf_id}" == model_id:
            return snap_dir
    p = Path(model_id)
    if p.is_absolute() and (p.is_file() or (p / "config.json").exists() or any(p.glob("*.gguf"))):
        return p
    return None


def _build_entry(model_id: str, name: str, d: Path, vram_total: int, context_len: int,
                 source_tag: str | None = None, notes_map: dict[str, str] | None = None) -> dict:
    import re
    meta = _meta(d)
    incomplete = (not d.is_file()) and (meta.get("complete") is False or any(d.rglob("*.part")))
    total = meta.get("total_bytes")
    if d.is_file() and d.suffix.lower() == ".gguf":
        gguf_files = _gguf_group_files(d)
        size = sum(f.stat().st_size for f in gguf_files)
    elif d.is_dir():
        gguf_files = [f for f in d.glob("*.gguf") if not any(s in f.name.lower() for s in ("mmproj", "imatrix", "vocab"))]
        size = memory.dir_size(d)
    else:
        gguf_files = []
        size = memory.dir_size(d)
    is_gguf = bool(gguf_files) or bool(meta.get("gguf"))
    gguf_bytes = sum(f.stat().st_size for f in gguf_files) if gguf_files else (total if is_gguf else None)

    # Dosya veya model adından parametre sayısı ipucu varsa (örn. Qwen3.5-9B, E4B, 0.6B, 8B) onu kullan, yoksa boyuttan tahmin et
    name_param_match = re.search(r"(?:^|[-_ ])(?:[eE])?(\d+(?:\.\d+)?)\s*[bB](?:$|[-_ .])", f"{model_id} {name}")
    name_params = int(float(name_param_match.group(1)) * 1e9) if name_param_match else None

    params = (
        meta.get("params_estimate")
        if (incomplete or is_gguf) and meta.get("params_estimate")
        else (name_params if (is_gguf and name_params) else (int(gguf_bytes / 0.58) if gguf_bytes else memory.model_param_count(d)))
    )
    cfg = {}
    if d.is_dir():
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    pre_quant = bool(cfg.get("quantization_config")) or is_gguf
    moe_info = memory.detect_moe(model_id, cfg)
    cat_note = (notes_map or {}).get(model_id.lower()) or (notes_map or {}).get(model_id.split(":")[0].lower())
    hw_rec = memory.recommend_for_hardware(
        params,
        vram_total,
        is_gguf=is_gguf,
        gguf_bytes=gguf_bytes if is_gguf else None,
        pre_quantized=pre_quant,
        moe_info=moe_info,
        model_id=model_id,
        cfg=cfg,
        catalog_note=cat_note,
    )
    est = {
        q: memory.estimate_vram(params, q, context_len, gguf_bytes=gguf_bytes if is_gguf else None)
        for q in ("4bit", "8bit", "none")
    }
    return {
        "id": model_id,
        "name": name,
        "path": str(d),
        "source_tag": source_tag,
        "size": size,
        "total_bytes": total,
        "progress": min(100.0, size / total * 100) if incomplete and total else None,
        "params": params,
        "architecture": "GGUF" if is_gguf else (cfg.get("architectures") or [None])[0],
        "model_type": "gguf" if is_gguf else cfg.get("model_type"),
        "pre_quantized": pre_quant,
        "gguf": is_gguf,
        "is_moe": hw_rec["is_moe"],
        "moe_label": hw_rec["moe_label"],
        "arch_label": hw_rec["arch_label"],
        "capabilities": hw_rec["capabilities"],
        "note": hw_rec["description"],
        "recommended_settings": hw_rec["summary"],
        "recommended_quant": hw_rec["recommended_quant"],
        "recommended_ctx": hw_rec["recommended_ctx"],
        "recommended_temp": hw_rec["recommended_temp"],
        "execution_mode": hw_rec["execution_mode"],
        "safetensors": d.is_dir() and any(d.glob("*.safetensors")),
        "quantizable": not pre_quant,
        "vram_estimate": est,
        "fit": {q: memory.fit_label(v, vram_total, allow_hybrid=True) for q, v in est.items()},
        "incomplete": incomplete,
    }


def list_local(models_dir: Path, vram_total: int, context_len: int = 8192) -> list[dict]:
    out = []
    seen_ids: set[str] = set()
    notes_map = _catalog_notes()

    for d in find_model_dirs(models_dir):
        mid = model_id_for(d, models_dir)
        seen_ids.add(mid)
        disp_name = d.stem if d.is_file() else d.name.split("__")[-1]
        out.append(_build_entry(mid, disp_name, d, vram_total, context_len, source_tag=None, notes_map=notes_map))

    for link in load_external_links(models_dir):
        mid = link["id"]
        if mid in seen_ids:
            continue
        p = Path(link["path"])
        if p.exists():
            seen_ids.add(mid)
            out.append(_build_entry(mid, link.get("name") or p.name, p, vram_total, context_len, source_tag="harici disk", notes_map=notes_map))

    for hf_id, snap_dir in _hf_cache_dirs():
        if hf_id in seen_ids:
            continue
        seen_ids.add(hf_id)
        out.append(_build_entry(hf_id, hf_id.split("/")[-1], snap_dir, vram_total, context_len, source_tag="HF önbellek", notes_map=notes_map))

    return out


def recommended(models_dir: Path, vram_total: int, context_len: int = 8192) -> list[dict]:
    items = json.loads(REGISTRY.read_text(encoding="utf-8"))
    local = {m["id"] for m in list_local(models_dir, vram_total, context_len)}
    for m in items:
        params = m["params_b"] * 1e9
        is_gguf = bool(m.get("gguf")) or "gguf" in m["id"].lower()
        gguf_bytes = int(m["size_gb"] * memory.GB) if is_gguf else None
        moe_info = (
            {
                "is_moe": True,
                "moe_label": m.get("moe_label") or "MoE",
                "arch_label": m.get("moe_label") or "MoE (Uzman Karışımı)",
                "active_params_b": m.get("active_params_b"),
            }
            if m.get("moe")
            else memory.detect_moe(m["id"])
        )
        hw_rec = memory.recommend_for_hardware(
            params,
            vram_total,
            is_gguf=is_gguf,
            gguf_bytes=gguf_bytes,
            pre_quantized=is_gguf,
            moe_info=moe_info,
            model_id=m["id"],
            catalog_note=m.get("note"),
        )
        est = {
            q: memory.estimate_vram(params, q, context_len, gguf_bytes=gguf_bytes)
            for q in ("4bit", "8bit", "none")
        }
        m["is_moe"] = hw_rec["is_moe"]
        m["moe_label"] = hw_rec["moe_label"]
        m["arch_label"] = hw_rec["arch_label"]
        m["capabilities"] = hw_rec["capabilities"]
        m["note"] = hw_rec["description"]
        m["recommended_settings"] = hw_rec["summary"]
        m["recommended_quant"] = hw_rec["recommended_quant"]
        m["recommended_ctx"] = hw_rec["recommended_ctx"]
        m["recommended_temp"] = hw_rec["recommended_temp"]
        m["execution_mode"] = hw_rec["execution_mode"]
        m["vram_estimate"] = est
        m["fit"] = {q: memory.fit_label(v, vram_total, allow_hybrid=True) for q, v in est.items()}
        m["installed"] = m["id"] in local
    return items
