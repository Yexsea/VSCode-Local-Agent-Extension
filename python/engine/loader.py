"""Model yükleme: Tamamen saf Python tabanlı motor (Transformers + PyTorch + accelerate Hibrit GPU+RAM Offload + GGUF).
Herhangi bir ekran kartında (veya CPU'da) mevcut VRAM ve Sistem RAM miktarını dinamik ölçerek çalışır."""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import memory
from .gguf_runner import PythonLlamaCppModel, find_primary_gguf, guess_gguf_quant, has_llama_cpp_python

log = logging.getLogger("yerel-ajan.loader")


@dataclass
class LoadedModel:
    model_id: str
    path: str
    model: object
    tokenizer: object
    quantization: str
    dtype: str
    device: str
    load_seconds: float
    vram_after_load: int
    extra: dict = field(default_factory=dict)


class ModelHolder:
    """Aynı anda tek model yüklü tutar (Saf Python Transformers / PyTorch veya llama-cpp-python)."""

    def __init__(self):
        self.current: LoadedModel | None = None
        self.lock = threading.RLock()
        self.loading: str | None = None

    def unload(self) -> None:
        with self.lock:
            if self.current is not None:
                log.info("Model boşaltılıyor: %s", self.current.model_id)
                py_gguf: PythonLlamaCppModel | None = self.current.extra.get("py_gguf")
                if py_gguf is not None:
                    py_gguf.close()
                self.current.model = None
                self.current.tokenizer = None
                self.current = None
            offload_dir = Path(tempfile.gettempdir()) / "yerel-ajan-offload"
            if offload_dir.exists():
                shutil.rmtree(offload_dir, ignore_errors=True)
            memory.free_memory()

    def load(self, model_id: str, path: Path, quantization: str = "4bit", dtype: str = "auto",
             trust_remote_code: bool = False, context_length: int = 8192) -> LoadedModel:
        with self.lock:
            self.unload()
            self.loading = model_id
            try:
                gguf_file = find_primary_gguf(path)
                if gguf_file is not None and has_llama_cpp_python():
                    return self._load_python_llama_cpp(model_id, path, gguf_file, context_length)
                return self._load_transformers(model_id, path, quantization, dtype, trust_remote_code, gguf_file)
            except Exception:
                self.unload()
                raise
            finally:
                self.loading = None

    def _load_python_llama_cpp(self, model_id: str, path: Path, gguf_file: Path, context_length: int) -> LoadedModel:
        t0 = time.time()
        runner = PythonLlamaCppModel(gguf_file, context_len=context_length)
        dt = time.time() - t0
        vram_after = int(memory.gpu_info().get("vram_used") or 0)
        log.info("Python GGUF Yüklendi: %s (%s) %.1f sn, VRAM %.2f GB",
                 model_id, runner.quant_label, dt, vram_after / memory.GB)
        self.current = LoadedModel(
            model_id=model_id,
            path=str(path),
            model=runner,
            tokenizer=None,
            quantization=runner.quant_label,
            dtype="gguf",
            device=runner.device_used,
            load_seconds=dt,
            vram_after_load=vram_after,
            extra={"engine": "py_gguf", "py_gguf": runner, "gguf_file": str(gguf_file)},
        )
        return self.current

    def _load_transformers(self, model_id: str, path: Path, quantization: str, dtype: str,
                           trust_remote_code: bool, gguf_file: Path | None = None) -> LoadedModel:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        cuda = torch.cuda.is_available()
        if not cuda:
            torch_dtype = torch.float32
        elif dtype == "auto":
            torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                           "float32": torch.float32}.get(dtype, torch.float16)

        model_dir = path.parent if path.is_file() else path
        cfg_data: dict = {}
        cfg_file = model_dir / "config.json"
        if cfg_file.exists():
            try:
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        pre_quant = cfg_data.get("quantization_config")

        kwargs: dict = {
            "trust_remote_code": trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        tok_kwargs: dict = {"trust_remote_code": trust_remote_code}

        if gguf_file is not None:
            kwargs["gguf_file"] = gguf_file.name
            tok_kwargs["gguf_file"] = gguf_file.name
            quantization = guess_gguf_quant(gguf_file.name)
        else:
            has_safetensors = any(model_dir.glob("*.safetensors"))
            if has_safetensors:
                kwargs["use_safetensors"] = True
            elif not trust_remote_code:
                raise RuntimeError(
                    "Bu modelde .safetensors veya .gguf dosyası yok (sadece .bin/pickle). Güvenlik nedeniyle "
                    "yüklenmiyor; ayarlardan 'trustRemoteCode' açarsanız yüklenebilir.")

        kwargs["dtype" if _transformers_ge("4.56") else "torch_dtype"] = torch_dtype

        hybrid_offload = False
        if cuda:
            kwargs["device_map"] = "auto"
            free_vram, total_vram = torch.cuda.mem_get_info(0)
            params = memory.model_param_count(path)
            if gguf_file is not None:
                # transformers GGUF ağırlıklarını bellekte torch_dtype (bf16/fp16) olarak açar;
                # bu nedenle VRAM/hibrit bütçe hesabında bf16 ('none') boyutu baz alınır.
                est_need = memory.estimate_vram(params, "none")
            else:
                est_need = memory.estimate_vram(params, quantization if not pre_quant else "4bit")

            # Herhangi bir ekran kartında model ağırlıkları mevcut VRAM'in %82'sini aşıyorsa
            # Python accelerate Hibrit GPU + Sistem RAM (CPU Offload) modunu otomatik devreye al
            if est_need and est_need > total_vram * 0.82:
                hybrid_offload = True
                reserve_vram = max(int(0.9 * memory.GB), int(total_vram * 0.16))
                gpu_budget_gib = max(1.5, (total_vram - reserve_vram) / memory.GB)
                ram_stats = memory.ram_info()
                ram_total = ram_stats.get("ram_total", 16 * memory.GB)
                ram_avail = ram_stats.get("ram_available", int(ram_total * 0.6))
                cpu_budget_gib = max(2.0, min(ram_total * 0.72, ram_avail * 0.85) / memory.GB)
                kwargs["max_memory"] = {0: f"{gpu_budget_gib:.1f}GiB", "cpu": f"{cpu_budget_gib:.1f}GiB"}
                offload_dir = Path(tempfile.gettempdir()) / "yerel-ajan-offload"
                shutil.rmtree(offload_dir, ignore_errors=True)
                offload_dir.mkdir(parents=True, exist_ok=True)
                kwargs["offload_folder"] = str(offload_dir)
                kwargs["offload_buffers"] = True
                log.info("Hibrit GPU+RAM modu aktif: GPU bütçesi %.1f GiB, Sistem RAM bütçesi %.1f GiB (boş %.1f GiB)",
                         gpu_budget_gib, cpu_budget_gib, ram_avail / memory.GB)

            if gguf_file is not None:
                # GGUF ağırlıkları zaten kuantize edilmiştir; üzerine ek BitsAndBytesConfig vermek transformers 5.x'te
                # çifte kuantalama / geçici RAM patlaması yaratabildiği için doğrudan torch_dtype ile yüklenir.
                log.info("GGUF modeli saf Python (transformers + gguf) ile yükleniyor: %s", gguf_file.name)
            elif pre_quant:
                q_method = pre_quant.get("quant_method") if isinstance(pre_quant, dict) else None
                quantization = str(q_method or "pre-quantized")
                log.info("Model zaten quantize edilmiş (%s); ek BitsAndBytesConfig uygulanmıyor.", quantization)
            elif quantization in ("4bit", "8bit"):
                from transformers import BitsAndBytesConfig
                if quantization == "4bit":
                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch_dtype,
                        llm_int8_enable_fp32_cpu_offload=True,
                    )
                else:
                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_8bit=True,
                        llm_int8_enable_fp32_cpu_offload=True,
                    )
        else:
            if gguf_file is None:
                quantization = "none"
            log.warning("CUDA yok, model CPU'da çalışacak (yavaş).")

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), **tok_kwargs)
        try:
            model = AutoModelForCausalLM.from_pretrained(str(model_dir), attn_implementation="sdpa", **kwargs)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(str(model_dir), **kwargs)
        model.eval()
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        dt = time.time() - t0
        vram = torch.cuda.memory_allocated(0) if cuda else 0
        dev_map = getattr(model, "hf_device_map", None) or {}
        has_cpu_layers = any(v in ("cpu", "disk") for v in dev_map.values()) if isinstance(dev_map, dict) else False
        device_label = "cuda+cpu (hibrit)" if (cuda and (hybrid_offload or has_cpu_layers)) else ("cuda" if cuda else "cpu")

        log.info("Yüklendi: %s (%s, %s, %s) %.1f sn, VRAM %.2f GB", model_id, quantization,
                 str(torch_dtype).replace("torch.", ""), device_label, dt, vram / memory.GB)
        self.current = LoadedModel(
            model_id=model_id, path=str(path), model=model, tokenizer=tokenizer,
            quantization=quantization, dtype=str(torch_dtype).replace("torch.", ""),
            device=device_label, load_seconds=dt, vram_after_load=vram,
            extra={
                "engine": "transformers",
                "max_position_embeddings": getattr(model.config, "max_position_embeddings", None),
                "hybrid": has_cpu_layers,
            },
        )
        return self.current


def _transformers_ge(v: str) -> bool:
    import transformers
    from packaging.version import Version
    try:
        return Version(transformers.__version__) >= Version(v)
    except Exception:
        return False
