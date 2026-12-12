# Yerel Ajan — Local LLM Coding Agent for VS Code

**🌐 Dil / Language:** [🇹🇷 Türkçe](#-türkçe) · [🇬🇧 English](#-english)

[![CI](https://github.com/Yexsea/VSCode-Local-Agent-Extension/actions/workflows/ci.yml/badge.svg)](https://github.com/Yexsea/VSCode-Local-Agent-Extension/actions/workflows/ci.yml)
[![Open VSX Version](https://img.shields.io/open-vsx/v/yexsea/yerel-ajan?color=00e5ff&label=Open%20VSX)](https://open-vsx.org/extension/yexsea/yerel-ajan)
[![Open VSX Downloads](https://img.shields.io/open-vsx/dt/yexsea/yerel-ajan?color=7c4dff&label=Downloads)](https://open-vsx.org/extension/yexsea/yerel-ajan)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All%20Rights%20Reserved-red.svg)](LICENSE)

---

## 🇹🇷 Türkçe

VS Code (ve uyumlu editörler) için tamamen çevrimdışı çalışabilen yerel büyük dil modeli (LLM) kod ajanı. Modeller **doğrudan ekran kartınızda (NVIDIA CUDA)**, eklentinin kendi gömülü Python motoruyla çalışır: Safetensors modeller için `transformers` + `PyTorch` + `bitsandbytes`, GGUF modeller için `llama-cpp-python`. Ollama veya LM Studio gibi harici bir servis kurmanıza **gerek yoktur**; hiçbir kod veya sohbet verisi buluta gönderilmez.

- Editör sağ yan çubuğunda entegre sohbet ve otonom ajan paneli
- **Ajan modu:** çalışma klasöründeki dosyaları okur/yazar/düzenler, metin ve sembol araması yapar, terminal komutları çalıştırır, editör tanılama (diagnostics) hatalarını okur
- Her dosya yazma işleminden önce **diff önizleme + onay**; araç başına ve tur başına **Geri Al** (checkpoint) sistemi
- **Hugging Face** üzerinden doğrudan arama ve indirme (kısıtlı modeller için token desteği, SHA256 doğrulama) ve **doğrudan URL** ile indirme (kaldığı yerden devam ettirme, SHA256, `.zip` açma)
- **GGUF** desteği ve VRAM kapasitesini aşan modeller için **hibrit GPU + RAM** katman paylaştırma
- Otomatik VRAM tahmini ile *"uygun / zor / hibrit / uygun değil"* uyumluluk etiketleri, 4-bit / 8-bit niceleme (quantization) ve yerleşik hız testi (token/sn)
- `@dosya`, `@seçim`, `@problems` bağlam ekleme ve `/explain`, `/fix`, `/test`, `/doc`, `/clear`, `/model`, `/indir` hızlı komutları

### Kurulum

1. **Open VSX üzerinden** ([yexsea.yerel-ajan](https://open-vsx.org/extension/yexsea/yerel-ajan)) veya [Releases](https://github.com/Yexsea/VSCode-Local-Agent-Extension/releases) sayfasındaki `.vsix` paketini indirerek kurun:
   - Extensions paneli → `...` → **Install from VSIX...** ya da terminalden:
   ```bash
   code --install-extension yerel-ajan-0.1.7.vsix
   ```
2. İlk açılışta eklenti yerel Python ortamını otomatik hazırlamayı önerir (**Şimdi Kur**):
   - `%USERPROFILE%\.yerel-ajan\venv` altında izole sanal ortam oluşturur (Python 3.10–3.13; bulunamazsa `winget` ile 3.12 kurulumunu dener)
   - NVIDIA sürücü sürümünüze uygun PyTorch CUDA (`cu128`/`cu124`/`cu121`/`cu118`), `python/requirements.txt` ve `llama-cpp-python` paketlerini kurar (~3–4 GB)
3. Sağ çubuktaki **Yerel Ajan** ikonuna tıklayın → önerilen bir modeli **İndir** → **Yükle**.

Durum çubuğunda `Qwen2.5-Coder-7B-Instruct · RTX 4060 · hazır` biçiminde aktif model ve donanım bilgisi görünür.

### Model Önerileri (8 GB VRAM Örneği)

| Model | Bellek | Not |
| :--- | :--- | :--- |
| `Qwen2.5-Coder-1.5B-Instruct` | ~1.5 GB (4-bit) | Hızlı test; karmaşık araç kullanımında sınırlı |
| `Qwen3-4B-Instruct-2507` | ~3 GB (4-bit) | Ajan modu için hız ve yetenek dengesi |
| `Qwen2.5-Coder-7B-Instruct` | ~5 GB (4-bit) | Kodlama görevleri için ana öneri |
| `Qwen2.5-Coder-14B-Instruct-GGUF` (`Q4_K_M`) | ~9 GB (hibrit) | VRAM + sistem RAM paylaşımlı; daha yavaş ama daha yüksek muhakeme |

Desteklenen biçimler: `transformers` uyumlu **Safetensors** depoları ve **GGUF**. Desteklenmeyenler: MLX, EXL2, ONNX, OpenVINO, AWQ, GPTQ (arama arayüzünde *"Uyumsuz"* olarak işaretlenir).

### Çalışma Modları

- **Sor (`ask`):** Yalnızca sohbet; açık dosya ve seçilen bağlam modele salt-okunur iletilir.
- **Düzenle (`edit`):** Dosyaları okuyabilir, yalnızca aktif açık dosyada değişiklik önerebilir; kabuk komutu çalıştıramaz.
- **Ajan (`agent`):** Tüm araçlara erişir (`list_dir`, `get_symbols`, `read_file`, `search`, `write_file`, `edit_file`, `run_command`, `get_diagnostics`).
- `.yerel-ajan.md`: Çalışma klasörü köküne bu dosyayı ekleyerek projeye özel kurallar tanımlayabilirsiniz.

### Ayarlar (`yerelAjan.*`)

| Ayar | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `quantization` | `4bit` | `none` / `8bit` / `4bit` (Safetensors modeller) |
| `dtype` | `auto` | Hesaplama veri tipi |
| `contextLength` | `8192` | Bağlam penceresi (token); GGUF'ta değiştiğinde model yeniden yüklenir |
| `maxNewTokens` | `2048` | Yanıt başına üretilecek en fazla token |
| `temperature` | `0.2` | Örnekleme sıcaklığı |
| `enableThinking` | `true` | Destekleyen modellerde `<think>` adım adım düşünme modu |
| `maxAgentSteps` | `25` | Tur başına en fazla otonom araç adımı |
| `startBackendOnStartup` | `false` | Motoru editör açılışında başlat (kapalıyken ilk kullanımda uyanır) |
| `autoLoadModel` | `false` | Motor başladığında varsayılan modeli otomatik yükle |
| `idleUnloadMinutes` | `20` | Boşta kalınca modeli VRAM'den boşalt ve motoru kapat (`0` = kapalı) |
| `autoApproveReads` / `Writes` / `Commands` | `true` / `false` / `false` | Araçları kullanıcı onayı beklemeden çalıştır |
| `commandTimeoutSeconds` | `120` | `run_command` zaman aşımı (saniye) |
| `modelsDir`, `pythonPath`, `backendPort`, `hfEndpoint` | boş / `0` | Özel dizinler, Python yolu, port ve Hugging Face yansı adresi |
| `trustRemoteCode` | `false` | Model deposundaki özel Python koduna izin ver (**güvenlik riski**) |

Hugging Face erişim anahtarı: Komut Paleti → **Yerel Ajan: Hugging Face Token Ayarla** (işletim sistemi `SecretStorage` kasasında saklanır).

### Güvenlik Mimarisi

- Yerel arka uç yalnızca `127.0.0.1` adresine bağlanır ve her istek rastgele üretilen oturum anahtarı ile doğrulanır (anahtar komut satırı argümanı yerine ortam değişkeniyle aktarılır).
- `trust_remote_code` varsayılan olarak kapalıdır; yalnızca `.safetensors` ve `.gguf` ağırlıkları yüklenir.
- Dosya araçları çalışma klasörü dışına çıkamaz (`path traversal` koruması). Yazma ve komut çalıştırma işlemleri varsayılan olarak onay gerektirir; yıkıcı komutlar (`rm -rf`, `del /s`, `format`, `git reset --hard`, `curl | sh` vb.) otomatik onay açık olsa bile **her zaman** açık onay ister.
- Güvenlik kritik ayarlar (`pythonPath`, `modelsDir`, `trustRemoteCode`, otomatik onaylar) yalnızca **küresel kullanıcı ayarlarından** okunur; açılan yabancı bir deponun `.vscode/settings.json` dosyası bu ayarları ezemez.
- Model çıktıları güvenilmez içerik olarak işlenir (DOMPurify temizliği + katı Webview CSP).

### Kaynak Kullanımı ve Performans

- Eklenti kullanılmadığı sürece arka planda hiçbir süreç çalıştırmaz (durum çubuğunda **uykuda** yazar; `0 MB` VRAM/RAM tüketimi).
- Birden fazla editör penceresi açıksa aynı model dizinini kullanan pencereler tek Python motorunu ve yüklü modeli paylaşır; VRAM ikiye bölünmez.

### Geliştirme

```bash
npm install
npm run build        # dist/ + media/dist/
npm run check        # typecheck + build + TS birim testleri + Python testleri
npm run package      # yerel-ajan-<sürüm>.vsix
```

Sürüm geçmişi ve değişiklik notları [`CHANGELOG.md`](CHANGELOG.md) içindedir.

---

## 🇬🇧 English

A fully offline, local LLM coding agent extension for VS Code (and compatible editors). Models run **directly on your NVIDIA GPU (CUDA)** through the extension's built-in Python inference engine: `transformers` + `PyTorch` + `bitsandbytes` for Safetensors models, and `llama-cpp-python` for GGUF models. **No external server** (such as Ollama or LM Studio) is required, and zero code or chat data ever leaves your machine.

### Key Capabilities

- **Integrated Sidebar Studio:** Dedicated chat and autonomous agent panel docked in the secondary sidebar.
- **Autonomous Agent Mode:** Reads, writes, and edits workspace files, searches text and workspace symbols, executes shell commands, and inspects live compiler/linter diagnostics.
- **Diff Preview & Checkpoints:** Every file modification shows an interactive diff approval flow with per-tool and per-turn **Undo** checkpoints.
- **Built-in Model Manager:** Search and download models directly from **Hugging Face** (with `SecretStorage` token support for gated repos and SHA-256 verification) or direct URLs (resumable downloads, `.zip` extraction).
- **Hybrid GPU + CPU Offloading:** Run larger GGUF models across VRAM + system RAM with automatic hardware compatibility badges (*Optimal / Tight / Hybrid / Incompatible*), 4-bit/8-bit quantization, and a built-in throughput benchmark.
- **Rich Context & Slash Commands:** Attach context via `@file`, `@selection`, `@problems` and trigger workflows with `/explain`, `/fix`, `/test`, `/doc`, `/clear`, `/model`, `/indir`.

### Installation

1. Install from **[Open VSX](https://open-vsx.org/extension/yexsea/yerel-ajan)** or download the `.vsix` package from [Releases](https://github.com/Yexsea/VSCode-Local-Agent-Extension/releases):
   ```bash
   code --install-extension yerel-ajan-0.1.7.vsix
   ```
2. On first launch, click **Setup Now** to let the extension automatically provision an isolated Python virtual environment under `%USERPROFILE%\.yerel-ajan\venv` with the matching CUDA PyTorch wheel (`cu128`/`cu124`/`cu121`/`cu118`) and `llama-cpp-python`.
3. Open the **Yerel Ajan** sidebar, download a recommended model (e.g., `Qwen2.5-Coder-7B-Instruct`), and click **Load**.

*(Note: The extension's UI labels are currently in Turkish.)*

### Security & Resource Efficiency

- **Zero Idle Overhead:** Consumes zero RAM/VRAM until you send your first message, automatically unloading the model and shutting down the Python process after `idleUnloadMinutes`.
- **Shared Multi-Window Engine:** Multiple VS Code windows share a single loaded model instance in VRAM.
- **Hardened Local IPC & Workspace Sandbox:** Binds strictly to `127.0.0.1` with per-session token authentication, blocks workspace-settings privilege escalation, enforces workspace path boundaries, and requires explicit confirmation for destructive shell commands.

---

## Lisans / License

Copyright © 2026 Yakishi (Yexsea). **Tüm Hakları Saklıdır / All Rights Reserved.** Detaylar için [`LICENSE`](LICENSE) dosyasına bakınız.
