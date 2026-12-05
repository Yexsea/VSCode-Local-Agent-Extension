# Yerel Ajan

Antigravity IDE (ve VS Code) için yerel yapay zeka kod ajanı. Modeller **ekran kartınızda (NVIDIA CUDA)**, eklentinin kendi Python motoruyla çalışır: Safetensors modeller için `transformers` + `PyTorch` + `bitsandbytes`, GGUF modeller için `llama-cpp-python`. Ollama ya da LM Studio gibi ayrı bir uygulama **gerekmez**; hiçbir kod ya da sohbet buluta gönderilmez.

- Claude Code / Codex / Antigravity Agent benzeri sohbet paneli (sağ yan çubukta)
- **Ajan modu:** dosya okur/yazar/düzenler, arama yapar, komut çalıştırır, editör hatalarını okur
- Her yazma işleminden önce **diff önizleme + onay**; araç başına ve tur başına **Geri Al** (checkpoint)
- **Hugging Face** üzerinden arama ve indirme (gated modeller için token, SHA256 doğrulama), **doğrudan link** ile indirme (devam ettirme, SHA256, .zip)
- **GGUF** desteği ve VRAM'e sığmayan modeller için **hibrit GPU + RAM** çalışma
- VRAM tahmini ile "uygun / zor / hibrit / uygun değil" etiketleri, 4bit/8bit quantization, hız testi
- `@dosya`, `@seçim`, `@problems` bağlamı, `/explain /fix /test /doc /clear /model /indir` komutları

## Kurulum

1. `.vsix` dosyasını kurun: Extensions paneli → `...` → **Install from VSIX...** ya da
   ```
   antigravity-ide --install-extension yerel-ajan-<sürüm>.vsix
   ```
2. İlk açılışta eklenti Python ortamını kurmayı önerir (**Şimdi Kur**):
   - `%USERPROFILE%\.yerel-ajan\venv` altında venv oluşturur (Anaconda / python.org Python 3.10–3.13; yoksa winget ile 3.12 kurmayı dener)
   - Sürücünüze göre PyTorch CUDA (cu128/cu124/cu121/cu118), `python/requirements.txt` ve `llama-cpp-python` kurar (~3–4 GB)
3. Sağ çubuktaki **Yerel Ajan** ikonuna tıklayın → önerilen bir modeli **İndir** → **Yükle**.

Durum çubuğunda `Qwen2.5-Coder-7B-Instruct · RTX 4060 · hazır` gibi bir yazı görünür.

## Model önerileri (8 GB VRAM)

| Model | Bellek | Not |
|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct | ~1.5 GB (4bit) | Hızlı test; ajan/araç kullanımında zayıf |
| Qwen3-4B-Instruct-2507 | ~3 GB (4bit) | Ajan modu için iyi denge |
| Qwen2.5-Coder-7B-Instruct | ~5 GB (4bit) | Kod için ana öneri |
| Qwen2.5-Coder-14B-Instruct-GGUF (Q4_K_M) | ~9 GB, hibrit | VRAM + RAM paylaşımlı, daha yavaş ama daha yetenekli |

Desteklenen biçimler: `transformers` uyumlu **Safetensors** depolar ve **GGUF**. Desteklenmeyenler: MLX, EXL2, ONNX, OpenVINO, AWQ, GPTQ (aramada "Uyumsuz" olarak işaretlenir).

## Modlar

- **Sor:** yalnızca sohbet; açık dosya ve eklenen bağlam modele gönderilir.
- **Düzenle:** dosyaları okuyabilir, yalnızca açık dosyayı değiştirebilir; komut çalıştıramaz.
- **Ajan:** tüm araçlar (`list_dir`, `get_symbols`, `read_file`, `search`, `write_file`, `edit_file`, `run_command`, `get_diagnostics`).
- `.yerel-ajan.md`: Çalışma klasörü köküne bu dosyayı ekleyerek projeye özel kurallar tanımlayabilirsiniz.

## Ayarlar (`yerelAjan.*`)

| Ayar | Varsayılan | Açıklama |
|---|---|---|
| `quantization` | `4bit` | `none` / `8bit` / `4bit` (Safetensors modeller) |
| `dtype` | `auto` | Hesaplama veri tipi |
| `contextLength` | `8192` | Bağlam penceresi (token); GGUF'ta değişince model yeniden yüklenir |
| `maxNewTokens` | `2048` | Yanıt başına en fazla token |
| `temperature` | `0.2` | Örnekleme sıcaklığı |
| `enableThinking` | `true` | Qwen3 vb. modellerde `<think>` adım adım düşünme modu (kapalıyken hızlı yanıt) |
| `maxAgentSteps` | `25` | Tur başına en fazla araç adımı |
| `startBackendOnStartup` | `false` | Motoru editör açılışında başlat (kapalıyken ilk kullanımda başlar) |
| `autoLoadModel` | `false` | Motor başlayınca varsayılan modeli yükle |
| `idleUnloadMinutes` | `20` | Kullanılmayınca modeli boşalt **ve motoru kapat** (0 = kapalı) |
| `autoApproveReads` / `Writes` / `Commands` | `true` / `false` / `false` | Araçları onaysız çalıştır |
| `commandTimeoutSeconds` | `120` | `run_command` zaman aşımı |
| `modelsDir`, `pythonPath`, `backendPort`, `hfEndpoint` | boş / `0` | Klasörler, Python yolu, port, HF aynası |
| `trustRemoteCode` | `false` | Model deposundaki Python kodunu çalıştır (**güvenlik riski**) |

Hugging Face token: Komut paleti → **Yerel Ajan: Hugging Face Token Ayarla** (SecretStorage'da saklanır).

## Güvenlik

- Backend yalnızca `127.0.0.1`'e bağlanır; her istek rastgele oturum token'ı ile doğrulanır. Token sürece ortam değişkeniyle verilir (komut satırında görünmez).
- `trust_remote_code` varsayılan kapalı; yalnızca `.safetensors` / `.gguf` ağırlıklar yüklenir.
- Araçlar çalışma klasörü dışına çıkamaz. Yazma ve komutlar varsayılan olarak onay ister; tehlikeli komutlar (`rm -rf`, `del /s`, `format`, `git reset --hard`, `curl | sh`...) otomatik onay açık olsa bile **her zaman** onay ister.
- Python yolu, model klasörü, HF adresi, `trustRemoteCode` ve otomatik yazma/komut onayı yalnızca **kullanıcı ayarlarından** okunur: açtığınız bir deponun `.vscode/settings.json` dosyası bunları değiştiremez.
- Model çıktısı güvenilmez içerik olarak işlenir (HTML temizleme + katı CSP).

> Ajan komutları sizin kullanıcı yetkilerinizle, korumalı alan (sandbox) olmadan çalışır. Onay kartındaki komutu okuyun; tanımadığınız depolarda otomatik onayı açmayın.

## Kaynak kullanımı

Eklenti kullanılmadığı sürece hiçbir süreç başlatmaz: editörü açmak RAM, GPU ya da işlemci harcamaz (durum çubuğunda **uykuda** yazar). Yerel motor ilk mesajınızda ya da bir model işleminde başlar (ilk açılış 10–30 sn); `idleUnloadMinutes` kadar kullanılmayınca model bellekten boşaltılır ve motor yeniden kapatılır.

## Performans ipuçları

- Dizüstü bilgisayarlarda **eko / pil tasarrufu modu GPU'yu kısar** (token/s birkaç kat düşer). Prize takılı ve performans modunda kullanın.
- 4bit en az VRAM'i kullanır. Küçük modeller (≤3B) VRAM'e sığıyorsa `quantization: none` daha kaliteli sonuç verebilir.
- Paylaşımlı motor: Birden çok editör penceresi açıksa aynı model klasörünü kullanan pencereler tek Python motorunu ve yüklü modeli paylaşır (VRAM ikiye bölünmez). İstediğiniz an sohbet alt çubuğundaki **Kapat** düğmesiyle motoru tamamen uyutabilirsiniz.

## Geliştirme

```
npm install
npm run build        # dist/ + media/dist/
npm run check        # typecheck + build + TS testleri + Python testleri
F5                   # Extension Development Host
npm run package      # yerel-ajan-<sürüm>.vsix
```

Yapı: `src/` (TypeScript eklenti: backend yöneticisi, ajan döngüsü, araçlar, webview'ler), `python/` (FastAPI sunucusu, `engine/` yükleme+üretim, `download/` HF+URL, `registry/`), `test/` (TS birim testleri), `python/tests/` (pytest).

Mimari, protokoller, bilinen eksikler ve katkı kuralları kaynak klasöründeki `proje.md` dosyasındadır; sürüm notları `CHANGELOG.md` içindedir.
