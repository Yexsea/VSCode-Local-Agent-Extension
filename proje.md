# Yerel Ajan — Proje Belgesi

> Bu dosya projenin tek kaynak belgesidir: ne olduğu, nasıl çalıştığı, nerede ne bulunduğu, neyin eksik olduğu ve
> üzerinde çalışacak kişi ya da yapay zeka ajanının uyması gereken kurallar burada yazar.
> **Kodda bir şeyi değiştirdiğinizde bu dosyanın ilgili bölümünü de güncelleyin** (bkz. [§11](#11-yapay-zeka-ajanları-için-yönergeler)).

| | |
|---|---|
| Sürüm | 0.1.7 (2026-12-08) |
| Tür | VS Code / Antigravity IDE eklentisi + gömülü Python backend |
| Diller | TypeScript (eklenti, webview), Python 3.10–3.13 (model motoru) |
| Hedef platform | Windows 10/11 + NVIDIA GPU (CUDA). Linux kısmen, CPU modu çok yavaş, macOS desteklenmez |
| Arayüz dili | Türkçe (sabit) |
| Lisans | MIT · yayıncı `yexsea` |
| Kaynak denetimi | **Yok** — klasör henüz bir git deposu değil (bkz. [§10](#10-bilinen-eksikler-ve-yol-haritası)) |

---

## 1. Proje nedir?

Yerel Ajan, büyük dil modellerini kullanıcının **kendi ekran kartında** çalıştıran bir kod ajanıdır. Ollama / LM Studio
gibi ayrı bir uygulamaya ihtiyaç duymaz: eklenti kendi Python sürecini başlatır, modeli `transformers` + `PyTorch`
(Safetensors) ya da `llama-cpp-python` (GGUF) ile yükler ve editördeki sohbet panelinden kullanılır. Hiçbir kod ya da
sohbet buluta gitmez; ağ yalnızca model indirmek için kullanılır.

Üç mod vardır:

| Mod | Araçlar | Amaç |
|---|---|---|
| **Sor** (`ask`) | yok | Yalnızca sohbet; eklenen bağlam modele metin olarak gider |
| **Düzenle** (`edit`) | okuma araçları + `write_file`/`edit_file` (yalnızca açık dosya) | Tek dosyada değişiklik |
| **Ajan** (`agent`) | 8 aracın tümü | Çok adımlı görev: sembolleri/dosyayı oku → düzenle → komut çalıştır → doğrula |

Araçlar: `list_dir`, `get_symbols`, `read_file`, `search`, `write_file`, `edit_file`, `run_command`, `get_diagnostics`
(tanımları [src/agent/prompts.ts](src/agent/prompts.ts) içindeki `TOOL_SPECS`). Çalışma klasöründe `.yerel-ajan.md` varsa sistem istemine proje kuralları olarak eklenir.

---

## 2. Mimari

```
┌──────────────────────────── VS Code / Antigravity ────────────────────────────┐
│                                                                               │
│  Webview (tarayıcı bağlamı)            Eklenti ana süreci (Node)              │
│  ┌──────────────────────┐  postMessage ┌───────────────────────────────────┐  │
│  │ chat.ts  (sohbet)    │◄────────────►│ ChatViewProvider                  │  │
│  │ manager.ts (modeller)│◄────────────►│ ModelManagerPanel                 │  │
│  └──────────────────────┘              │   │                               │  │
│                                        │   ├─ AgentLoop ── ToolExecutor ───┼──┼─► dosya sistemi, kabuk
│                                        │   │                └ DiffApplier  │  │   (onay + checkpoint)
│                                        │   ├─ ModelService                 │  │
│                                        │   └─ BackendManager ─ BackendClient  │
│                                        └───────────────┬───────────────────┘  │
└────────────────────────────────────────────────────────┼──────────────────────┘
                                 HTTP + SSE, 127.0.0.1:<rastgele port>
                                 başlık: x-yerel-token (oturum token'ı)
                                                         │
                              ┌──────────────────────────▼─────────────────────────┐
                              │ python/server.py (FastAPI + uvicorn, ayrı süreç)   │
                              │   engine/   loader · generate · gguf_runner ·      │
                              │             chat_template · memory                 │
                              │   download/ hf · url                               │
                              │   registry/ local_index · models.json              │
                              └──────────────────────────┬─────────────────────────┘
                                                         ▼
                                                  GPU (CUDA) / RAM
```

Temel tasarım kararları:

- **Ajan döngüsü eklentide (TypeScript), model motoru Python'da.** Araçlar VS Code API'siyle çalışır (diff, kaydetme,
  tanılamalar, geri alma); Python yalnızca "mesajlar → token akışı" işini yapar ve durum tutmaz (yüklü model ve KV
  önbelleği dışında).
- **Araç çağrıları metin protokolüdür.** Model `<tool_call>{"name":…,"arguments":…}</tool_call>` yazar; eklenti bunu
  ayrıştırır. Şablonu araç destekleyen modellerde (Qwen, Llama 3.1, Hermes) şemalar modelin eğitildiği biçimde
  prompt'a yerleştirilir (`native_tools`), desteklemeyenlerde sistem promptunda düz metin olarak verilir.
- **Tek model, tek üretim.** Backend aynı anda bir model tutar ve bir yanıt üretir (`Generator.busy` kilidi).
- **Motor tembel başlar ve boşta kapanır.** Eklenti etkinleşince hiçbir süreç açılmaz; Python süreci ilk gerçek
  kullanımda başlar, `idleUnloadMinutes` kadar kullanılmayınca kapatılır. Kullanıcı bu eklentiyi bir kez "her açılışta
  RAM yiyor" diye devre dışı bırakmıştır — açılışta iş yapan kod **eklemeyin**.
- **Paylaşımlı tek backend (`server.lock.json`).** İkinci bir editör penceresi açıldığında aynı `modelsDir` ve `pythonPath` ile çalışan bir motor varsa yeni süreç açmak yerine mevcut motora bağlanır (`/session/register`). Tüm bağlı pencereler kapanınca ya da kullanıcı **Motoru Kapat** dediğinde (`/shutdown`) motor sonlanır.
- **Çevrimdışı model önbelleği (`models-cache.json`).** Motor kapalıyken bile kurulu modeller önbellek + hafif disk taramasıyla arayüzde listelenir.

---

## 3. Dizin yapısı

```
yerel-ajan/
├── package.json            Eklenti manifesti: komutlar, görünümler, ayarlar, betikler
├── esbuild.mjs             3 paket üretir: dist/extension.js, media/dist/chat.js, media/dist/manager.js
├── tsconfig.json           Yalnızca tip denetimi (noEmit); derlemeyi esbuild yapar
├── proje.md                Bu dosya
├── README.md               Kullanıcıya dönük tanıtım (VSIX içinde gider)
├── CHANGELOG.md            Sürüm notları
├── src/
│   ├── extension.ts            activate(): nesneleri kurar, komutları ve durum çubuğunu kaydeder
│   ├── agent/
│   │   ├── AgentLoop.ts        Ajan döngüsü, parseToolCall, lenientJson, fitContext, extractShellCommand
│   │   ├── prompts.ts          TOOL_SPECS, toolsForMode, toolSchemas, systemPrompt
│   │   ├── tools.ts            ToolExecutor (7 araç), isDangerous, yol denetimi, replaceLinesLoose
│   │   └── DiffApplier.ts      Önerilen değişiklik sanal belgeleri, diff görünümü, uygulama, checkpoint/geri alma
│   ├── backend/
│   │   ├── BackendManager.ts   Python ortamı kurulumu (venv, torch, llama-cpp), süreç başlat/durdur/çökme
│   │   ├── BackendClient.ts    HTTP + SSE istemcisi ve tüm API tipleri
│   │   └── ModelService.ts     Model listesi, yükleme, indirme akışı, hız testi, hareketsizlikte boşaltma
│   ├── context/
│   │   ├── Mentions.ts         @dosya / @seçim / @problems önerileri ve bağlam metnine çevirme
│   │   └── SlashCommands.ts    /explain /fix /test /doc /clear /model /indir
│   ├── storage/History.ts      Sohbetler: globalStorage/history/<id>.json
│   ├── util/gpu.ts             nvidia-smi algılama, torch / llama-cpp wheel indeks seçimi, formatBytes
│   ├── views/
│   │   ├── ChatViewProvider.ts Sohbet webview'inin eklenti tarafı; tur yönetimi, onaylar, geçmiş
│   │   └── ModelManagerPanel.ts Model yöneticisi webview'inin eklenti tarafı
│   └── webview/                Tarayıcı bağlamında çalışır (vscode API'si YOK, yalnızca postMessage)
│       ├── common.ts           h() DOM yardımcısı, simgeler, güvenli Markdown (marked + DOMPurify + highlight.js)
│       ├── chat.ts             Sohbet arayüzü
│       └── manager.ts          Model yöneticisi arayüzü
├── media/                  webview.css, simgeler, dist/ (derlenmiş webview betikleri)
├── python/
│   ├── server.py               FastAPI uçları, kimlik doğrulama, indirme işleri
│   ├── requirements.txt        torch hariç bağımlılıklar (torch CUDA indeksiyle ayrı kurulur)
│   ├── engine/
│   │   ├── loader.py           ModelHolder: transformers ya da llama-cpp ile yükleme, hibrit offload bütçesi
│   │   ├── generate.py         Generator: akışlı üretim, stop dizileri, iptal, önek KV önbelleği
│   │   ├── gguf_runner.py      GGUF bulma, llama-cpp sarmalayıcı, katman/VRAM hesabı
│   │   ├── chat_template.py    Mesajları modelin şablonuna çevirme, rol katlama, ChatML yedeği
│   │   └── memory.py           GPU/RAM bilgisi, VRAM tahmini, uygunluk etiketi, donanım önerisi, MoE tespiti
│   ├── download/
│   │   ├── hf.py               HF arama, uyumluluk analizi, indirme planı, GGUF varyant seçimi
│   │   └── url.py              Devam ettirilebilir indirme, SHA256, zip açma, ad/yol temizleme
│   ├── registry/
│   │   ├── local_index.py      Yerel modelleri tarama (klasör, kök .gguf, HF önbelleği, harici bağlantılar)
│   │   └── models.json         Önerilen modeller kataloğu (elle bakımı yapılır)
│   └── tests/                  test_offline.py (ağsız), test_engine.py (tiny-gpt2 indirir)
├── test/                   agent.test.ts + vscode-stub.ts (node:test, esbuild ile paketlenir)
└── scripts/                run-tests.mjs, run-pytest.mjs
```

Üretilen / sürüme girmeyen: `dist/`, `media/dist/`, `out-test/`, `node_modules/`, `__pycache__/`, `*.vsix`.

Çalışma zamanında kullanıcı diskinde:

| Yol | İçerik |
|---|---|
| `%USERPROFILE%\.yerel-ajan\venv` | Eklentinin Python ortamı |
| `%USERPROFILE%\.yerel-ajan\models` (ya da `yerelAjan.modelsDir`) | Modeller; her klasörde `.yerel-ajan.json` üstverisi, kökte `.yerel-ajan-links.json` |
| `~/.cache/huggingface/hub` | Varsa buradaki modeller de kopyalanmadan listelenir |
| VS Code `globalStorage/yexsea.yerel-ajan/history/` | Sohbet geçmişi |
| VS Code SecretStorage `yerelAjan.hfToken` | Hugging Face token'ı |

---

## 4. Çalışma akışları

### 4.1 Başlangıç
1. `activate()` ([src/extension.ts](src/extension.ts)) — `onStartupFinished` ile her pencerede çalışır ama yalnızca
   nesneleri kurar, komutları ve durum çubuğunu ("uykuda") kaydeder. **Süreç başlatmaz.**
   (`yerelAjan.startBackendOnStartup` açıksa doğrudan 2. adıma geçer.)
2. İlk kullanımda dahili `yerelAjan.startBackend` komutu (`ensureStarted`) çalışır: sohbet turu
   (`ChatViewProvider.prepareTurn`), motor gerektiren webview mesajları, model komutları ve model yöneticisi bunu çağırır.
   `BackendManager.start()` → `checkEnvironment()` venv'de `torch, transformers, fastapi…` içe aktarmayı dener.
   Başarısızsa durum `needsSetup` olur ve kullanıcıya kurulum önerilir.
3. Boş port + 24 baytlık rastgele token üretilir; `python server.py --port … --models-dir … --parent-pid …`
   başlatılır. Token `YEREL_AJAN_TOKEN` ortam değişkeniyle verilir.
4. `/health` 90 sn içinde yanıt verene kadar yoklanır → durum `ready`. Sonra 5 sn'de bir sağlık yoklaması.
5. Süreç beklenmedik biçimde kapanırsa en çok 3 kez yeniden başlatılır. Eklenti süreci ölürse backend
   `watch_parent` ile kendini kapatır.
6. **Boşta kapanma:** `ModelService` hareketsizlik zamanlayıcısı süre dolunca modeli boşaltır ve `backend.stop()`
   çağırır (süren tur, yükleme, hız testi, indirme varken değil). Durum `stopped` olur; sonraki kullanım 2. adımdan başlar.

Durumlar: `stopped → starting → ready`, yan dallar `needsSetup → settingUp`, `error`.

### 4.2 Kurulum (`BackendManager.setup`)
Python 3.10–3.13 arar (yoksa Windows'ta winget ile 3.12 kurmayı dener) → venv → `pip` güncelle → sürücü sürümüne göre
PyTorch (`cu128` ≥570, `cu124` ≥550, `cu121` ≥530, yoksa `cu118`; GPU yoksa `cpu`) → `requirements.txt` →
`llama-cpp-python` hazır tekerleği (derleyici gerekmez; bulunamazsa GGUF için transformers yedeği kullanılır) → CUDA doğrulaması.

### 4.3 Bir sohbet turu
1. Webview `send` gönderir → `ChatViewProvider.send`: slash komutu çözülür, `@mention` ve ekler bağlam metnine
   çevrilir, kullanıcı mesajı `conv.messages` ve `conv.view`'a eklenir (motor uykuda olsa bile — mesaj reddedilmez).
2. `prepareTurn`: motor uykudaysa başlatır, süren yüklemeyi bekler, model yüklü değilse varsayılanı yükler.
3. `AgentLoop.run` her adımda:
   - `fitContext` ile geçmişi bütçeye sığdırır (`contextLength − maxNewTokens − 64 − araç şeması payı`);
   - `/chat` SSE akışını okur, token'ları arayüze iletir;
   - `parseToolCall` ile çıktıda araç çağrısı arar. Yoksa tur biter;
   - varsa `ToolExecutor.execute` çalışır (gerekirse onay kartı), sonuç `tool` rolüyle geçmişe eklenir ve döngü sürer;
   - model komutu çalıştırmak yerine kabuk kod bloğu gösterirse bir kez uyarılır, yinelerse blok `run_command`
     olarak (yine onayla) çalıştırılır — o turda zaten çalışmış komut hariç.

   **Döngü ve sessizlik korumaları** (hepsi `AgentLoop.run` içinde, `test/loop.test.ts` ile sınanır):

   | Durum | Davranış |
   |---|---|
   | Aynı araç çağrısı, arada durum değişmeden, son 4 adım içinde yinelendi | 2.: çalıştırılmaz, `REPEAT_MSG` döner · 3.: tur durur |
   | Art arda 5 başarısız araç adımı | Tur bildirimle durur |
   | Araç çağrısı çıktı token sınırında kesildi | Çalıştırılmaz, `CUTOFF_MSG` ile parçalı yazmaya yönlendirilir · 2.: tur durur |
   | Üretilen metnin sonu aynı bloğu yineliyor (`findRepetition`) | Üretim iptal edilir, ilk kopya korunur |
   | Boş / yalnızca `<think>` yanıt | Bir kez `EMPTY_NUDGE` ile yeniden denenir, sonra bildirim |
   | `stopped_by: length`, `truncated_input` | Kullanıcıya bildirim; token oranı `calibrateTokens` ile düzeltilir |

   Geçmişe döngünün eklediği user mesajları (`NUDGE_RUN`, `EMPTY_NUDGE`) `isSyntheticUser` ile ayırt edilir;
   yeniden üret / mesaj düzenle indeksleri bunları saymaz. Yeni bir yapay mesaj eklerseniz o işleve de ekleyin.
4. Tur bitince dosya değişiklikleri varsa bir **checkpoint** kartı eklenir ve sohbet diske kaydedilir.

`conv.messages` modele giden ham geçmiştir (araç sonuçları dahil); `conv.view` arayüzü yeniden çizmek için saklanan
öğelerdir. İkisi ayrı tutulur ve birlikte güncellenmelidir.

### 4.4 Dosya yazma
`write_file` / `edit_file` → `DiffApplier.summarizeDiff` özet üretir → yan yana diff açılır → onay kartı →
`DiffApplier.apply` değişikliği `WorkspaceEdit` ile uygular ve kaydeder (editörün Geri Al'ı da çalışır). Her uygulama
iki yedek bırakır: araca özel (`rev-…`) ve tura özel (`cp-…`, dosyanın tur başındaki hâli). Yedekler **yalnızca
bellekte** tutulur (en çok 200) ve pencere kapanınca kaybolur.

### 4.5 Model indirme
`/download/plan` (dosya listesi, boyut, disk, VRAM tahmini) → kullanıcı onayı → `/download` arka plan işi başlatır →
`/download/{id}` SSE ile ilerleme. İndirmeler `.part` dosyasına yazılır, `Range` ile devam eder; "Duraklat" işi
`paused` olarak bitirir, aynı model yeniden istenince kaldığı yerden sürer. HF dosyalarında LFS SHA256 doğrulanır.
GGUF depolarında tüm varyantlar yerine tek quant seçilir (`repo:quant` ipucu, yoksa `q4_k_m` öncelikli).

### 4.6 Model yükleme
`ModelHolder.load`: klasörde `.gguf` varsa ve `llama_cpp` içe aktarılabiliyorsa llama.cpp yolu, aksi hâlde
transformers yolu. Tahmini ihtiyaç VRAM'in %82'sini aşıyorsa `max_memory` ile **hibrit GPU+RAM** offload açılır.
llama.cpp yolunda sığmayan modelde GPU'ya alınacak katman sayısı GGUF üstverisindeki `block_count` üzerinden orantılanır.

---

## 5. Protokoller

### 5.1 Backend HTTP API (`python/server.py`)

Tüm istekler `x-yerel-token` başlığı ister (yoksa 401). HF işlemleri için isteğe bağlı `x-hf-token`.
Tipler: [src/backend/BackendClient.ts](src/backend/BackendClient.ts).

| Yöntem | Yol | Açıklama |
|---|---|---|
| GET | `/health` | GPU, VRAM, yüklü model, `busy`, `loading`, `models_dir` |
| GET | `/models/local?context_len=` | Yerel modeller + VRAM tahmini + uygunluk + önerilen ayarlar |
| GET | `/models/recommended?context_len=` | `models.json` kataloğu, donanıma göre zenginleştirilmiş |
| POST | `/models/load` | **SSE**: `status…` → `done{model}` \| `error{message}` |
| POST | `/models/unload` | Üretimi durdurur, modeli boşaltır |
| POST | `/models/benchmark` | Kısa üretimle tok/sn ve TTFT ölçer |
| POST | `/models/link` | Harici klasör / `.gguf` dosyasını kopyalamadan bağlar |
| DELETE | `/models/local/{id}` | Bağlantıysa yalnızca kaydı siler; aksi hâlde diskten siler (yalnızca `models_dir` ve HF önbelleği içinde) |
| POST | `/chat` | **SSE**: `token{text}` · `progress{…}` · `done{stats}` \| `error{message}` |
| POST | `/chat/cancel` | Süren üretimi iptal eder |
| GET | `/hf/search?q=&quantization=&context_len=` | HF araması + uyumluluk analizi |
| GET | `/hf/whoami` | Token doğrulama |
| POST | `/download/plan` | İndirme planı (indirmeden) |
| POST | `/download` | İndirme işi başlatır → `{id}` |
| GET | `/downloads` | Tüm işler |
| GET | `/download/{id}` | **SSE**: iş durumu, `running` bitene kadar |
| POST | `/download/{id}/cancel?pause=` | İptal ya da duraklat |
| POST | `/session/register` | Bağlı editör penceresi PID kaydı |
| POST | `/session/unregister` | Pencere kapandığında PID kaydını düşürür |
| POST | `/shutdown` | Modeli boşaltır ve backend sürecini temizce kapatır |

SSE biçimi: her olay `data: <json>\n\n`; `/chat` 15 sn olay yoksa `: ping` yorum satırı gönderir (istemci yok sayar). `done.stats.stopped_by` değerleri: eşleşen stop dizisi, `eos`, `length`, `cancel`.

### 5.2 Webview ↔ eklenti mesajları

**Sohbet** — webview → eklenti: `ready`, `wake`, `send`, `stop`, `regenerate`, `editMessage`, `revertCheckpoint`, `newChat`,
`history`, `setMode`, `loadModel`, `unloadModel`, `setQuant`, `setContextLength`, `setTemperature`, `cancelJob`,
`pickModel`, `download`, `downloadPrompt`, `linkExternal`, `openManager`, `setup`, `restart`, `logs`, `mentionQuery`,
`addContext`, `approve`, `showDiff`, `applyCode`, `runInTerminal`, `openFile`.

Eklenti → webview: `state`, `recommended`, `activeEditor`, `conversation`, `userMessage`, `assistantBegin`, `token`,
`assistantEnd`, `toolStart`, `toolOutput`, `toolEnd`, `approval`, `checkpoint`, `checkpointReverted`, `stats`, `live`,
`notice`, `error`, `addAttachment`, `mentionResults`, `prefill`.

**Model yöneticisi** — webview → eklenti: `ready`, `refresh`, `load`, `unload`, `benchmark`, `setDefault`,
`setIdleMinutes`, `setContextLength`, `setTemperature`, `linkExternal`, `delete`, `download`, `downloadUrl`, `search`,
`cancelJob`, `setToken`, `saveTokenInline`, `openTokenPage`, `changeModelsDir`, `openFolder`.
Eklenti → webview: `data`, `searchResults`, `error`.

> Bir mesaj türü eklerken **iki tarafı da** güncelleyin; `switch` bilinmeyen türleri sessizce yok sayar. 0.1.3'teki
> "Harici Diskten Model Bağla düğmesi çalışmıyor" hatası tam olarak buydu (`linkExternalModel` ≠ `linkExternal`).

---

## 6. Ayarlar

`package.json → contributes.configuration`. **m** = `machine` kapsamı (yalnızca kullanıcı ayarlarından okunur,
çalışma alanı ayarı yok sayılır).

| Ayar | Varsayılan | Kapsam | Not |
|---|---|---|---|
| `pythonPath` | `""` | m | Boşsa `~/.yerel-ajan/venv` |
| `modelsDir` | `""` | m | Boşsa `~/.yerel-ajan/models` |
| `backendPort` | `0` | m | 0 = boş port |
| `hfEndpoint` | `""` | m | HF aynası |
| `trustRemoteCode` | `false` | m | Depo Python kodunu çalıştırır — **risk** |
| `autoApproveWrites` | `false` | m | Güvenilmeyen çalışma alanında yok sayılır |
| `autoApproveCommands` | `false` | m | Tehlikeli komutlar yine de sorulur; güvenilmeyen alanda yok sayılır |
| `autoApproveReads` | `true` | pencere | |
| `defaultModel` | `""` | m | Son yüklenen model otomatik yazılır |
| `startBackendOnStartup` | `false` | m | Kapalıyken motor ilk kullanımda başlar |
| `autoLoadModel` | `false` | m | |
| `idleUnloadMinutes` | `20` | m | Modeli boşaltır **ve motoru kapatır**; 0 = kapalı; süren iş varken dokunmaz |
| `quantization` | `4bit` | m | `none` / `8bit` / `4bit` |
| `dtype` | `auto` | m | |
| `contextLength` | `8192` | pencere | GGUF'ta değişince model yeniden yüklenir |
| `maxNewTokens` | `2048` | pencere | En çok `contextLength / 2` |
| `temperature` | `0.2` | pencere | 0 = açgözlü kod çözme |
| `enableThinking` | `true` | pencere | Qwen3 vb. modellerde `<think>` düşünme modu |
| `maxAgentSteps` | `25` | pencere | |
| `commandTimeoutSeconds` | `120` | pencere | En az 1 |

Komutlar `yerelAjan.*` önekiyle `package.json → contributes.commands` altında; kısayollar `Ctrl+Alt+Y` (sohbeti aç),
`Ctrl+Alt+L` (seçimi sohbete ekle).

---

## 7. Güvenlik modeli

Tehdit varsayımı: **model çıktısı ve çalışma klasöründeki dosya içerikleri güvenilmezdir** (istem enjeksiyonu
mümkündür); aynı makinedeki diğer kullanıcı süreçleri backend'e erişmeye çalışabilir.

| Katman | Uygulama | Yer |
|---|---|---|
| Ağ | Yalnızca `127.0.0.1`; oturuma özel token, sabit zamanlı karşılaştırma; token ortam değişkeniyle geçer | `server.py` `auth`, `BackendManager._doStart` |
| Dosya erişimi | Araç yolları çalışma klasörüne göre çözülür, dışarı çıkan yol reddedilir | `tools.ts` `resolve` / `isInside` |
| Yazma | Varsayılan: diff + onay. Düzenle modunda yalnızca açık dosya | `tools.ts` `confirmAndApply`, `checkEditTarget` |
| Komut | Varsayılan: onay. `isDangerous` kalıpları otomatik onayda bile sorar | `tools.ts` `DANGEROUS` |
| Ayarlar | Riskli ayarlar `machine` kapsamında; güvenilmeyen çalışma alanında otomatik yazma/komut onayı kapalı | `package.json`, `tools.ts` `autoApprove` |
| Model dosyaları | Yalnızca safetensors/GGUF; `.bin` (pickle) ve depo kodu için `trustRemoteCode` gerekir | `loader.py` |
| İndirme | Ad/yol temizleme, zip-slip denetimi, yalnızca http(s), SHA256 | `url.py` `safe_name` / `inside`, `hf.py` |
| Silme | Yalnızca `models_dir` ve HF önbelleği içinde | `server.py` `_deletable` |
| Webview | CSP `default-src 'none'` + nonce'lu betik; Markdown DOMPurify'dan geçer, stil/form/gömülü öğeler yasak | `ChatViewProvider.html`, `common.ts` `renderMarkdown` |
| Gizli veri | HF token SecretStorage'da; istek başlığıyla backend'e geçer, diske yazılmaz | `extension.ts`, `BackendClient.headers` |

Bilinçli sınırlar (kabul edilmiş riskler):

- `run_command` korumalı alanda çalışmaz; kullanıcının yetkilerine sahiptir. `DANGEROUS` listesi bir **emniyet ağıdır,
  güvenlik sınırı değil** — atlatılabilir. Asıl koruma onay kartıdır.
- Yol denetimi dizgi tabanlıdır; çalışma klasörü içindeki bir sembolik bağlantı dışarıyı gösteriyorsa izlenir.
- `run_command` içindeki komut çalışma klasörünün dışına erişebilir (yol denetimi yalnızca dosya araçları içindir).

---

## 8. Geliştirme

Gereksinimler: Node 20+, npm; Python testleri için kurulu eklenti venv'i (`~/.yerel-ajan/venv`) ya da
`YEREL_AJAN_PYTHON` ile gösterilen, `requirements.txt` + `torch` + `pytest` kurulu bir Python.

| Komut | Ne yapar |
|---|---|
| `npm install` | Bağımlılıklar |
| `npm run build` | `dist/extension.js` + `media/dist/{chat,manager}.js` (kaynak haritalı) |
| `npm run watch` | Değişiklikte yeniden derler |
| `npm run typecheck` | `tsc --noEmit` (`src` + `test`) |
| `npm run test:ts` | TS testleri (36) — `node:test`, `vscode` sahtesiyle; ajan döngüsü sahte modelle uçtan uca |
| `npm run test:py` | pytest (39) — `test_engine.py` ilk çalıştırmada ~2 MB test modeli indirir, ağ yoksa atlanır |
| `npm run check` | typecheck + build + tüm testler. **Her değişiklikten sonra çalıştırın** |
| `npm run package` | typecheck + küçültülmüş derleme + `yerel-ajan-<sürüm>.vsix` |
| F5 | Extension Development Host (`.vscode/launch.json`) |

Hata ayıklama: Çıktı paneli → **Yerel Ajan** (eklenti/kurulum) ve **Yerel Ajan Backend** (Python stdout/stderr).
Webview için: Komut paleti → *Developer: Open Webview Developer Tools*.

Sürüm çıkarma: `package.json` `version` + `python/server.py` `VERSION` + `CHANGELOG.md` + bu dosyanın başlığı → `npm run check` → `npm run package`.

### Testlerin kapsamı

| Kapsanan | Kapsanmayan (elle doğrulanır) |
|---|---|
| Araç çağrısı ayrıştırma, toleranslı JSON, bağlam kırpma, kabuk bloğu çıkarma | Webview arayüzü (chat.ts, manager.ts) |
| Ajan döngüsü: yineleme / başarısızlık / kesilme / boş yanıt / metin tekrarı korumaları | Tembel başlatma ve boşta kapanma (`extension.ts`, `ModelService` zamanlayıcısı) |
| Tehlikeli komut tespiti, yol denetimi, boşluk toleranslı düzenleme | `DiffApplier`, `ChatViewProvider`, `BackendManager` (gerçek VS Code API'si gerekir) |
| Slash komutları, sistem promptu, mod–araç eşlemesi, wheel indeks seçimi | Kurulum sihirbazı (venv, pip, winget) |
| İndirme güvenliği (ad temizleme, zip-slip, SHA256, yeniden deneme), GGUF seçimi | Gerçek HF araması/indirmesi, gated modeller |
| Yerel model tarama, harici bağlantılar, katalog bütünlüğü, donanım önerileri | llama.cpp ile gerçek GGUF yükleme, hibrit offload |
| Silme kısıtı, URL doğrulama, üretim kilidi; tiny-gpt2 ile yükleme/üretim/iptal/bağlam sınırı | Büyük modellerde VRAM tahmininin doğruluğu |

### Elle doğrulama listesi (arayüze dokunan değişikliklerden sonra)

1. F5 → durum çubuğu **uykuda** gösteriyor ve Görev Yöneticisi'nde eklentiye ait `python.exe` **yok**. Mesaj yazınca
   motor başlıyor, model yükleniyor, yanıt geliyor. (`idleUnloadMinutes: 1` yapıp 1 dk bekleyince süreç kapanıyor.)
2. Model yükle → kısa bir soru sor (Sor modu) → akış, hız rozeti, Kopyala / Yeniden Üret çalışıyor.
3. Ajan modunda "`deneme.txt` oluştur, içine merhaba yaz, sonra oku" → diff + onay kartı → dosya oluşuyor →
   checkpoint kartı → **Değişiklikleri Geri Al** dosyayı siliyor.
4. Bir komut iste (`dir`) → onay kartı → canlı çıktı. Üretim sırasında **Durdur** çalışıyor.
5. Model yöneticisi: dört sekme açılıyor, "+ Harici Diskten Model Bağla" dosya seçici açıyor, MoE filtresi sonuç
   veriyor, arama sonuç döndürüyor.
6. Üretim sürerken **Yeni Sohbet** → eski yanıt yeni sohbete sızmıyor.

---

## 9. Kod kuralları

- **Dil:** arayüz metinleri, yorumlar, log ve commit mesajları Türkçe. **Modele giden metinler** (sistem promptu, araç
  açıklamaları, araç sonuçları, `NUDGE_RUN`, `CONTINUE_HINT`) İngilizce — yerel modeller İngilizce yönergeyi daha iyi izler.
- **TypeScript:** `strict`; 2 boşluk girinti, tek tırnak, noktalı virgül, `if` gövdeleri her zaman süslü parantezli.
  Çalışma zamanı bağımlılığı eklemeyin: her şey esbuild ile paketlenir, `package.json`'da yalnızca `devDependencies` vardır.
- **Webview kodu** (`src/webview/`) `vscode` modülünü içe aktaramaz; DOM yalnızca `h()` ile kurulur. Model ya da
  kullanıcı kaynaklı metin **asla** `innerHTML`'e ham verilmez — `renderMarkdown` ya da metin düğümü kullanın.
- **Python:** `from __future__ import annotations`, tip ipuçları, modül başına `logging.getLogger("yerel-ajan.<ad>")`.
  `torch` / `transformers` / `llama_cpp` içe aktarmaları **işlev içinde** yapılır (sunucu hızlı başlasın, GPU model
  yüklenene kadar uyanmasın). Yeni bağımlılık `requirements.txt`'e ve `BackendManager.checkEnvironment` içe aktarma
  listesine eklenir.
- **Hata iletileri** kullanıcıya dönükse Türkçe ve eyleme dönük olmalı ("X bulunamadı. Y yapın.").
- **Saf mantığı** VS Code API'sinden ayırıp dışa aktarın (ör. `isInside`, `replaceLinesLoose`, `fitContext`) ki test edilebilsin.

---

## 10. Bilinen eksikler ve yol haritası

0.1.4 denetiminde bulunan hataların düzeltilenleri [CHANGELOG.md](CHANGELOG.md) içindedir. Aşağıdakiler **açık**
kalanlardır; öncelik sırasıyla.

### Yüksek öncelik

| # | Eksik | Etki | Öneri |
|---|---|---|---|
| Y1 | Git deposu, CI ve `repository` alanı yok | Geçmiş yok, geri dönüş yok, `vsce` uyarı veriyor | `git init`; GitHub Actions'ta `npm run check` (Python testleri için CPU torch) |
| Y2 | Webview ve VS Code'a bağlı sınıflar için otomatik test yok | Arayüz hataları ancak elle bulunuyor | `@vscode/test-electron` ile duman testi; mesaj türlerini tek bir paylaşılan tip dosyasında tanımlamak |
| Y8 | GGUF (llama.cpp) yolunda ön-işleme sırasında iptal edilemiyor | "Durdur" büyük istemde ön-işleme bitene kadar etkisiz | llama-cpp-python'da iptal kancası ya da üretimi ayrı süreçte çalıştırmak |
| Y6 | Checkpoint'ler yalnızca bellekte | Pencere kapanınca geçmişteki "Geri Al" düğmeleri işlevsiz | Yedekleri `globalStorage`'a yazmak |

### Orta öncelik

| # | Eksik | Öneri |
|---|---|---|
| O3 | Çok köklü çalışma alanı: göreli yollar ve `run_command` yalnızca ilk klasörü kullanır | Araçlara kök seçimi eklemek |
| O5 | `search` aracı en çok 2000 dosyayı satır satır tarar; `.gitignore`'u bilmez | `ripgrep` (VS Code ile gelir) ya da `findTextInFiles` |
| O6 | Tur başına tek araç çağrısı; paralel/çoklu çağrı yok | Bir mesajdaki birden çok `<tool_call>` bloğunu sırayla işlemek |
| O7 | Örnekleme ayarları sınırlı: `top_p` sabit 0.95; `top_k`, tekrar cezası, tohum yok. Qwen3 `enable_thinking` anahtarı yok | Ayar eklemek, `apply_chat_template`'e geçirmek |
| O8 | Yalnızca NVIDIA/CUDA; Linux'ta `findBasePython` ve kabuk yönergesi Windows'a göre | Platform dallarını tamamlamak; AMD/Intel/MPS ayrı iş |
| O9 | Arayüz yalnızca Türkçe, metinler koda gömülü | `package.nls.json` + `vscode.l10n` |
| O10 | İndirme işleri bellekte; backend yeniden başlayınca liste kaybolur (dosyalar `.part` olarak kalır ve devam ettirilebilir) | İş durumunu diske yazmak |
| O11 | `models.json` kataloğu elle bakılıyor; depo kimlikleri ve boyutlar otomatik doğrulanmıyor | HF API'siyle kataloğu denetleyen bir betik |
| O12 | Lint/format aracı yok (ESLint, Prettier, Ruff) | Yapılandırıp `npm run check`'e eklemek |

### Düşük öncelik / fikirler

- Satır içi kod tamamlama (ghost text), kod eylemleri (ampul) yok; yalnızca sohbet paneli var.
- `@git` (diff), `@terminal`, `@web` bağlamı ve görsel girdisi yok.
- Webview erişilebilirliği: menülerde ARIA rolleri ve tam klavye gezintisi eksik.
- Zip açmada boyut sınırı yok (zip bombası); URL indirmede özet yalnızca kullanıcı verirse doğrulanır.
- `memory.detect_moe` / yetenek etiketleri model adına dayalı sezgisel; `has_tools` listesi elle.
- Hibrit modda bitsandbytes 4bit'in CPU'ya taşan katmanları fp32 çalışır (yavaş); transformers ile GGUF yedeği
  ağırlıkları açıp yeniden quantize eder (yüksek geçici RAM).
- `python/engine/__pycache__/` içinde kaynağı silinmiş `ollama_runner` derlemesi kalmış (zararsız; VSIX'e girmez).
- README için ekran görüntüsü ve market sayfası malzemesi yok.

---

## 11. Yapay zeka ajanları için yönergeler

Bu bölüm, projede sonradan çalışacak yapay zeka ajanları içindir. Buradaki kurallar önceki denetimde gerçekten
yaşanmış hatalardan çıkarılmıştır.

### Başlamadan önce

1. Bu dosyayı ve dokunacağınız dosyaların **tamamını** okuyun. Proje küçüktür (~6.300 satır TS, ~2.900 satır Python);
   tahmin yürütmek yerine okumak daha hızlıdır.
2. `npm run check` çalıştırıp yeşil olduğunu görün. Kırmızıysa önce nedenini bulun; kendi değişikliğinizle karıştırmayın.
3. İstenen iş [§10](#10-bilinen-eksikler-ve-yol-haritası)'daki bir maddeyse numarasını not edin; bitince o maddeyi
   tablodan çıkarıp `CHANGELOG.md`'ye taşıyın.

### Değişiklik yaparken

- **Sınırı geçen her şey iki uçludur.** Webview mesajı eklerseniz/yeniden adlandırırsanız `src/webview/*.ts` ve
  `src/views/*.ts`'i birlikte değiştirin. Backend ucu ya da alanı değişirse `python/server.py`, `BackendClient.ts`
  tipleri ve §5.1 tablosu birlikte güncellenir. Alan adları Python'da `snake_case`, webview'e giderken `camelCase`'e
  çevrilir (`ModelManagerPanel.pushData`) — bir alanı eşlemeyi unutmak arayüzde sessizce boş etiket demektir.
- **Yeni araç eklemek:** `TOOL_SPECS` (prompts.ts) → `ToolExecutor.execute` içinde `case` → `chat.ts` `toolLabel` →
  `ChatViewProvider` `summarizeArgs` → README + §1 → test. `kind` alanı (`read` / `write` / `command`) onay
  davranışını belirler; yanlış seçmeyin.
- **Yeni ayar eklemek:** `package.json` (kapsamı bilinçli seçin: kod çalıştıran, yol belirleyen ya da onay atlatan
  her ayar `"scope": "machine"`) → okuyan kod → §6 tablosu + README.
- **Güvenlik denetimlerini gevşetmeyin.** `resolve` / `isInside`, `safe_name` / `inside`, `_deletable`, `autoApprove`,
  `DANGEROUS`, DOMPurify yasak listesi ve CSP'yi kaldırmak ya da daraltmak için kullanıcıdan açık onay alın. Yeni bir
  dosya yolu ya da ağ adresi kabul eden her kod yolu aynı denetimlerden geçmelidir.
- **Eşzamanlılığa dikkat.** Backend'de model nesnesine dokunan her işlem (`load`, `unload`, silme) `model_exclusive()`
  içinde yapılır; üretim `Generator.busy` kilidini tutar. `async def` uçlarda bloklayan çağrı yapmayın (olay döngüsü
  durur, SSE akışları kilitlenir) — iş parçacığına alın ya da ucu `def` tanımlayın.
- **Tur durumu sohbete bağlıdır.** `ChatViewProvider.runAgentTurn` içinde `this.conv` yerine yakalanmış `conv` ve
  korumalı `post` kullanılır; tur sürerken sohbet değişebilir.
- **`conv.messages` ile `conv.view` birlikte güncellenir.** Birine ekleyip diğerini unutursanız yeniden üretme /
  mesaj düzenleme indeksleri kayar.
- **Modele giden metni değiştirmek davranış değişikliğidir.** Sistem promptu, araç açıklamaları, `STOP` dizileri,
  `CONTINUE_HINT` ve `NUDGE_RUN` küçük modellerin tutarsızlıklarına göre ayarlanmıştır. Değiştirirseniz en az bir
  küçük (1.5B–4B) ve bir orta (7B) modelle ajan modunu elle deneyin ve sonucu raporlayın.
- **Çalışma zamanı bağımlılığı eklemeyin** (TS tarafında); Python tarafında yeni paket kurulum süresini ve boyutunu
  artırır — gerekçesini yazın.
- Dosyaları UTF-8 ve LF satır sonuyla yazın; Türkçe karakterleri bozmayın.

### Bitirirken

1. `npm run check` yeşil olmalı. Davranış değişikliği için test ekleyin: saf TS mantığı `test/agent.test.ts`,
   ağsız Python `python/tests/test_offline.py`, model gerektiren `python/tests/test_engine.py`.
2. Otomatik testin kapsamadığı yere (webview, `DiffApplier`, kurulum) dokunduysanız §8'deki elle doğrulama
   listesinden ilgili adımları ya çalıştırın ya da **çalıştırmadığınızı açıkça söyleyin**. "Derlendi" ile "çalışıyor"
   aynı şey değildir.
3. Kullanıcıya görünen değişiklik için `CHANGELOG.md`'ye satır ekleyin; mimari, protokol, ayar ya da dizin
   değiştiyse bu dosyanın ilgili bölümünü güncelleyin.
4. Açılışta ya da arka planda süreç başlatan, zamanlayıcıyla backend'i uyandıran yeni kod eklemeyin; motor yalnızca
   kullanıcı eylemiyle uyanır (`yerelAjan.startBackend`).
5. Sürüm yükseltiyorsanız üç yeri birlikte değiştirin: `package.json`, `python/server.py` `VERSION`, bu dosyanın başlığı.
6. Raporunuzda neyi değiştirdiğinizi, neyi doğruladığınızı ve neyi doğrulayamadığınızı ayrı ayrı yazın.

### Yapmayın

- Kullanıcı istemeden `git init`, commit, push, VSIX yayınlama ya da `~/.yerel-ajan` altındaki venv / modelleri silme.
- Testi geçirmek için testi ya da denetimi zayıflatma; `# noqa`, `as any`, `try/except: pass` ile hata gizleme.
- Backend'i `0.0.0.0`'a bağlama, token denetimini kaldırma, CORS açma.
- `dist/` ve `media/dist/` içindeki derlenmiş dosyaları elle düzenleme (kaynak `src/`'tedir).
- `models.json`'a doğrulamadığınız depo kimliği ya da uydurma boyut ekleme.

### Sık karşılaşılan durumlar

| Belirti | Bakılacak yer |
|---|---|
| "Backend hazır değil" / durum çubuğunda hata | Çıktı → *Yerel Ajan Backend*; `BackendManager.checkEnvironment` içe aktarma listesi |
| Ajan aynı şeyi yineliyor / tur erken duruyor | `AgentLoop.run` korumaları (§4.3 tablosu): `seen`, `failures`, `findRepetition` eşikleri; senaryoyu `test/loop.test.ts`'e ekleyin |
| Eklenti kullanılmazken `python.exe` çalışıyor | Açılışta `ensureStarted` çağıran bir yol var mı? `startBackendOnStartup` ayarı; `ModelService` zamanlayıcısındaki `inUse` |
| Model araç çağırmıyor, kod bloğu gösteriyor | `prompts.ts` kuralları; `AgentLoop` `NUDGE_RUN` / `extractShellCommand`; modelin `native_tools` durumu (`/health`) |
| "Araç çağrısı ayrıştırılamadı" | `parseToolCall` / `lenientJson`; başarısız çıktıyı `test/agent.test.ts`'e örnek olarak ekleyin |
| Yanıt yarıda kesiliyor / bağlam bildirimi | `fitContext` bütçesi, `contextLength`, `maxNewTokens`; `generate.py` `max_position_embeddings` sınırı |
| CUDA OOM | `memory.estimate_vram` katsayıları, `loader.py` hibrit eşiği (%82), `gguf_runner` katman hesabı |
| GGUF yüklenmiyor | `has_llama_cpp_python` uyarısı (DLL yolu: `_ensure_cuda_dlls`), `BackendManager.installLlamaCppWheel` |
| Model listede görünmüyor | `local_index.find_model_dirs` kuralları; klasördeki `.yerel-ajan.json` |
| Arayüzde düğme tepkisiz | Mesaj `type` adı iki tarafta aynı mı? (§5.2) Webview geliştirici araçları konsolu |
