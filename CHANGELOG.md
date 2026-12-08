# Değişiklik Günlüğü

## 0.1.7 — 2026-12-08

- Open VSX mağaza yayını ve depo bağlantıları (`repository`, `homepage`, `bugs`) pakete eklendi.

## 0.1.6 — 2026-12-05

Arayüz ayrımı, çevrimdışı model önbelleği, paylaşımlı motor, yeni ajan araçları ve bellek/depolama optimizasyonları.

### Arayüz ve Kullanım
- **Ayrı Kontrol Çubuğu:** Model/Hassasiyet, Bağlam (`4K`–`32K`), Sıcaklık (`0.0`–`0.8`), Düşünme Modu (`<think>`) ve Motor Güç (`Başlat` / `Kapat`) kontrolleri tek bir menüden çıkarılıp ayrı hap düğmelere ayrıldı.
- **Motor Kapatma (Uyutma):** `Yerel Ajan: Yerel Motoru Kapat (Uyut)` komutu, sohbet güç düğmesi ve Model Yöneticisi üst çubuğundan Python motoru ve VRAM tek tıkla kapatılabilir.
- **Çevrimdışı Model Önbelleği:** Motor kapalıyken ("uykuda", 0 MB RAM/VRAM) bile kurulu modeller `~/.yerel-ajan/models-cache.json` ve hafif disk taraması üzerinden hem sohbet panelinde hem model menüsünde listelenir.

### Yeni Özellikler
- **Düşünme Modu Anahtarı (`yerelAjan.enableThinking`):** Qwen3 vb. düşünme yetenekli modellerde `<think>` modunu tek tıkla açıp kapatma (`enable_thinking` ve `/no_think` desteği).
- **`get_symbols` Aracı:** Büyük dosyaları satır satır okumadan önce VS Code sembol sağlayıcısı (ve metin tabanlı yedek) ile sınıf, fonksiyon ve metod satır aralıklarını listeler.
- **Proje Kuralları (`.yerel-ajan.md`):** Çalışma klasöründeki `.yerel-ajan.md` dosyası sistem istemine otomatik eklenir; sohbet çubuğundaki kitap düğmesiyle oluşturulup düzenlenebilir.
- **Çoklu Pencere Paylaşımlı Motor (`server.lock.json`):** İkinci bir editör penceresi açıldığında yeni Python/CUDA süreci başlatıp VRAM çakışması yaratmak yerine mevcut çalışan motora bağlanır; tüm bağlı pencereler kapanınca motor sonlanır.

### Düzeltmeler ve Depolama / Performans Optimizasyonları
- Mesaj düzenleme ve yeniden üretme sırasında önceki turun geri alınmamış dosya değişiklikleri (Checkpoint) artık sessizce silinmiyor (geri alma sorulur veya korunur); mesaja ekli dosya/seçim çipleri korunur.
- Hibrit GPU+RAM modunda toplam RAM yerine kullanılabilir boş RAM (`ram_available`) de hesaba katılarak swap/donma riski önlendi.
- Motor uykudan uyanırken doğrulama damgası (`env-verified.json`) sayesinde `torch` ve `transformers`'ın ayrı süreçte ikinci kez yüklenmesi kaldırıldı.
- GGUF (`llama-cpp-python`) modunda gerçek `prompt_tokens` sayımı ve bağlam aşımı kırpması eklendi.
- Model yükleme biter bitmez yüklü model bilgisi `/health` beklemeden önbelleğe yazılıyor; uyanışta model listesi her zaman tazeleniyor.
- Sohbet geçmişine `_index.json` dizini, en fazla 100 sohbet kotası, öğe boyutu sınırı ve "Tümünü Temizle" düğmesi eklendi.
- İptal edilen indirmelerde yarım `.part` dosyaları ve model boşaltmada geçici hibrit offload klasörü otomatik temizlenir; `.zip` açmada 80 GB / boş disk sınırı kontrol edilir; `DiffApplier` bellek tavanı (~25 MB) eklendi.
- Akış sırasında dil etiketi olmayan kod bloklarında ağır otomatik sözdizimi algılaması akış sonuna ertelendi; `toolOutput` biriktirmesi DOM yerine ham metin üzerinden yapılır.

## 0.1.5 — 2026-11-14

Üç kullanıcı şikâyetine odaklı sürüm: ajan döngüye giriyor, bazen yanıt vermiyor, eklenti kullanılmazken kaynak tüketiyor.

### Kullanılmazken sıfır kaynak
- **Yerel motor artık editör açılışında başlamıyor.** Python süreci yalnızca ilk mesajda ya da model işleminde (seç, indir, model yöneticisi) başlar; o zamana kadar eklenti süreç açmaz, RAM/GPU/CPU kullanmaz. Durum çubuğu "uykuda" gösterir. Eski davranış için `yerelAjan.startBackendOnStartup`.
- Boşta kalınca (`idleUnloadMinutes`, varsayılan 20 dk) yalnızca model değil **Python süreci de kapatılır**; sonraki kullanımda kendiliğinden yeniden başlar. Süren tur, yükleme, hız testi ya da indirme varken kapatılmaz.
- Motor uykudayken ayar değişikliği yeniden başlatma sormaz.

### Döngüye girme
- Aynı araç çağrısı (aynı araç + aynı argümanlar) arada bir şey değişmeden yinelenirse ikincisi çalıştırılmaz ve model uyarılır; üçüncüsünde tur durdurulur. (Eskiden 25 adıma kadar sürüyordu.)
- Özet mesajındaki "çalıştırmak için: `python main.py`" gibi bir kabuk bloğu, o turda zaten çalıştırılmış komutu yeniden tetiklemiyor (her özet aynı komutu yeniden çalıştırıp döngü kuruyordu).
- Art arda 5 başarısız araç adımında (ayrıştırılamayan çağrı, bulunamayan `old_str`, reddedilen onay...) tur açıklamayla durdurulur.
- Çıktı token sınırında yarıda kesilen araç çağrısı (tipik: büyük dosyayı tek `write_file` ile yazmak) artık "geçersiz JSON" yerine nedeni söylenerek geri çevrilir ve model dosyayı parçalar hâlinde yazmaya yönlendirilir; ikinci kesilmede tur durur. Yarım çağrı bağlama geri konmaz.
- Model aynı cümleyi/bloğu yinelemeye başlarsa üretim kesilir, ilk kopya korunur.

### Yanıt vermeme
- Boş (ya da yalnızca `<think>` içeren) yanıt artık sessizce yok olmuyor: bir kez yeniden denenir, yine boşsa açık bir bildirim gösterilir.
- Yanıt çıktı sınırında kesilirse, model düşünürken sınır dolarsa ya da istem bağlama sığmayıp kırpılırsa kullanıcıya söylenir.
- Motor uykudayken / model yüklenirken gönderilen mesaj reddedilmiyor: ekrana yazılır, motor başlatılır, model yüklenir ve yanıt üretilir; alt satırda ne beklendiği gösterilir.
- Yanıt üretilirken Enter'a basmak mesajı silip sessizce yutuyordu; artık yazı kutuda kalır.
- Uzun ön-işlemede (büyük istem, hibrit/CPU modu) bağlantı canlı tutma sinyali gönderilir; istemci zaman aşımı akışı koparıp turu yanıtsız bitirmez.
- Token tahmini backend'in bildirdiği gerçek sayılarla ayarlanıyor (Türkçe/kod ağırlıklı içerikte istemin bağlamı aşıp baştan kırpılması azalır).

### Geliştirme
- Ajan döngüsü sahte model ve araçlarla uçtan uca test ediliyor (`test/loop.test.ts`, 15 test; toplam 36 TS + 39 Python).

## 0.1.4 — 2026-11-13

Kapsamlı kod denetimi sonrası güvenlik, kararlılık ve test sürümü.

### Güvenlik
- Backend oturum token'ı artık komut satırı yerine ortam değişkeniyle (`YEREL_AJAN_TOKEN`) veriliyor; süreç listesinden okunamaz. Karşılaştırma sabit zamanlı.
- `pythonPath`, `modelsDir`, `backendPort`, `hfEndpoint`, `trustRemoteCode`, `autoApproveWrites`, `autoApproveCommands` ayarları `machine` kapsamına alındı: bir deponun `.vscode/settings.json` dosyası çalıştırılacak Python'u ya da onay atlamayı belirleyemez. Çalışma alanı güveni (`untrustedWorkspaces: limited`) bildirildi.
- Model silme yalnızca model klasörü ve Hugging Face önbelleği içinde çalışır; mutlak yol ya da ad eşleşmesiyle dışarıdaki bir klasör silinemez.
- İndirme klasör/dosya adları temizleniyor (`..` ve yol ayırıcılarla model klasörünün dışına yazılamaz); zip açmadaki önek tabanlı yol denetimi düzeltildi; yalnızca `http(s)` adresleri kabul edilir.
- Hugging Face indirmelerinde LFS SHA256 özeti doğrulanıyor.
- Sohbetteki Markdown çıktısından stil/form/gömülü içerik öğeleri temizleniyor (onay arayüzünü taklit eden ya da örten çıktı engellenir).
- Tehlikeli komut listesi genişletildi (`rm -r -f`, `git push -f`, `powershell -enc`, `sudo`, `dd of=`, indir-çalıştır kalıpları...).
- `@../yol` biçimindeki mention'lar çalışma klasörünün dışındaki dosyaları bağlama ekleyemez.

### Düzeltmeler
- Model yöneticisindeki "+ Harici Diskten Model Bağla" düğmesi çalışmıyordu (mesaj adı uyuşmazlığı).
- Model yöneticisi "Önerilenler" sekmesinde MoE filtresi her zaman boştu; mimari/yetenek etiketleri ve önerilen ayarlar görünmüyordu.
- Bağlam uzunluğu ayarı GGUF modellere iletilmiyordu (her zaman 8192); artık iletilir ve değişince model yeniden yüklenir. Parçalı GGUF'larda VRAM hesabı yalnızca ilk parçayı sayıyordu; hibrit katman sayısı artık modelin gerçek katman sayısından hesaplanır.
- Bağlam ayarı modelin `max_position_embeddings` sınırını aşınca üretim bozuluyordu; artık sınıra indirilir.
- Üretim sürerken model yükleme/boşaltma/silme yarış durumu giderildi (önce üretim durdurulup beklenir).
- Ajan adımları arasında nadiren görülen "Model şu anda başka bir yanıt üretiyor" hatası ve biten akışın bir sonraki isteği iptal etmesi giderildi; istemci bağlantıyı üretim başlamadan keserse artık boşuna tam yanıt üretilmiyor.
- Uzun süren ajan turu sırasında hareketsizlik zamanlayıcısı modeli bellekten boşaltabiliyordu.
- Tur sürerken yeni sohbet açılır ya da geçmişten sohbet yüklenirse eski turun çıktısı yeni sohbete karışıyordu.
- `edit_file` boşluk toleranslı eşleşmede dosyanın tamamındaki satır sonu boşluklarını siliyordu; artık yalnızca eşleşen satırlar değişir.
- `run_command`: çok baytlı karakterler parça sınırında bozulmuyor; çıktı bellekte sınırlanıyor; POSIX'te alt süreçler de sonlandırılıyor; `0` zaman aşımı komutu anında öldürmüyor.
- `write_file` içerik nesne olarak verilirse `[object Object]` yerine JSON yazılır; ikili dosyalar `read_file` ile okunmaz.
- Yerel araç şablonlu modellerde araç şemalarının token payı bağlam bütçesinden düşülüyor (sistem promptunun kırpılması engellenir).
- Erişilemeyen (takılı olmayan) diskteki model bağlantıları başka bir bağlantı eklenince/silinince kalıcı olarak kayboluyordu.
- Kalıcı HTTP hataları (404 vb.) 8 kez yeniden denenmiyor; geçici 5xx/429 hatalarında yeniden deneniyor.
- Model yöneticisinde token yazarken panelin yeniden çizilmesi yazılanı siliyordu.
- Hata ile biten turda ekranda görünen yarım yanıt sohbet geçmişine yazılıyor.

### Geliştirme
- TypeScript birim testleri eklendi (`npm run test:ts`, 21 test) ve Python testleri genişletildi (`npm run test:py`, 39 test; çevrimdışı çalışan testler ayrı dosyada).
- `npm run check` (typecheck + build + tüm testler), `.gitignore`, `CHANGELOG.md`, `proje.md` eklendi.

## 0.1.3 ve öncesi

GGUF / llama-cpp-python motoru, hibrit GPU+RAM, model yöneticisi, hız testi, checkpoint geri alma, hareketsizlikte boşaltma, harici disk bağlama.
