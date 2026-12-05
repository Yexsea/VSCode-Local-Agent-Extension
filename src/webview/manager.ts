import { h, icon, vscode } from './common';

const TABS = [
  { id: 'local', label: 'Yüklü modeller' },
  { id: 'recommended', label: 'Önerilenler' },
  { id: 'search', label: "Hugging Face'te ara" },
  { id: 'url', label: "URL'den indir" },
] as const;

let data: any = null;
let tab: string = (vscode.getState() ?? {}).tab ?? 'local';
let recFilter: 'all' | 'moe' | 'hybrid' | 'fit' | 'tools' = (vscode.getState() ?? {}).recFilter ?? 'all';
let hideIncompatible: boolean = (vscode.getState() ?? {}).hideIncompatible ?? true;
let showTokenInput = false;
let tokenDraft = '';
let searchResults: any[] | null = null;
let searching = false;
let error = '';

const app = document.getElementById('app')!;
const top = h('div');
const bottom = h('div');
app.append(top, bottom);

function fitClass(f: string) {
  if (f === 'uygun') {
    return 'ok';
  }
  if (f === 'zor' || (f && f.startsWith('hibrit'))) {
    return 'warn';
  }
  if (f === 'uygun değil') {
    return 'bad';
  }
  return 'unk';
}

function saveState(patch: Record<string, any>) {
  vscode.setState({ ...(vscode.getState() ?? {}), ...patch });
}

function render() {
  renderTop();
  renderBottom();
}

function renderTop() {
  const root = top;
  root.replaceChildren();
  const isRunning = data?.backend === 'ready' || data?.backend === 'starting';
  const header = h(
    'div',
    { class: 'mgr-header' },
    h('h1', {}, 'Yerel Modeller'),
    h('span', { class: 'spacer' }),
    isRunning
      ? h(
          'button',
          {
            class: 'danger small',
            title: 'Python motorunu ve yüklü modeli kapatarak RAM ve VRAM belleğini sıfırlar',
            onclick: () => vscode.postMessage({ type: 'stopBackend' }),
          },
          icon('power'),
          'Motoru Kapat (Uyut)'
        )
      : h(
          'button',
          {
            class: 'primary small',
            title: 'Yerel motoru başlat',
            onclick: () => vscode.postMessage({ type: 'wakeBackend' }),
          },
          icon('play'),
          'Motoru Başlat'
        ),
    h(
      'button',
      {
        class: 'secondary small',
        title: 'Başka bir diskteki (ör. D:\\) model klasörünü veya .gguf dosyasını kopyalamadan bağla',
        onclick: () => vscode.postMessage({ type: 'linkExternal' }),
      },
      '+ Harici Diskten Model Bağla'
    ),
    h('button', { class: 'secondary small', onclick: () => vscode.postMessage({ type: 'refresh' }) }, 'Yenile')
  );
  root.append(header);

  const g = data?.gpu;
  const pct = g && g.total ? (g.used / g.total) * 100 : 0;
  const hf = data?.hfUser;
  let tokenBadge: HTMLElement;
  if (hf?.valid) {
    tokenBadge = h(
      'span',
      { class: 'tag ok', title: `Kaynak: ${hf.source}${hf.fullname ? ' · ' + hf.fullname : ''}` },
      `✓ HF: @${hf.username ?? 'aktif'}`
    );
  } else if (hf?.has_token && !hf?.valid) {
    tokenBadge = h('span', { class: 'tag bad', title: hf.error ?? 'Token geçersiz' }, '⚠ HF token geçersiz');
  } else if (data?.hasToken) {
    tokenBadge = h('span', { class: 'tag ok' }, '✓ HF token kayıtlı');
  } else {
    tokenBadge = h('span', { class: 'tag warn' }, 'HF token ayarlanmadı');
  }

  const tokenBox = h('div', { class: `token-box${showTokenInput ? '' : ' hidden'}` });
  if (showTokenInput) {
    const tokInput = h('input', {
      type: 'password',
      class: 'text-input small-input',
      placeholder: 'hf_... (boş kaydederseniz silinir)',
    }) as HTMLInputElement;
    tokInput.value = tokenDraft;
    tokInput.addEventListener('input', () => (tokenDraft = tokInput.value));
    const saveBtn = h(
      'button',
      {
        class: 'primary small',
        onclick: () => {
          showTokenInput = false;
          tokenDraft = '';
          vscode.postMessage({ type: 'saveTokenInline', token: tokInput.value });
        },
      },
      'Kaydet & Doğrula'
    );
    tokInput.addEventListener('keydown', (e) => e.key === 'Enter' && saveBtn.click());
    tokenBox.append(
      tokInput,
      saveBtn,
      h(
        'button',
        {
          class: 'secondary small',
          onclick: () => vscode.postMessage({ type: 'openTokenPage' }),
        },
        'HF Token Oluştur ↗'
      )
    );
    if (data?.hasToken) {
      tokenBox.append(
        h(
          'button',
          {
            class: 'danger small',
            onclick: () => {
              showTokenInput = false;
              tokenDraft = '';
              vscode.postMessage({ type: 'saveTokenInline', token: '' });
            },
          },
          'Sil'
        )
      );
    }
  }

  const selectStyle = 'width: auto; min-width: 100px; padding: 2px 6px; font-size: 0.88em;';
  const curIdle = data?.idleUnloadMinutes ?? 20;
  const idleSelect = h(
    'select',
    {
      class: 'text-input',
      style: selectStyle,
      onchange: (e: Event) => vscode.postMessage({ type: 'setIdleMinutes', minutes: Number((e.target as HTMLSelectElement).value) }),
    },
    ...[
      { v: 0, l: 'Kapalı' },
      { v: 10, l: '10 dk' },
      { v: 20, l: '20 dk' },
      { v: 30, l: '30 dk' },
      { v: 60, l: '60 dk' },
    ].map((opt) => h('option', { value: String(opt.v), ...(curIdle === opt.v ? { selected: 'selected' } : {}) }, opt.l))
  );

  const curCtx = data?.contextLength ?? 8192;
  const ctxSelect = h(
    'select',
    {
      class: 'text-input',
      style: selectStyle,
      onchange: (e: Event) => vscode.postMessage({ type: 'setContextLength', contextLength: Number((e.target as HTMLSelectElement).value) }),
    },
    ...[
      { v: 4096, l: '4K (4096)' },
      { v: 8192, l: '8K (8192)' },
      { v: 16384, l: '16K (16384)' },
      { v: 32768, l: '32K (32768)' },
    ].map((opt) => h('option', { value: String(opt.v), ...(curCtx === opt.v ? { selected: 'selected' } : {}) }, opt.l))
  );

  const curTemp = data?.temperature ?? 0.2;
  const tempSelect = h(
    'select',
    {
      class: 'text-input',
      style: selectStyle,
      onchange: (e: Event) => vscode.postMessage({ type: 'setTemperature', temperature: Number((e.target as HTMLSelectElement).value) }),
    },
    ...[
      { v: 0.0, l: '0.0 (Kesin)' },
      { v: 0.2, l: '0.2 (Dengeli)' },
      { v: 0.6, l: '0.6 (Yaratıcı)' },
      { v: 0.8, l: '0.8 (Serbest)' },
    ].map((opt) => h('option', { value: String(opt.v), ...(Math.abs(curTemp - opt.v) < 0.05 ? { selected: 'selected' } : {}) }, opt.l))
  );

  const curThink = data?.enableThinking !== false;
  const thinkSelect = h(
    'select',
    {
      class: 'text-input',
      style: selectStyle,
      onchange: (e: Event) => vscode.postMessage({ type: 'setEnableThinking', enableThinking: (e.target as HTMLSelectElement).value === 'true' }),
    },
    h('option', { value: 'true', ...(curThink ? { selected: 'selected' } : {}) }, 'Açık (<think>)'),
    h('option', { value: 'false', ...(!curThink ? { selected: 'selected' } : {}) }, 'Kapalı (Hızlı)')
  );

  const loadedBench = data?.loaded && data?.benchmarks?.[data.loaded];

  root.append(
    h(
      'div',
      { class: 'card gpu-card' },
      h(
        'div',
        { class: 'gpu-row' },
        icon('chip'),
        h(
          'b',
          {},
          g?.name ??
            (data?.backend === 'ready'
              ? 'GPU yok (CPU Modu)'
              : data?.backend === 'stopped'
                ? 'Yerel Motor Uykuda (0 MB RAM / VRAM)'
                : `Backend: ${data?.backend ?? '...'}`)
        ),
        data?.shared ? h('span', { class: 'tag ok' }, 'paylaşımlı motor') : null,
        h('span', { class: 'spacer' }),
        g ? h('span', { class: 'muted small' }, `torch ${g.torch} · CUDA ${g.cuda ?? '-'}`) : null
      ),
      g && g.total > 0 ? h('div', { class: 'bar big' }, h('div', { class: `fill ${pct > 90 ? 'bad' : ''}`, style: `width:${pct}%` })) : null,
      g
        ? h(
            'div',
            { class: 'muted small' },
            g.total > 0
              ? `VRAM ${g.usedText} / ${g.totalText}${g.ramTotalText ? ` · Sistem RAM ${g.ramTotalText} (Saf Python Tam GPU & Hibrit GPU+RAM destekli)` : ''}`
              : `VRAM yok · Sistem RAM ${g.ramTotalText ?? '-'} (Saf Python CPU+RAM modu)`
          )
        : h('div', { class: 'muted small' }, 'Motor kapalıyken kurulu modeller önbellekten listelenir. Model yüklediğinizde motor kendiliğinden başlar.'),
      h(
        'div',
        { class: 'row', style: 'margin-top: 6px; justify-content: space-between;' },
        h(
          'div',
          { class: 'row muted small' },
          data?.loaded
            ? `Yüklü model: ${data.loaded}${data.loadedDevice ? ` [${data.loadedDevice}]` : ''}`
            : data?.loading
              ? `Yükleniyor: ${data.loading} ${data.loadStatus ?? ''}`
              : 'Yüklü model yok (Yükle butonuna bastığınızda veya mesaj yazdığınızda yüklenir)',
          data?.loaded ? h('button', { class: 'link-btn', onclick: () => vscode.postMessage({ type: 'unload' }) }, 'boşalt') : null,
          data?.loaded
            ? h(
                'button',
                {
                  class: 'secondary small',
                  disabled: !!data.benchmarking,
                  title: 'Yüklü model üzerinde hız testi çalıştırır',
                  onclick: () => vscode.postMessage({ type: 'benchmark', id: data.loaded }),
                },
                icon('zap'),
                data.benchmarking === data.loaded ? 'Test ediliyor...' : 'Hız Testi'
              )
            : null,
          loadedBench ? h('span', { class: 'tag ok' }, `⚡ ${loadedBench.tokens_per_second} tok/sn · TTFT ${loadedBench.ttft_ms} ms`) : null
        )
      ),
      h(
        'div',
        { class: 'row muted small', style: 'margin-top: 8px; gap: 14px;' },
        h('span', { class: 'row' }, 'Bağlam:', ctxSelect),
        h('span', { class: 'row' }, 'Sıcaklık:', tempSelect),
        h('span', { class: 'row' }, 'Düşünme:', thinkSelect),
        h('span', { class: 'row' }, 'Oto. Kapatma:', idleSelect)
      ),
      h(
        'div',
        { class: 'row', style: 'margin-top: 6px; justify-content: space-between;' },
        data?.modelsDir
          ? h(
              'div',
              { class: 'muted small' },
              'Ana Klasör: ',
              h('a', { href: '#', class: 'link', onclick: (e: Event) => (e.preventDefault(), vscode.postMessage({ type: 'openFolder', path: data.modelsDir })) }, data.modelsDir),
              h('button', { class: 'link-btn', onclick: () => vscode.postMessage({ type: 'changeModelsDir' }) }, 'Değiştir')
            )
          : h('span'),
        h(
          'div',
          { class: 'row' },
          tokenBadge,
          h(
            'button',
            {
              class: 'secondary small',
              onclick: () => {
                showTokenInput = !showTokenInput;
                renderTop();
              },
            },
            showTokenInput ? 'Kapat' : data?.hasToken ? 'Token Değiştir' : 'HF Token Ayarla'
          )
        )
      ),
      tokenBox
    )
  );

  const jobs = (data?.jobs ?? []).filter((j: any) => j.status === 'running' || j.status === 'error' || j.status === 'paused');
  if (jobs.length) {
    root.append(
      h(
        'div',
        { class: 'card' },
        h('h3', {}, 'İndirmeler'),
        ...jobs.map((j: any) =>
          h(
            'div',
            { class: 'job-row' },
            h(
              'div',
              { class: 'job-main' },
              h('div', {}, j.label, ' ', h('span', { class: 'muted small' }, j.status === 'running' ? '' : j.status === 'paused' ? '(duraklatıldı)' : `(hata: ${j.error})`)),
              h('div', { class: 'bar' }, h('div', { class: 'fill', style: `width:${j.pct}%` })),
              h('div', { class: 'muted small' }, `${j.pct.toFixed(1)}% · ${j.text}`)
            ),
            j.status === 'running'
              ? h(
                  'div',
                  { class: 'row' },
                  h('button', { class: 'secondary small', onclick: () => vscode.postMessage({ type: 'cancelJob', id: j.id, pause: true }) }, icon('pause'), 'Duraklat'),
                  h('button', { class: 'secondary small', onclick: () => vscode.postMessage({ type: 'cancelJob', id: j.id, pause: false }) }, icon('close'), 'İptal')
                )
              : h(
                  'button',
                  {
                    class: 'secondary small',
                    onclick: () =>
                      j.source === 'url' && j.url
                        ? vscode.postMessage({ type: 'downloadUrl', url: j.url, name: j.name, sha256: j.sha256 })
                        : vscode.postMessage({ type: 'download', id: j.repo_id ?? j.label }),
                  },
                  'Devam et'
                )
          )
        )
      )
    );
  }
}

function renderBottom() {
  const root = bottom;
  root.replaceChildren();
  root.append(
    h(
      'div',
      { class: 'tabs' },
      ...TABS.map((t) =>
        h(
          'button',
          {
            class: `tab${tab === t.id ? ' active' : ''}`,
            onclick: () => {
              tab = t.id;
              saveState({ tab });
              if (t.id === 'recommended' && !data?.recommended && data?.backend === 'stopped') {
                vscode.postMessage({ type: 'wakeBackend' });
              }
              render();
            },
          },
          t.label
        )
      )
    )
  );
  if (error) {
    root.append(h('div', { class: 'notice error' }, error));
  }
  const body = h('div', { class: 'tab-body' });
  root.append(body);
  if (!data) {
    body.append(h('p', { class: 'muted' }, 'Yükleniyor...'));
    return;
  }
  if (tab === 'local') {
    renderLocal(body);
  } else if (tab === 'recommended') {
    renderRecommended(body);
  } else if (tab === 'search') {
    renderSearch(body);
  } else {
    renderUrl(body);
  }
}

function renderLocal(body: HTMLElement) {
  body.append(
    h(
      'p',
      { class: 'muted small' },
      'Ana model klasörünüz, Hugging Face önbelleğiniz (~/.cache/huggingface/hub) ve diğer sürücülerden bağladığınız modeller kopyalanmadan doğrudan listelenir (motor uykudayken bile önbellekten gösterilir).'
    )
  );
  if (!data.local.length) {
    body.append(
      h(
        'p',
        { class: 'muted' },
        'Henüz indirilmiş veya bağlanmış model yok. "Önerilenler" sekmesinden indirebilir ya da "+ Harici Diskten Model Bağla" butonunu kullanabilirsiniz.'
      )
    );
    return;
  }
  for (const m of data.local) {
    const isLoaded = data.loaded === m.id;
    const isDefault = data.defaultModel === m.id;
    const isLinkedDisk = m.sourceTag === 'harici disk';
    const bench = data.benchmarks?.[m.id];
    const isBenchmarking = data.benchmarking === m.id;
    body.append(
      h(
        'div',
        { class: 'card model-card' },
        h(
          'div',
          { class: 'model-main' },
          h(
            'div',
            { class: 'model-name' },
            m.name,
            isLoaded ? h('span', { class: 'tag ok' }, 'yüklü') : null,
            isDefault ? h('span', { class: 'tag' }, 'varsayılan') : null,
            m.isMoe ? h('span', { class: 'tag ok' }, `🧠 ${m.moeLabel ?? 'MoE'}`) : h('span', { class: 'tag' }, `🔷 ${m.archLabel ?? 'Yoğun (Dense)'}`),
            ...(m.capabilities ?? []).map((cap: string) => h('span', { class: 'tag ok' }, cap)),
            m.sourceTag ? h('span', { class: 'tag warn' }, m.sourceTag) : null,
            m.gguf ? h('span', { class: 'tag ok' }, 'GGUF') : null,
            m.incomplete ? h('span', { class: 'tag warn' }, m.progress != null ? `indiriliyor %${m.progress.toFixed(1)}` : 'eksik') : null,
            !m.gguf && m.preQuantized ? h('span', { class: 'tag' }, 'önceden quantize') : null,
            bench
              ? h(
                  'span',
                  { class: 'tag ok', title: `${bench.tokens} token (${bench.seconds} sn) · Cihaz: ${bench.device}` },
                  `⚡ ${bench.tokens_per_second} tok/sn · TTFT ${bench.ttft_ms} ms${bench.vramText ? ' · VRAM ' + bench.vramText : ''}`
                )
              : null
          ),
          h('div', { class: 'muted small' }, `${m.id}${isLinkedDisk ? ' · ' + m.path : ''}`),
          h(
            'div',
            { class: 'meta' },
            m.incomplete && m.totalText ? `İndirilen ${m.size} / ${m.totalText}` : `Boyut ${m.size}`,
            ' · ',
            `${m.params} parametre`,
            ' · ',
            `~${m.vram} bellek (${m.gguf ? 'GGUF' : data.quantization}) `,
            h('span', { class: `fit fit-${fitClass(m.fit)}` }, m.fit)
          ),
          m.note ? h('div', { class: 'muted small', style: 'margin-top: 3px;' }, m.note) : null,
          m.recommendedSettings ? h('div', { class: 'compat-msg compat-ok' }, `💡 ${m.recommendedSettings}`) : null,
          m.incomplete && m.progress != null ? h('div', { class: 'bar big' }, h('div', { class: 'fill', style: `width:${m.progress}%` })) : null
        ),
        h(
          'div',
          { class: 'model-actions' },
          !isDefault ? h('button', { class: 'secondary small', onclick: () => vscode.postMessage({ type: 'setDefault', id: m.id }) }, 'Varsayılan yap') : null,
          h(
            'button',
            {
              class: 'secondary small',
              disabled: !!data.loading || !!data.benchmarking || m.incomplete,
              title: 'Modeli yükleyip hız ve gecikme (TTFT) testi yapar',
              onclick: () => vscode.postMessage({ type: 'benchmark', id: m.id }),
            },
            icon('zap'),
            isBenchmarking ? 'Test ediliyor...' : 'Hız Testi'
          ),
          isLoaded
            ? h('button', { class: 'secondary small', onclick: () => vscode.postMessage({ type: 'unload' }) }, 'Boşalt')
            : h('button', { class: 'primary small', disabled: !!data.loading || m.incomplete, onclick: () => vscode.postMessage({ type: 'load', id: m.id }) }, 'Yükle'),
          h('button', { class: 'danger small', onclick: () => vscode.postMessage({ type: 'delete', id: m.id }) }, isLinkedDisk ? 'Bağlantıyı Kaldır' : 'Sil')
        )
      )
    );
  }
}

function renderRecommended(body: HTMLElement) {
  if (!data?.recommended && data?.backend === 'stopped') {
    body.append(
      h('p', { class: 'muted' }, 'Donanımınıza özel önerileri hesaplamak için yerel motoru başlatın:'),
      h('button', { class: 'primary small', onclick: () => vscode.postMessage({ type: 'wakeBackend' }) }, icon('play'), 'Motoru Başlat')
    );
    return;
  }
  const g = data?.gpu;
  const hwDesc = g && g.total > 0 ? `${g.name} (${g.totalText} VRAM${g.ramTotalText ? ' + ' + g.ramTotalText + ' Sistem RAM' : ''})` : `Mevcut sisteminiz (${g?.ramTotalText ?? 'CPU + RAM'})`;

  const filterBar = h(
    'div',
    { class: 'filter-bar' },
    h('span', { class: 'muted small' }, 'Filtre:'),
    ...(
      [
        { id: 'all', label: 'Tümü' },
        { id: 'fit', label: "Tamamen GPU'ma Sığanlar" },
        { id: 'moe', label: '🧠 MoE (Uzman Karışımı)' },
        { id: 'hybrid', label: '⚡ Hibrit (GPU + RAM Offload)' },
        { id: 'tools', label: 'Ajan / Araç Destekli' },
      ] as const
    ).map((f) =>
      h(
        'button',
        {
          class: `${recFilter === f.id ? 'primary' : 'secondary'} small`,
          onclick: () => {
            recFilter = f.id;
            saveState({ recFilter });
            renderBottom();
          },
        },
        f.label
      )
    )
  );
  body.append(
    h(
      'p',
      { class: 'muted small' },
      `Donanımınız (${hwDesc}) analiz edilerek her model için en uygun hassasiyet (4-bit / 8-bit / bf16 / GGUF), bağlam uzunluğu, mimari (Yoğun/Dense veya MoE) ve çalışma modu aşağıda otomatik önerilmiştir.`
    ),
    filterBar
  );

  const items = (data.recommended ?? []).filter((r: any) => {
    if (recFilter === 'moe') {
      return !!r.isMoe;
    }
    if (recFilter === 'hybrid') {
      return !!r.gguf || (r.fit && r.fit.startsWith('hibrit'));
    }
    if (recFilter === 'fit') {
      return r.fit === 'uygun' || r.fit === 'zor';
    }
    if (recFilter === 'tools') {
      return !!r.tools;
    }
    return true;
  });

  const groups = new Map<string, any[]>();
  for (const r of items) {
    const cat = r.category ?? 'Diğer';
    if (!groups.has(cat)) {
      groups.set(cat, []);
    }
    groups.get(cat)!.push(r);
  }

  for (const [cat, list] of groups.entries()) {
    body.append(h('div', { class: 'cat-title' }, cat));
    for (const r of list) {
      body.append(
        h(
          'div',
          { class: 'card model-card' },
          h(
            'div',
            { class: 'model-main' },
            h(
              'div',
              { class: 'model-name' },
              r.name,
              r.installed ? h('span', { class: 'tag ok' }, 'indirildi') : null,
              r.isMoe ? h('span', { class: 'tag ok' }, `🧠 ${r.moeLabel ?? 'MoE'}`) : h('span', { class: 'tag' }, `🔷 ${r.archLabel ?? 'Yoğun (Dense)'}`),
              ...(r.capabilities ?? []).map((cap: string) => h('span', { class: 'tag ok' }, cap)),
              r.gguf ? h('span', { class: 'tag ok' }, 'GGUF') : null,
              r.params ? h('span', { class: 'tag' }, r.params) : null,
              r.gated ? h('span', { class: 'tag warn' }, 'HF token gerekir') : null
            ),
            h('div', { class: 'muted small' }, r.id),
            r.note ? h('div', { class: 'muted small', style: 'margin-top: 3px;' }, r.note) : null,
            r.recommendedSettings ? h('div', { class: 'compat-msg compat-ok' }, `💡 Sisteminiz için — ${r.recommendedSettings}`) : null,
            h('div', { class: 'meta' }, `İndirme ~${r.size}`, ' · ', `~${r.vram} bellek `, h('span', { class: `fit fit-${fitClass(r.fit)}` }, r.fit))
          ),
          h(
            'div',
            { class: 'model-actions' },
            r.installed
              ? h('button', { class: 'secondary small', onclick: () => vscode.postMessage({ type: 'load', id: r.id }) }, 'Yükle')
              : h('button', { class: 'primary small', onclick: () => vscode.postMessage({ type: 'download', id: r.id }) }, icon('download'), 'İndir')
          )
        )
      );
    }
  }
}

function renderSearch(body: HTMLElement) {
  const input = h('input', {
    class: 'text-input',
    placeholder: 'örn. Qwen3-30B-A3B, Qwen2.5-Coder, DeepSeek-R1, Llama-3.2, Gemma-3',
    value: (vscode.getState() ?? {}).q ?? '',
  }) as HTMLInputElement;
  const go = (qOverride?: string) => {
    if (typeof qOverride === 'string') {
      input.value = qOverride;
    }
    searching = true;
    error = '';
    saveState({ tab, q: input.value });
    vscode.postMessage({ type: 'search', q: input.value });
    render();
  };
  input.addEventListener('keydown', (e) => e.key === 'Enter' && go());

  const quickTags = ['Qwen3-30B-A3B', 'Qwen2.5-Coder', 'Qwen3', 'DeepSeek-R1-Distill', 'Llama-3.2-Instruct', 'Phi-4', 'Gemma-3'];
  const toggleHide = h('input', {
    type: 'checkbox',
    checked: hideIncompatible ? 'checked' : undefined,
    onchange: (e: Event) => {
      hideIncompatible = (e.target as HTMLInputElement).checked;
      saveState({ hideIncompatible });
      renderBottom();
    },
  });

  body.append(
    h('div', { class: 'row' }, input, h('button', { class: 'primary', onclick: () => go() }, 'Ara')),
    h(
      'div',
      { class: 'filter-bar' },
      h('span', { class: 'muted small' }, 'Hızlı ara:'),
      ...quickTags.map((qt) => h('button', { class: 'secondary small', onclick: () => go(qt) }, qt)),
      h('span', { class: 'spacer' }),
      h('label', { class: 'check-label muted small' }, toggleHide, ' Uyumsuz formatları gizle (MLX / EXL2 / ONNX)')
    ),
    h(
      'p',
      { class: 'muted small' },
      'Arama sonuçları sisteminizdeki ekran kartı VRAM ve Sistem RAM miktarına göre otomatik analiz edilir; mimari (Yoğun/Dense veya MoE) ve önerilen çalışma ayarları kart üzerinde gösterilir.'
    )
  );

  if (searching) {
    body.append(h('p', { class: 'muted' }, 'Hugging Face üzerinde aranıyor...'));
  }

  const allResults = searchResults ?? [];
  const visible = hideIncompatible ? allResults.filter((r) => r.compat !== 'bad') : allResults;
  const hiddenCount = allResults.length - visible.length;

  if (hiddenCount > 0) {
    body.append(h('p', { class: 'muted small' }, `${hiddenCount} adet uyumsuz model (MLX / EXL2 / ONNX) gizlendi. Görmek için üstteki kutucuğun işaretini kaldırabilirsiniz.`));
  }

  for (const r of visible) {
    const compatBadgeClass = r.compat === 'ok' ? 'ok' : r.compat === 'warn' ? 'warn' : 'bad';
    body.append(
      h(
        'div',
        { class: `card model-card compat-card-${r.compat ?? 'warn'}` },
        h(
          'div',
          { class: 'model-main' },
          h(
            'div',
            { class: 'model-name' },
            r.id,
            h('span', { class: `tag ${compatBadgeClass}` }, r.compat_label ?? 'Kontrol Edin'),
            r.is_moe ? h('span', { class: 'tag ok' }, `🧠 ${r.moe_label ?? 'MoE'}`) : h('span', { class: 'tag' }, `🔷 ${r.arch_label ?? 'Yoğun (Dense)'}`),
            ...(r.capabilities ?? []).map((cap: string) => h('span', { class: 'tag ok' }, cap)),
            r.params_b ? h('span', { class: 'tag' }, `~${r.params_b}B`) : null,
            r.vramText ? h('span', { class: `fit fit-${fitClass(r.fit)}` }, `~${r.vramText} · ${r.fit}`) : null,
            r.gated ? h('span', { class: 'tag warn' }, 'gated (HF token)') : null
          ),
          r.note ? h('div', { class: 'muted small', style: 'margin-top: 3px;' }, r.note) : null,
          r.compat_reason ? h('div', { class: `compat-msg compat-${r.compat}` }, r.compat_reason) : null,
          h('div', { class: 'muted small' }, `⬇ ${(r.downloads ?? 0).toLocaleString('tr-TR')} · ♥ ${r.likes ?? 0} · ${(r.tags ?? []).join(', ')}`)
        ),
        h(
          'div',
          { class: 'model-actions' },
          h(
            'button',
            {
              class: `${r.compat === 'bad' ? 'secondary' : 'primary'} small`,
              disabled: r.compat === 'bad',
              title: r.compat === 'bad' ? r.compat_reason : 'Modeli indir',
              onclick: () => vscode.postMessage({ type: 'download', id: r.id }),
            },
            icon('download'),
            r.compat === 'bad' ? 'Uyumsuz' : 'İndir'
          )
        )
      )
    );
  }
  if (searchResults && !visible.length && !searching) {
    body.append(h('p', { class: 'muted' }, 'Eşleşen uyumlu model bulunamadı.'));
  }
}

function renderUrl(body: HTMLElement) {
  const url = h('input', { class: 'text-input', placeholder: 'https://... (doğrudan .gguf / .safetensors linki, .zip ya da huggingface.co/<org>/<model>)' }) as HTMLInputElement;
  const name = h('input', { class: 'text-input', placeholder: 'Klasör adı (örn. benim-modelim)' }) as HTMLInputElement;
  const sha = h('input', { class: 'text-input', placeholder: 'SHA256 (isteğe bağlı, doğrulama için)' }) as HTMLInputElement;
  body.append(
    h(
      'p',
      { class: 'muted small' },
      'Doğrudan bir .gguf dosya linki, Hugging Face repo adresi (örn. Qwen/Qwen3-30B-A3B-GGUF:q4_k_m) veya .safetensors dosyaları verebilirsiniz. Yarım kalan indirmeler kaldığı yerden devam eder.'
    ),
    h('label', {}, 'Link veya Repo ID'),
    url,
    h('label', {}, 'Klasör adı'),
    name,
    h('label', {}, 'SHA256'),
    sha,
    h(
      'div',
      { class: 'row' },
      h(
        'button',
        {
          class: 'primary',
          onclick: () => {
            const u = url.value.trim();
            if (!u) {
              return;
            }
            const hf = u.match(/huggingface\.co\/([^/?#]+\/[^/?#]+)/i);
            if (hf && !/\/(resolve|file)\//i.test(u)) {
              vscode.postMessage({ type: 'download', id: hf[1] });
            } else if (!/^https?:\/\//i.test(u) && u.includes('/')) {
              vscode.postMessage({ type: 'download', id: u });
            } else {
              vscode.postMessage({ type: 'downloadUrl', url: u, name: name.value.trim(), sha256: sha.value.trim() });
            }
          },
        },
        icon('download'),
        'İndir'
      )
    )
  );
}

window.addEventListener('message', (ev) => {
  const m = ev.data;
  if (m.type === 'data') {
    const first = !data;
    data = {
      ...(data ?? {}),
      ...m,
      recommended: m.recommended ?? data?.recommended,
      hfUser: m.hfUser ?? data?.hfUser,
      benchmarks: m.benchmarks ?? data?.benchmarks,
    };
    const active = document.activeElement;
    const typing = !!active && top.contains(active) && active.tagName === 'INPUT' && (active as HTMLInputElement).type === 'password';
    if (!typing) {
      renderTop();
    }
    if (first || tab === 'local' || tab === 'recommended') {
      renderBottom();
    }
  } else if (m.type === 'searchResults') {
    searching = false;
    searchResults = m.items;
    render();
  } else if (m.type === 'error') {
    searching = false;
    error = m.message;
    render();
  }
});

render();
vscode.postMessage({ type: 'ready' });
