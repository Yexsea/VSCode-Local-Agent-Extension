import { h, icon, renderMarkdown, vscode } from './common';

type Att = { kind: string; label: string; path?: string; text?: string; startLine?: number };

interface TelemetryBadge {
  tps?: number | null;
  ttft?: number | null;
  tokens?: number;
  seconds?: number;
  vram?: string | null;
  cached?: string | null;
  text: string;
}

interface State {
  backend: string;
  shared?: boolean;
  error?: string;
  gpu: string | null;
  vram: string | null;
  loaded: { id: string; quantization: string } | null;
  defaultModel?: string | null;
  loading: string | null;
  loadStatus: string;
  models: { id: string; name: string; size: string; fit: string; incomplete: boolean; progress: number | null; quants: Record<string, { vram: string; fit: string }> }[];
  mode: 'ask' | 'edit' | 'agent';
  busy: boolean;
  quantization: string;
  contextLength?: number;
  temperature?: number;
  enableThinking?: boolean;
  slash: { name: string; description: string }[];
  jobs: { id: string; label: string; pct: number }[];
}

const MODES = [
  { id: 'ask', label: 'Sor', desc: 'Sadece sohbet, dosyalara dokunmaz' },
  { id: 'edit', label: 'Düzenle', desc: 'Açık dosyayı okur ve düzenler' },
  { id: 'agent', label: 'Ajan', desc: 'Dosya okur/yazar, komut çalıştırır' },
] as const;

let state: State | undefined;
let attachments: Att[] = [];
let activeEditor: { label: string; path: string } | null = null;
let activeDismissed: string | null = null;
let recommended: any[] | null = null;
let hasMessages = false;

const root = document.getElementById('app')!;
const iconUrl = root.dataset.icon!;

// ------------------------------------------------------------------ iskelet
const messages = h('div', { class: 'messages' });
const empty = h('div', { class: 'empty' });
const textarea = h('textarea', { class: 'input', rows: '1', placeholder: 'Bir şey sor, @ ile bağlam ekle, / komutlar için' }) as HTMLTextAreaElement;
const chipsEl = h('div', { class: 'chips' });
const addBtn = h('button', { class: 'icon-btn', title: 'Bağlam ekle (dosya, seçim, problemler)', onclick: () => vscode.postMessage({ type: 'addContext' }) }, icon('plus'));
const modeBtn = h('button', { class: 'pill-btn', title: 'Çalışma Modu (Sor / Düzenle / Ajan)' });
const modelBtn = h('button', { class: 'pill-btn model-btn', title: 'Model Seçimi' });
const quantBtn = h('button', { class: 'pill-btn', title: 'Hassasiyet (Quantization)' });
const ctxBtn = h('button', { class: 'pill-btn', title: 'Bağlam Penceresi (Context Length)' });
const tempBtn = h('button', { class: 'pill-btn', title: 'Örnekleme Sıcaklığı (Temperature)' });
const thinkBtn = h('button', { class: 'pill-btn', title: 'Düşünme Modu (<think>) Aç / Kapat' });
const powerBtn = h('button', { class: 'pill-btn power-btn', title: 'Yerel Motoru Başlat / Kapat' });
const sendBtn = h('button', { class: 'send-btn', title: 'Gönder (Enter)' }, icon('send'));
const speedEl = h('span', { class: 'speed hidden', title: 'Üretim hızı (token/saniye)' });
const popup = h('div', { class: 'popup hidden' });
const menu = h('div', { class: 'menu hidden' });
const statsEl = h('span', { class: 'stats' });
const banner = h('div', { class: 'banner hidden' });

const settingsBar = h('div', { class: 'settings-bar' }, modelBtn, quantBtn, ctxBtn, tempBtn, thinkBtn, h('span', { class: 'spacer' }), powerBtn);

const composer = h(
  'div',
  { class: 'composer' },
  popup,
  menu,
  h('div', { class: 'input-box' }, textarea, h('div', { class: 'toolbar' }, addBtn, chipsEl, h('span', { class: 'spacer' }), modeBtn, speedEl, sendBtn)),
  settingsBar,
  h('div', { class: 'footer' }, statsEl, h('span', { class: 'spacer' }), h('span', { class: 'disclaimer' }, 'Yapay zeka hata yapabilir. Üretilen kodu kontrol et.'))
);
root.append(h('div', { class: 'chat' }, banner, messages, composer));
messages.append(empty);

const saved = vscode.getState() ?? {};
textarea.value = saved.draft ?? '';

// ------------------------------------------------------------------ boş durum / sihirbaz
function renderEmpty() {
  empty.replaceChildren();
  empty.classList.toggle('hidden', hasMessages);
  if (hasMessages) {
    return;
  }
  empty.append(h('img', { class: 'logo', src: iconUrl, alt: '' }), h('div', { class: 'title' }, 'Yerel Ajan'));
  const s = state;
  if (!s || s.backend === 'starting') {
    empty.append(h('p', { class: 'muted' }, 'Yerel motor başlatılıyor... (ilk açılış birkaç saniye sürebilir)'));
    return;
  }
  if (s.backend === 'stopped') {
    empty.append(
      h('p', { class: 'muted center' }, 'Yerel motor uykuda — şu anda RAM ya da GPU belleği kullanmıyor.'),
      h('button', { class: 'primary small', onclick: () => vscode.postMessage({ type: 'wake' }) }, icon('play'), 'Motoru Şimdi Başlat')
    );
    if (s.models.length) {
      empty.append(h('p', { class: 'muted small', style: 'margin-top: 8px;' }, 'Kurulu modelleriniz (önbellek — seçtiğinizde motor uyanıp modeli yükler):'));
      const list = h('div', { class: 'wizard' });
      for (const m of s.models) {
        const isDef = s.defaultModel === m.id;
        list.append(
          h(
            'div',
            { class: 'wiz-item' },
            h(
              'div',
              { class: 'wiz-main' },
              h('div', { class: 'wiz-name' }, m.name, isDef ? h('span', { class: 'tag' }, 'varsayılan') : null),
              h('div', { class: 'muted small' }, `${m.size} · ${m.id}`)
            ),
            m.fit && m.fit !== 'hazır' ? h('span', { class: `fit fit-${fitClass(m.fit)}` }, m.fit) : null,
            h('button', { class: 'secondary small', disabled: m.incomplete, onclick: () => vscode.postMessage({ type: 'loadModel', id: m.id }) }, 'Yükle')
          )
        );
      }
      empty.append(list);
    }
    return;
  }
  if (s.backend === 'needsSetup' || s.backend === 'settingUp') {
    empty.append(
      h('p', {}, 'Modelleri ekran kartında çalıştırmak için Python ortamı (PyTorch CUDA + transformers) kurulmalı.'),
      s.backend === 'settingUp' ? h('p', { class: 'muted' }, 'Kurulum sürüyor... (bildirimlerden takip edebilirsiniz)') : h('button', { class: 'primary', onclick: () => vscode.postMessage({ type: 'setup' }) }, 'Ortamı Kur')
    );
    return;
  }
  if (s.backend === 'error') {
    empty.append(
      h('p', { class: 'error-text' }, s.error ?? 'Backend hatası'),
      h('div', { class: 'row' }, h('button', { class: 'primary', onclick: () => vscode.postMessage({ type: 'restart' }) }, 'Yeniden Başlat'), h('button', { class: 'secondary', onclick: () => vscode.postMessage({ type: 'logs' }) }, 'Loglar'))
    );
    return;
  }
  if (!s.models.length) {
    empty.append(h('p', {}, 'Hangi yerel modeli kullanmak istersin?'), h('p', { class: 'muted small' }, `GPU: ${s.gpu ?? 'yok'} · ${s.vram ?? ''} · quantization: ${s.quantization}`));
    const list = h('div', { class: 'wizard' });
    for (const r of (recommended ?? []).slice(0, 6)) {
      list.append(
        h(
          'div',
          { class: 'wiz-item' },
          h('div', { class: 'wiz-main' }, h('div', { class: 'wiz-name' }, r.name, r.gated ? h('span', { class: 'tag' }, 'token') : null), h('div', { class: 'muted small' }, `${r.size} indirme · ~${r.vram} bellek${r.note ? ' · ' + r.note : ''}`)),
          h('span', { class: `fit fit-${fitClass(r.fit)}` }, r.fit),
          h('button', { class: 'secondary small', onclick: () => vscode.postMessage({ type: 'download', id: r.id }) }, icon('download'), 'İndir')
        )
      );
    }
    if (!recommended) {
      list.append(h('p', { class: 'muted' }, 'Öneriler yükleniyor...'));
    }
    empty.append(
      list,
      h('div', { class: 'row' }, h('button', { class: 'secondary', onclick: () => vscode.postMessage({ type: 'downloadPrompt' }) }, 'Hugging Face / URL ile indir...'), h('button', { class: 'secondary', onclick: () => vscode.postMessage({ type: 'openManager' }) }, 'Model yöneticisi (tüm öneriler)'))
    );
    return;
  }
  if (!s.loaded && !s.loading) {
    empty.append(h('p', {}, "Bir modeli GPU'ya yükleyin ya da doğrudan mesaj yazın (mesaj yazdığınızda varsayılan model otomatik yüklenir):"));
    const list = h('div', { class: 'wizard' });
    for (const m of s.models) {
      const isDef = s.defaultModel === m.id;
      list.append(
        h(
          'div',
          { class: 'wiz-item' },
          h('div', { class: 'wiz-main' }, h('div', { class: 'wiz-name' }, m.name, isDef ? h('span', { class: 'tag' }, 'varsayılan') : null), h('div', { class: 'muted small' }, `${m.size} · ${m.id}`)),
          h('span', { class: `fit fit-${fitClass(m.fit)}` }, m.fit),
          h('button', { class: 'primary small', disabled: m.incomplete, onclick: () => vscode.postMessage({ type: 'loadModel', id: m.id }) }, 'Yükle')
        )
      );
    }
    empty.append(list);
    return;
  }
  if (s.loading) {
    empty.append(h('p', { class: 'muted' }, `${short(s.loading)} ${s.loadStatus || 'yükleniyor...'}`));
    return;
  }
  empty.append(h('p', { class: 'muted center' }, 'Ne yapalım? Bu kod tabanı hakkında sor ya da kod yazmaya başlayalım.'));
}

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

function short(id: string) {
  return id.split('/').pop() ?? id;
}

// ------------------------------------------------------------------ alt çubuk ve ayrık ayar düğmeleri
function renderToolbar() {
  const s = state;
  const mode = MODES.find((m) => m.id === (s?.mode ?? 'agent'))!;
  modeBtn.replaceChildren(h('span', {}, mode.label), icon('chevron'));

  // 1) Model Düğmesi (yalnızca model)
  let label = 'Model seç';
  if (s?.loading) {
    label = `${short(s.loading)} · yükleniyor`;
  } else if (s?.loaded) {
    label = `${short(s.loaded.id)}`;
  } else if (s?.models.length) {
    const ready = s.models.filter((m) => !m.incomplete);
    const def = ready.find((m) => m.id === s.defaultModel) ?? ready[0];
    if (def) {
      label = `${short(def.id)} · ${s.backend === 'stopped' ? 'uykuda' : 'beklemede'}`;
    }
  } else if (s?.backend === 'stopped') {
    label = s.defaultModel ? `${short(s.defaultModel)} · uykuda` : 'Model seç';
  } else if (s?.backend === 'starting') {
    label = 'Motor başlatılıyor';
  } else if (s && !s.models.length) {
    label = 'Model indir';
  }
  modelBtn.replaceChildren(s?.loading ? h('span', { class: 'spinner' }) : icon('chip'), h('span', { class: 'ellipsis' }, label), icon('chevron'));

  // 1b) Ayrı Hassasiyet (Quantization) Düğmesi
  const curQuant = s?.loaded?.quantization ?? s?.quantization ?? '4bit';
  const quantLabel = curQuant === 'none' ? 'bf16' : curQuant;
  quantBtn.replaceChildren(h('span', {}, quantLabel), icon('chevron'));

  // 2) Ayrı Bağlam (Context) Düğmesi
  const ctxVal = s?.contextLength ?? 8192;
  const ctxShort = ctxVal >= 1024 ? `${Math.round(ctxVal / 1024)}K` : String(ctxVal);
  ctxBtn.replaceChildren(icon('layers'), h('span', {}, `Bağlam: ${ctxShort}`), icon('chevron'));

  // 3) Ayrı Sıcaklık (Temperature) Düğmesi
  const tempVal = s?.temperature ?? 0.2;
  tempBtn.replaceChildren(icon('thermo'), h('span', {}, `Sıcaklık: ${tempVal.toFixed(1)}`), icon('chevron'));

  // 4) Ayrı Düşünme (<think>) Anahtarı
  const thinkOn = s?.enableThinking !== false;
  thinkBtn.classList.toggle('active-pill', thinkOn);
  thinkBtn.replaceChildren(icon('brain'), h('span', {}, thinkOn ? 'Düşün: Açık' : 'Düşün: Kapalı'));

  // 5) Ayrı Motor Başlat / Kapat Düğmesi
  const isRunning = s?.backend === 'ready' || s?.backend === 'starting';
  powerBtn.classList.toggle('running', s?.backend === 'ready');
  if (s?.backend === 'starting') {
    powerBtn.replaceChildren(h('span', { class: 'spinner' }), h('span', {}, 'Başlıyor'));
    powerBtn.title = 'Yerel motor başlatılıyor — durdurmak için tıklayın';
  } else if (isRunning) {
    powerBtn.replaceChildren(h('span', { class: 'dot ok' }), h('span', {}, 'Kapat'));
    powerBtn.title = `Yerel motor açık${s?.shared ? ' (paylaşımlı)' : ''} — kapatıp belleği boşaltmak için tıklayın`;
  } else {
    powerBtn.replaceChildren(icon('power'), h('span', {}, 'Başlat'));
    powerBtn.title = 'Yerel motor uykuda (0 MB RAM) — başlatmak için tıklayın';
  }

  const busy = !!s?.busy;
  if (busy && s?.backend === 'starting') {
    statsEl.textContent = 'Yerel motor başlatılıyor…';
  } else if (busy && s?.loading) {
    statsEl.textContent = `${short(s.loading)} ${s.loadStatus || 'yükleniyor…'}`;
  } else if (/başlatılıyor…$|yükleniyor|Yükleniyor/.test(statsEl.textContent ?? '') && !s?.loading && s?.backend !== 'starting') {
    statsEl.textContent = '';
  }
  sendBtn.replaceChildren(icon(busy ? 'stop' : 'send'));
  sendBtn.title = busy ? 'Durdur' : 'Gönder (Enter)';
  sendBtn.classList.toggle('busy', busy);

  chipsEl.replaceChildren();
  if (activeEditor && activeDismissed !== activeEditor.path && !attachments.some((a) => a.path === activeEditor!.path)) {
    chipsEl.append(
      chip(
        activeEditor.label.split(/[\\/]/).pop()!,
        activeEditor.label,
        () => {
          activeDismissed = activeEditor!.path;
          renderToolbar();
        },
        true
      )
    );
  }
  attachments.forEach((a, i) =>
    chipsEl.append(
      chip(a.kind === 'file' ? a.label.split(/[\\/]/).pop()! : '@' + a.label, a.label, () => {
        attachments.splice(i, 1);
        renderToolbar();
      })
    )
  );

  const jobs = s?.jobs ?? [];
  if (jobs.length) {
    banner.classList.remove('hidden');
    banner.replaceChildren(
      ...jobs.map((j) =>
        h(
          'div',
          { class: 'job' },
          icon('download'),
          h('span', { class: 'ellipsis' }, short(j.label)),
          h('div', { class: 'bar' }, h('div', { class: 'fill', style: `width:${j.pct}%` })),
          h('span', {}, `${j.pct}%`),
          h(
            'button',
            { class: 'icon-btn small', title: 'İndirmeyi duraklat (sonra kaldığı yerden devam eder)', onclick: () => vscode.postMessage({ type: 'cancelJob', id: j.id, pause: true }) },
            icon('pause')
          ),
          h(
            'button',
            { class: 'icon-btn small', title: 'İndirmeyi iptal et ve yarım dosyayı temizle', onclick: () => vscode.postMessage({ type: 'cancelJob', id: j.id, pause: false }) },
            icon('close')
          )
        )
      )
    );
  } else {
    banner.classList.add('hidden');
  }
}

function chip(text: string, title: string, onRemove: () => void, ghost = false) {
  return h('span', { class: `chip${ghost ? ' ghost' : ''}`, title }, icon('file'), h('span', { class: 'ellipsis' }, text), h('button', { class: 'chip-x', title: 'Kaldır', onclick: onRemove }, icon('close')));
}

let openMenuAnchor: HTMLElement | null = null;

function openMenu(anchor: HTMLElement, items: { label: string; desc?: string; checked?: boolean; onClick: () => void; separator?: boolean }[]) {
  if (!menu.classList.contains('hidden') && openMenuAnchor === anchor) {
    closeMenu();
    return;
  }
  openMenuAnchor = anchor;
  menu.replaceChildren(
    ...items.map((it) =>
      it.separator
        ? h('div', { class: 'menu-sep' })
        : h(
            'div',
            {
              class: 'menu-item',
              onclick: () => {
                closeMenu();
                it.onClick();
              },
            },
            h('span', { class: 'menu-check' }, it.checked ? icon('check') : ''),
            h('div', {}, h('div', {}, it.label), it.desc ? h('div', { class: 'muted small' }, it.desc) : null)
          )
    )
  );
  menu.style.left = '8px';
  menu.style.right = 'auto';
  menu.classList.remove('hidden');
  const r = anchor.getBoundingClientRect();
  const cr = composer.getBoundingClientRect();
  const mw = menu.offsetWidth || 220;
  const desiredLeft = r.left - cr.left;
  const maxLeft = Math.max(8, cr.width - mw - 8);
  const clampedLeft = Math.max(8, Math.min(desiredLeft, maxLeft));
  menu.style.left = `${clampedLeft}px`;
}

function closeMenu() {
  menu.classList.add('hidden');
  openMenuAnchor = null;
}

const MENU_ANCHORS = [modeBtn, modelBtn, quantBtn, ctxBtn, tempBtn];
document.addEventListener('click', (e) => {
  const target = e.target as Node;
  if (!menu.contains(target) && !MENU_ANCHORS.some((b) => b === target || b.contains(target))) {
    closeMenu();
  }
  if (!popup.contains(target) && target !== textarea) {
    closePopup();
  }
});

modeBtn.addEventListener('click', () =>
  openMenu(
    modeBtn,
    MODES.map((m) => ({ label: m.label, desc: m.desc, checked: state?.mode === m.id, onClick: () => vscode.postMessage({ type: 'setMode', mode: m.id }) }))
  )
);

// Yalnızca Model Menüsü
modelBtn.addEventListener('click', () => {
  const s = state;
  const isSleeping = s?.backend === 'stopped';
  const items: any[] = (s?.models ?? []).map((m) => ({
    label: m.name + (m.incomplete ? (m.progress != null ? ` (indiriliyor %${Math.round(m.progress)})` : ' (eksik)') : ''),
    desc: `${m.size} · ${m.fit}${isSleeping ? ' · seçince motor uyanır' : ''}`,
    checked: s?.loaded ? s.loaded.id === m.id : s?.defaultModel === m.id,
    onClick: () => vscode.postMessage({ type: 'loadModel', id: m.id }),
  }));
  if (s?.loaded) {
    items.push(
      { separator: true },
      { label: "Modeli GPU'dan boşalt", desc: 'VRAM belleğini serbest bırakır', onClick: () => vscode.postMessage({ type: 'unloadModel' }) }
    );
  }
  if (!items.length) {
    items.push({ label: 'Model indir / yöneticiyi aç', desc: 'Henüz kurulu model yok', onClick: () => vscode.postMessage({ type: 'openManager' }) });
  }
  openMenu(modelBtn, items);
});

// Ayrı Hassasiyet (Quantization) Menüsü
quantBtn.addEventListener('click', () => {
  const s = state;
  const ref = s?.models.find((m) => m.id === (s?.loaded?.id ?? s?.defaultModel)) ?? s?.models[0];
  const QUANTS = [
    { id: '4bit', label: '4bit NF4', hint: 'en az VRAM, önerilen' },
    { id: '8bit', label: '8bit', hint: 'daha kaliteli, ~2 kat VRAM' },
    { id: 'none', label: 'Tam hassasiyet (bf16)', hint: 'en kaliteli, ~4 kat VRAM' },
  ];
  const curQuant = s?.loaded?.quantization ?? s?.quantization;
  openMenu(
    quantBtn,
    QUANTS.map((q) => {
      const info = ref?.quants?.[q.id];
      return {
        label: q.label,
        desc: info && info.vram !== '—' ? `~${info.vram} · ${info.fit} · ${q.hint}` : q.hint,
        checked: curQuant === q.id,
        onClick: () => vscode.postMessage({ type: 'setQuant', quant: q.id }),
      };
    })
  );
});

// Ayrı Bağlam (Context Length) Menüsü
ctxBtn.addEventListener('click', () => {
  const curCtx = state?.contextLength ?? 8192;
  openMenu(
    ctxBtn,
    [
      { v: 4096, l: '4K (4096 token)', d: 'Düşük VRAM / en hızlı yanıt' },
      { v: 8192, l: '8K (8192 token)', d: 'Standart kodlama (önerilen)' },
      { v: 16384, l: '16K (16384 token)', d: 'Geniş dosya bağlamı' },
      { v: 32768, l: '32K (32768 token)', d: 'Çoklu dosya / uzun geçmiş' },
    ].map((c) => ({
      label: c.l,
      desc: c.d,
      checked: curCtx === c.v,
      onClick: () => vscode.postMessage({ type: 'setContextLength', contextLength: c.v }),
    }))
  );
});

// Ayrı Sıcaklık (Temperature) Menüsü
tempBtn.addEventListener('click', () => {
  const curTemp = state?.temperature ?? 0.2;
  openMenu(
    tempBtn,
    [
      { v: 0.0, l: '0.0 — Kesin', d: 'Deterministik kod üretimi' },
      { v: 0.2, l: '0.2 — Dengeli (Önerilen)', d: 'Kodlama ve ajan araçları için ideal' },
      { v: 0.6, l: '0.6 — Yaratıcı', d: 'Akıl yürütme (<think>) ve beyin fırtınası' },
      { v: 0.8, l: '0.8 — Serbest', d: 'Doğal sohbet ve alternatif fikirler' },
    ].map((t) => ({
      label: t.l,
      desc: t.d,
      checked: Math.abs(curTemp - t.v) < 0.05,
      onClick: () => vscode.postMessage({ type: 'setTemperature', temperature: t.v }),
    }))
  );
});

// Düşünme (<think>) Anahtarı
thinkBtn.addEventListener('click', () => {
  const next = state?.enableThinking === false;
  vscode.postMessage({ type: 'setEnableThinking', enableThinking: next });
});

// Motor Başlat / Kapat Düğmesi
powerBtn.addEventListener('click', () => {
  if (state?.backend === 'ready' || state?.backend === 'starting') {
    vscode.postMessage({ type: 'stopBackend' });
  } else {
    vscode.postMessage({ type: 'wake' });
  }
});

// ------------------------------------------------------------------ giriş, @ ve / açılır listeleri
let popupItems: { label: string; desc?: string; pick: () => void }[] = [];
let popupIndex = 0;
let mentionStart = -1;

function autoresize() {
  textarea.style.height = 'auto';
  textarea.style.height = Math.min(textarea.scrollHeight, 240) + 'px';
}

function showPopup(items: typeof popupItems) {
  popupItems = items;
  popupIndex = 0;
  if (!items.length) {
    return closePopup();
  }
  renderPopup();
  popup.classList.remove('hidden');
}

function renderPopup() {
  popup.replaceChildren(
    ...popupItems.map((it, i) =>
      h(
        'div',
        {
          class: `popup-item${i === popupIndex ? ' active' : ''}`,
          onmousedown: (e: Event) => {
            e.preventDefault();
            it.pick();
          },
        },
        h('span', { class: 'ellipsis' }, it.label),
        it.desc ? h('span', { class: 'muted small ellipsis' }, it.desc) : null
      )
    )
  );
  (popup.children[popupIndex] as HTMLElement | undefined)?.scrollIntoView({ block: 'nearest' });
}

function closePopup() {
  popup.classList.add('hidden');
  popupItems = [];
  mentionStart = -1;
}

let mentionTimer: number | undefined;
textarea.addEventListener('input', () => {
  autoresize();
  vscode.setState({ ...vscode.getState(), draft: textarea.value });
  const v = textarea.value;
  const pos = textarea.selectionStart;
  const before = v.slice(0, pos);
  const slash = v.match(/^\/(\S*)$/);
  if (slash) {
    const q = slash[1].toLowerCase();
    showPopup(
      (state?.slash ?? [])
        .filter((c) => c.name.startsWith(q))
        .map((c) => ({
          label: '/' + c.name,
          desc: c.description,
          pick: () => {
            textarea.value = '/' + c.name + ' ';
            closePopup();
            textarea.focus();
          },
        }))
    );
    return;
  }
  const m = before.match(/(?:^|\s)@([^\s@]*)$/);
  if (m) {
    mentionStart = pos - m[1].length - 1;
    clearTimeout(mentionTimer);
    mentionTimer = window.setTimeout(() => vscode.postMessage({ type: 'mentionQuery', q: m[1] }), 120);
  } else {
    closePopup();
  }
});

textarea.addEventListener('keydown', (e) => {
  if (!popup.classList.contains('hidden') && popupItems.length) {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      popupIndex = (popupIndex + (e.key === 'ArrowDown' ? 1 : -1) + popupItems.length) % popupItems.length;
      renderPopup();
      return;
    }
    if (e.key === 'Enter' || e.key === 'Tab') {
      e.preventDefault();
      popupItems[popupIndex].pick();
      return;
    }
    if (e.key === 'Escape') {
      closePopup();
      return;
    }
  }
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!state?.busy) {
      submit();
    }
  }
});

sendBtn.addEventListener('click', () => (state?.busy ? vscode.postMessage({ type: 'stop' }) : submit()));

function submit() {
  const text = textarea.value.trim();
  if (!text && !attachments.length) {
    return;
  }
  const atts = [...attachments];
  if (activeEditor && activeDismissed !== activeEditor.path && !atts.some((a) => a.path === activeEditor!.path) && state?.mode !== 'agent') {
    atts.push({ kind: 'file', label: activeEditor.label, path: activeEditor.path });
  }
  vscode.postMessage({ type: 'send', text, attachments: atts });
  textarea.value = '';
  attachments = [];
  vscode.setState({ ...vscode.getState(), draft: '' });
  autoresize();
  renderToolbar();
}

// ------------------------------------------------------------------ mesajlar, <think> kutusu, telemetri, düzenleme & checkpoint
let current: { el: HTMLElement; body: HTMLElement; footer: HTMLElement; raw: string; pending: boolean; tStart: number; thinkSec?: number } | null = null;
const tools = new Map<string, { el: HTMLDetailsElement; out: HTMLElement; status: HTMLElement; title: HTMLElement; actions: HTMLElement; rawOut: string }>();
const checkpointEls = new Map<string, HTMLElement>();

function scrollBottom(force = false) {
  const nearBottom = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 120;
  if (force || nearBottom) {
    messages.scrollTop = messages.scrollHeight;
  }
}

function setHasMessages(v: boolean) {
  hasMessages = v;
  renderEmpty();
}

function addUser(text: string, atts?: string[], viewIndex?: number) {
  setHasMessages(true);
  const bubble = h('div', { class: 'bubble' }, text);
  const actBar = h(
    'div',
    { class: 'msg-user-actions' },
    h(
      'button',
      {
        class: 'msg-act-btn',
        title: 'Bu mesajı düzenle ve buradan itibaren yeniden çalıştır (ekli dosyalar korunur)',
        onclick: () => {
          if (state?.busy) {
            return;
          }
          const editBox = h('textarea', { class: 'input edit-inline', rows: '3' }) as HTMLTextAreaElement;
          editBox.value = text;
          const doSave = () => {
            const v = editBox.value.trim();
            if (v) {
              vscode.postMessage({ type: 'editMessage', viewIndex: viewIndex ?? 0, text: v });
            }
          };
          editBox.addEventListener('keydown', (ev) => {
            if (ev.key === 'Enter' && !ev.shiftKey) {
              ev.preventDefault();
              doSave();
            } else if (ev.key === 'Escape') {
              bubble.replaceChildren(text);
              actBar.classList.remove('hidden');
            }
          });
          actBar.classList.add('hidden');
          bubble.replaceChildren(
            editBox,
            h(
              'div',
              { class: 'row', style: 'justify-content: flex-end; margin-top: 6px;' },
              h(
                'button',
                {
                  class: 'secondary small',
                  onclick: () => {
                    bubble.replaceChildren(text);
                    actBar.classList.remove('hidden');
                  },
                },
                'İptal'
              ),
              h('button', { class: 'primary small', onclick: doSave }, icon('send'), 'Kaydet & Gönder')
            )
          );
          editBox.focus();
        },
      },
      icon('edit'),
      'Düzenle'
    )
  );
  messages.append(
    h(
      'div',
      { class: 'msg user' },
      atts?.length ? h('div', { class: 'msg-atts' }, ...atts.map((a) => h('span', { class: 'chip small' }, icon('file'), a))) : null,
      bubble,
      actBar
    )
  );
  scrollBottom(true);
}

function mdOpts(streaming = false) {
  return {
    streaming,
    onApply: (code: string) => vscode.postMessage({ type: 'applyCode', code }),
    onRun: (code: string) => vscode.postMessage({ type: 'runInTerminal', code }),
  };
}

function parseThinkAndVisible(raw: string): { thinkText: string; thinkingLive: boolean; visibleMd: string } {
  const closedBlocks: string[] = [];
  let thinkingLive = false;
  let rest = raw.replace(/<think>([\s\S]*?)<\/think>/g, (_, inner: string) => {
    if (inner.trim()) {
      closedBlocks.push(inner.trim());
    }
    return '';
  });
  const openIdx = rest.indexOf('<think>');
  if (openIdx !== -1) {
    thinkingLive = true;
    const openThink = rest.slice(openIdx + '<think>'.length).trim();
    if (openThink) {
      closedBlocks.push(openThink);
    }
    rest = rest.slice(0, openIdx);
  }
  const toolIdx = rest.indexOf('<tool_call>');
  if (toolIdx !== -1) {
    rest = rest.slice(0, toolIdx);
  }
  return {
    thinkText: closedBlocks.join('\n\n').trim(),
    thinkingLive,
    visibleMd: rest.trim(),
  };
}

function renderAssistantContent(raw: string, isStreaming: boolean, thinkSeconds?: number): HTMLElement {
  const { thinkText, thinkingLive, visibleMd } = parseThinkAndVisible(raw);
  const wrap = h('div', { class: 'assistant-content' });
  if (thinkText || thinkingLive) {
    const secLabel = thinkSeconds ? ` (${thinkSeconds.toFixed(1)} sn)` : '';
    const thinkBox = h(
      'details',
      { class: `think-box${thinkingLive ? ' live' : ''}`, ...(thinkingLive ? { open: true } : {}) },
      h(
        'summary',
        {},
        thinkingLive ? h('span', { class: 'spinner' }) : h('span', { class: 'think-icon' }, '🧠'),
        h('span', {}, thinkingLive ? `Düşünüyor...${secLabel}` : `Düşünce Süreci${secLabel}`)
      ),
      h('div', { class: 'think-body' }, renderMarkdown(thinkText || '...', mdOpts(isStreaming)))
    );
    wrap.append(thinkBox);
  }
  if (visibleMd) {
    wrap.append(renderMarkdown(visibleMd, mdOpts(isStreaming)));
  } else if (isStreaming && !thinkingLive) {
    wrap.append(h('span', { class: 'typing' }, h('span'), h('span'), h('span')));
  }
  if (isStreaming && raw.includes('<tool_call>')) {
    wrap.append(h('div', { class: 'muted small typing' }, 'araç çağrısı hazırlanıyor…'));
  }
  return wrap;
}

function renderTelemetryFooter(rawText: string, telemetry?: TelemetryBadge): HTMLElement {
  const { visibleMd } = parseThinkAndVisible(rawText);
  const cleanCopy = visibleMd || rawText;
  const bar = h('div', { class: 'msg-telemetry' });
  if (telemetry) {
    if (telemetry.tps) {
      bar.append(h('span', { class: 'tel-pill ok', title: 'Üretim hızı (token/saniye)' }, `⚡ ${telemetry.tps} tok/sn`));
    }
    if (telemetry.ttft != null) {
      bar.append(h('span', { class: 'tel-pill', title: 'İlk yanıt süresi (Time To First Token)' }, `⏱ TTFT ${telemetry.ttft} sn`));
    }
    if (telemetry.tokens != null) {
      bar.append(h('span', { class: 'tel-pill', title: 'Üretilen token ve toplam süre' }, `📝 ${telemetry.tokens} tok${telemetry.seconds ? ` (${telemetry.seconds} sn)` : ''}`));
    }
    if (telemetry.vram) {
      bar.append(h('span', { class: 'tel-pill', title: 'Kullanılan GPU VRAM belleği' }, `💾 ${telemetry.vram}`));
    }
  }
  bar.append(
    h('span', { class: 'spacer' }),
    h(
      'button',
      {
        class: 'msg-act-btn',
        title: 'Yanıtı panoya kopyala',
        onclick: (e: Event) => {
          navigator.clipboard.writeText(cleanCopy);
          const b = e.currentTarget as HTMLElement;
          b.classList.add('done');
          setTimeout(() => b.classList.remove('done'), 1200);
        },
      },
      icon('copy'),
      'Kopyala'
    ),
    h(
      'button',
      {
        class: 'msg-act-btn',
        title: 'Son yanıtı yeniden üret',
        onclick: () => !state?.busy && vscode.postMessage({ type: 'regenerate' }),
      },
      icon('refresh'),
      'Yeniden Üret'
    )
  );
  return bar;
}

function addAssistant(text: string, telemetry?: TelemetryBadge) {
  setHasMessages(true);
  const body = renderAssistantContent(text, false);
  const footer = renderTelemetryFooter(text, telemetry);
  messages.append(h('div', { class: 'msg assistant' }, body, footer));
}

function beginAssistant() {
  setHasMessages(true);
  const body = h('div', {}, h('span', { class: 'typing' }, h('span'), h('span'), h('span')));
  const footer = h('div', { class: 'hidden' });
  const el = h('div', { class: 'msg assistant' }, body, footer);
  messages.append(el);
  current = { el, body, footer, raw: '', pending: false, tStart: Date.now() };
  scrollBottom();
}

function addCheckpointCard(id: string, files: string[], reverted = false) {
  const btn = h(
    'button',
    {
      class: 'secondary small',
      disabled: reverted,
      onclick: () => vscode.postMessage({ type: 'revertCheckpoint', id }),
    },
    icon('undo'),
    reverted ? '✓ Geri Alındı' : 'Değişiklikleri Geri Al'
  ) as HTMLButtonElement;
  const el = h(
    'div',
    { class: `checkpoint-bar${reverted ? ' reverted' : ''}` },
    h('span', { class: 'cp-label' }, `🛡 Checkpoint · ${files.length} dosya değiştirildi (${files.join(', ')})`),
    h('span', { class: 'spacer' }),
    btn
  );
  checkpointEls.set(id, el);
  messages.append(el);
  scrollBottom();
}

function scheduleRender() {
  if (!current || current.pending) {
    return;
  }
  current.pending = true;
  requestAnimationFrame(() => {
    if (!current) {
      return;
    }
    current.pending = false;
    if (current.raw.includes('<think>') && !current.raw.includes('</think>')) {
      current.thinkSec = (Date.now() - current.tStart) / 1000;
    }
    current.body.replaceChildren(renderAssistantContent(current.raw, true, current.thinkSec));
    scrollBottom();
  });
}

function addToolCard(id: string, name: string, args: string) {
  const status = h('span', { class: 'tool-status running' }, h('span', { class: 'spinner' }));
  const title = h('span', { class: 'tool-title ellipsis' }, toolLabel(name, args));
  const out = h('div', { class: 'tool-out hidden' });
  const actions = h('div', { class: 'tool-actions hidden' });
  const el = h('details', { class: 'tool' }, h('summary', {}, status, title), actions, out) as HTMLDetailsElement;
  messages.append(el);
  tools.set(id, { el, out, status, title, actions, rawOut: '' });
  scrollBottom();
}

function renderToolOut(container: HTMLElement, text: string) {
  const trimmed = text.slice(-20000);
  if (trimmed.startsWith('@@ ')) {
    container.replaceChildren(
      ...trimmed.split('\n').map((line) => {
        const cls = line.startsWith('@@') ? 'diff-hdr' : line.startsWith('+') ? 'diff-add' : line.startsWith('-') ? 'diff-del' : 'diff-ctx';
        return h('div', { class: `diff-line ${cls}` }, line);
      })
    );
  } else {
    container.textContent = trimmed;
  }
}

function toolLabel(name: string, args: string) {
  const map: Record<string, string> = {
    list_dir: '📁 Listeleniyor',
    get_symbols: '🧭 Semboller',
    read_file: '📄 Okunuyor',
    search: '🔎 Aranıyor',
    write_file: '✏️ Yazılıyor',
    edit_file: '✏️ Düzenleniyor',
    run_command: '▶',
    get_diagnostics: '🩺 Tanılamalar',
    parse_error: '⚠ Araç çağrısı',
  };
  return `${map[name] ?? name} ${args}`;
}

// ------------------------------------------------------------------ eklentiden gelen mesajlar
let lastTurnTelemetry: TelemetryBadge | undefined;

window.addEventListener('message', (ev) => {
  const m = ev.data;
  switch (m.type) {
    case 'state':
      state = m;
      renderToolbar();
      renderEmpty();
      break;
    case 'recommended':
      recommended = m.items;
      renderEmpty();
      break;
    case 'activeEditor':
      activeEditor = m.label ? { label: m.label, path: m.path } : null;
      renderToolbar();
      break;
    case 'addAttachment':
      if (!attachments.some((a) => a.kind === m.att.kind && a.path === m.att.path && a.text === m.att.text && a.label === m.att.label)) {
        attachments.push(m.att);
      }
      renderToolbar();
      textarea.focus();
      break;
    case 'mentionResults': {
      if (mentionStart < 0) {
        break;
      }
      const start = mentionStart;
      showPopup(
        (m.items as Att[]).map((a) => ({
          label: a.kind === 'file' ? a.label.split(/[\\/]/).pop()! : a.kind === 'folder' ? a.label : '@' + a.label,
          desc: a.kind === 'file' ? a.label : a.kind === 'folder' ? 'klasör' : a.kind === 'selection' ? 'editördeki seçim' : a.kind === 'problems' ? 'hatalar ve uyarılar' : 'açık dosya',
          pick: () => {
            const v = textarea.value;
            const end = textarea.selectionStart;
            textarea.value = v.slice(0, start) + v.slice(end);
            textarea.selectionStart = textarea.selectionEnd = start;
            if (!attachments.some((x) => x.kind === a.kind && x.path === a.path && x.label === a.label)) {
              attachments.push(a);
            }
            closePopup();
            renderToolbar();
            textarea.focus();
          },
        }))
      );
      break;
    }
    case 'conversation':
      messages.replaceChildren(empty);
      tools.clear();
      checkpointEls.clear();
      current = null;
      statsEl.textContent = '';
      (m.view ?? []).forEach((it: any, idx: number) => {
        if (it.type === 'user') {
          addUser(it.text, it.attachments, idx);
        } else if (it.type === 'assistant') {
          addAssistant(it.text, it.telemetry);
        } else if (it.type === 'tool') {
          const id = 'h' + idx;
          addToolCard(id, '', '');
          finishTool(id, it.ok, it.summary, it.detail, it.file, it.revertId, it.reverted);
        } else if (it.type === 'checkpoint') {
          addCheckpointCard(it.id, it.files ?? [], !!it.reverted);
        } else if (it.type === 'notice') {
          messages.append(h('div', { class: 'notice' }, it.text));
        }
      });
      setHasMessages((m.view ?? []).length > 0);
      scrollBottom(true);
      break;
    case 'userMessage':
      addUser(m.text, m.attachments, m.viewIndex);
      break;
    case 'assistantBegin':
      lastTurnTelemetry = undefined;
      beginAssistant();
      break;
    case 'token':
      if (!current) {
        beginAssistant();
      }
      current!.raw += m.text;
      scheduleRender();
      break;
    case 'assistantEnd': {
      const text = m.text ?? '';
      const tel = m.telemetry ?? lastTurnTelemetry;
      if (current) {
        if (text.trim()) {
          current.body.replaceChildren(renderAssistantContent(text, false, current.thinkSec));
          current.footer.replaceWith(renderTelemetryFooter(text, tel));
        } else {
          current.el.remove();
        }
        current = null;
      } else if (text.trim()) {
        addAssistant(text, tel);
        scrollBottom();
      }
      break;
    }
    case 'toolStart':
      addToolCard(m.id, m.name, m.args);
      break;
    case 'toolOutput': {
      const t = tools.get(m.id);
      if (t) {
        t.out.classList.remove('hidden');
        t.rawOut = (t.rawOut + m.chunk).slice(-20000);
        renderToolOut(t.out, t.rawOut);
        t.out.scrollTop = t.out.scrollHeight;
        t.el.open = true;
        scrollBottom();
      }
      break;
    }
    case 'toolEnd':
      finishTool(m.id, m.ok, m.summary, m.detail, m.file, m.revertId, false);
      break;
    case 'checkpoint':
      addCheckpointCard(m.id, m.files ?? [], false);
      break;
    case 'checkpointReverted': {
      const cpEl = checkpointEls.get(m.id);
      if (cpEl) {
        cpEl.classList.add('reverted');
        const btn = cpEl.querySelector('button');
        if (btn) {
          btn.disabled = true;
          btn.textContent = '✓ Geri Alındı';
        }
      }
      const revBtn = document.querySelector(`[data-revert-id="${m.id}"]`) as HTMLButtonElement | null;
      if (revBtn) {
        revBtn.disabled = true;
        revBtn.textContent = '✓ Geri Alındı';
      }
      if (m.message) {
        messages.append(h('div', { class: 'notice' }, m.message));
        scrollBottom();
      }
      break;
    }
    case 'approval': {
      const t = tools.get(m.id);
      if (!t) {
        break;
      }
      t.el.open = true;
      t.status.replaceChildren(h('span', { class: 'dot warn' }));
      t.title.textContent = m.kind === 'command' ? `▶ ${m.title}` : m.kind === 'read' ? `📄 ${m.title}` : `✏️ ${m.title}`;
      t.actions.classList.remove('hidden');
      const done = (ok: boolean) => {
        vscode.postMessage({ type: 'approve', id: m.id, ok });
        t.actions.replaceChildren(h('span', { class: 'muted small' }, ok ? 'İzin verildi' : 'Reddedildi'));
        t.status.replaceChildren(h('span', { class: 'spinner' }));
      };
      t.actions.replaceChildren(
        h('span', { class: `muted small ${m.dangerous ? 'error-text' : ''}` }, m.detail ?? (m.kind === 'command' ? 'Komut onay bekliyor' : 'Değişiklik onay bekliyor')),
        h('span', { class: 'spacer' }),
        m.hasDiff ? h('button', { class: 'secondary small', onclick: () => vscode.postMessage({ type: 'showDiff', id: m.id }) }, icon('diff'), 'Yan Yana Diff') : '',
        h('button', { class: 'secondary small', onclick: () => done(false) }, 'Reddet'),
        h('button', { class: 'primary small', onclick: () => done(true) }, 'İzin ver')
      );
      scrollBottom(true);
      break;
    }
    case 'stats':
      lastTurnTelemetry = m.telemetry;
      statsEl.textContent = m.text;
      if (m.tps) {
        speedEl.textContent = `${m.tps} tok/s`;
        speedEl.title = m.text;
        speedEl.classList.remove('hidden', 'live');
      }
      break;
    case 'live':
      speedEl.classList.remove('hidden');
      speedEl.classList.add('live');
      speedEl.textContent = m.tokens > 1 && m.tps ? `${m.tps} tok/s` : 'ön-işleme…';
      speedEl.title = `${m.tokens} token üretildi · ön-işleme ${m.prefill} sn`;
      break;
    case 'notice':
      messages.append(h('div', { class: 'notice' }, m.text));
      scrollBottom();
      break;
    case 'error':
      setHasMessages(true);
      messages.append(h('div', { class: 'notice error' }, m.message));
      scrollBottom(true);
      break;
    case 'prefill':
      textarea.value = m.text;
      autoresize();
      textarea.focus();
      break;
  }
});

function finishTool(id: string, ok: boolean, summary: string, detail?: string, file?: string, revertId?: string, reverted = false) {
  const t = tools.get(id);
  if (!t) {
    return;
  }
  t.status.replaceChildren(h('span', { class: `dot ${ok ? 'ok' : 'bad'}` }));
  t.title.textContent = summary;
  if (file) {
    t.title.append(
      ' ',
      h('a', { href: '#', class: 'link', onclick: (e: Event) => (e.preventDefault(), e.stopPropagation(), vscode.postMessage({ type: 'openFile', path: file })) }, 'aç')
    );
  }
  if (revertId && ok) {
    t.title.append(
      ' ',
      h(
        'button',
        {
          class: 'link-btn small',
          'data-revert-id': revertId,
          disabled: reverted,
          title: 'Bu dosya değişikliğini eski haline döndür',
          onclick: (e: Event) => {
            e.preventDefault();
            e.stopPropagation();
            vscode.postMessage({ type: 'revertCheckpoint', id: revertId });
          },
        },
        reverted ? '✓ Geri Alındı' : '↩ Geri Al'
      )
    );
  }
  t.actions.classList.add('hidden');
  if (detail) {
    t.rawOut = detail;
    renderToolOut(t.out, detail);
    t.out.classList.remove('hidden');
  }
  t.el.open = false;
}

renderToolbar();
renderEmpty();
autoresize();
vscode.postMessage({ type: 'ready' });
