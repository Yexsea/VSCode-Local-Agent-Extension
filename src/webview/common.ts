import { marked } from 'marked';
import hljs from 'highlight.js/lib/common';
import DOMPurify from 'dompurify';

declare function acquireVsCodeApi(): { postMessage(m: unknown): void; getState(): any; setState(s: any): void };
export const vscode = acquireVsCodeApi();

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, any> = {}, ...children: (Node | string | null | undefined | false)[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) {
      continue;
    }
    if (k.startsWith('on') && typeof v === 'function') {
      el.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k === 'class') {
      el.className = v;
    } else if (k === 'html') {
      el.innerHTML = v;
    } else {
      el.setAttribute(k, v === true ? '' : String(v));
    }
  }
  for (const c of children) {
    if (c === null || c === undefined || c === false) {
      continue;
    }
    el.append(typeof c === 'string' ? document.createTextNode(c) : c);
  }
  return el;
}

const svg = (body: string, size = 16) =>
  `<svg width="${size}" height="${size}" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;

export const ICONS = {
  plus: svg('<path d="M8 3v10M3 8h10"/>'),
  send: svg('<path d="M8 13V3M3.5 7.5 8 3l4.5 4.5"/>'),
  stop: svg('<rect x="4" y="4" width="8" height="8" rx="1.5" fill="currentColor" stroke="none"/>'),
  chevron: svg('<path d="m4 6 4 4 4-4"/>', 12),
  copy: svg('<rect x="5" y="5" width="8" height="8" rx="1.5"/><path d="M3 10.5V4a1 1 0 0 1 1-1h6.5"/>', 14),
  apply: svg('<path d="M3 8.5 6.5 12 13 4.5"/>', 14),
  terminal: svg('<path d="m3 5 3 3-3 3M8 11h5"/>', 14),
  close: svg('<path d="m4 4 8 8M12 4l-8 8"/>', 12),
  file: svg('<path d="M4 2h5l3 3v9H4z"/><path d="M9 2v3h3"/>', 13),
  chip: svg('<rect x="4" y="4" width="8" height="8" rx="1"/><path d="M6 2v2M10 2v2M6 12v2M10 12v2M2 6h2M2 10h2M12 6h2M12 10h2"/>', 13),
  layers: svg('<path d="m8 2 6 3-6 3-6-3z"/><path d="m2 8 6 3 6-3"/><path d="m2 11 6 3 6-3"/>', 13),
  thermo: svg('<path d="M9.5 9.8V3.5a1.5 1.5 0 0 0-3 0v6.3a2.8 2.8 0 1 0 3 0z"/><circle cx="8" cy="11.5" r="1" fill="currentColor"/>', 13),
  brain: svg('<path d="M6.5 3a2.2 2.2 0 0 0-2.1 2.7A2.3 2.3 0 0 0 3 7.9c0 1 .6 1.8 1.5 2.1A2.2 2.2 0 0 0 8 12.2V3.8A1.8 1.8 0 0 0 6.5 3z"/><path d="M9.5 3a2.2 2.2 0 0 1 2.1 2.7A2.3 2.3 0 0 1 13 7.9c0 1-.6 1.8-1.5 2.1A2.2 2.2 0 0 1 8 12.2"/>', 13),
  power: svg('<path d="M8 2v5"/><path d="M4.6 4.2a5.2 5.2 0 1 0 6.8 0"/>', 13),
  download: svg('<path d="M8 2v8M4.5 6.5 8 10l3.5-3.5M3 13h10"/>', 14),
  gear: svg('<circle cx="8" cy="8" r="2.2"/><path d="M8 1.8v1.6M8 12.6v1.6M1.8 8h1.6M12.6 8h1.6M3.6 3.6l1.1 1.1M11.3 11.3l1.1 1.1M3.6 12.4l1.1-1.1M11.3 4.7l1.1-1.1"/>', 14),
  check: svg('<path d="M3 8.5 6.5 12 13 4.5"/>', 12),
  x: svg('<path d="m4 4 8 8M12 4l-8 8"/>', 12),
  play: svg('<path d="M5 3.5v9l7-4.5z"/>', 12),
  diff: svg('<path d="M5 2v8M2 6h6M11 6v8M8 14h6"/>', 13),
  edit: svg('<path d="M11.5 2.5a1.4 1.4 0 0 1 2 2L5.5 12.5 2.5 13.5l1-3z"/>', 13),
  refresh: svg('<path d="M13.5 8a5.5 5.5 0 1 1-1.4-3.7M13.5 2.5v2.3h-2.3"/>', 13),
  undo: svg('<path d="M3.5 6.5h6a3.5 3.5 0 1 1 0 7H6M3.5 6.5 6.5 3.5M3.5 6.5 6.5 9.5"/>', 13),
  zap: svg('<path d="M9 2 4 9h4l-1 5 5-7H8z"/>', 13),
  pause: svg('<rect x="4.5" y="3.5" width="2.2" height="9" rx="0.6"/><rect x="9.3" y="3.5" width="2.2" height="9" rx="0.6"/>', 13),
};

export function icon(name: keyof typeof ICONS): HTMLElement {
  return h('span', { class: 'icon', html: ICONS[name] });
}

marked.setOptions({ gfm: true, breaks: false });
marked.use({ renderer: { checkbox: (checked: boolean) => (checked ? '☑ ' : '☐ ') } });

const SHELL_LANGS = new Set(['bash', 'sh', 'shell', 'powershell', 'ps1', 'cmd', 'bat', 'console', 'zsh', 'pwsh']);

/** Markdown → güvenli HTML; kod bloklarına Kopyala / İmlece Ekle / Terminalde Çalıştır araç çubuğu ekler. */
export function renderMarkdown(md: string, opts: { onApply?: (code: string) => void; onRun?: (code: string) => void; streaming?: boolean } = {}): HTMLElement {
  const wrap = h('div', { class: 'md' });
  const html = marked.parse(md, { async: false }) as string;
  wrap.innerHTML = DOMPurify.sanitize(html, {
    FORBID_TAGS: ['style', 'form', 'input', 'button', 'textarea', 'select', 'option', 'iframe', 'object', 'embed', 'link', 'meta', 'base', 'svg', 'math'],
    FORBID_ATTR: ['style', 'srcset', 'formaction'],
  });
  wrap.querySelectorAll('pre > code').forEach((codeEl) => {
    const pre = codeEl.parentElement!;
    const lang = (codeEl.className.match(/language-([\w+-]+)/)?.[1] ?? '').toLowerCase();
    const code = codeEl.textContent ?? '';
    try {
      if (lang && hljs.getLanguage(lang)) {
        codeEl.innerHTML = hljs.highlight(code, { language: lang }).value;
      } else if (!opts.streaming && code.length < 20000) {
        codeEl.innerHTML = hljs.highlightAuto(code).value;
      }
    } catch {
      // vurgulama olmadan göster
    }
    const bar = h(
      'div',
      { class: 'code-bar' },
      h('span', { class: 'code-lang' }, lang || 'kod'),
      h('span', { class: 'spacer' }),
      h(
        'button',
        {
          class: 'code-btn',
          title: 'Kodu panoya kopyala',
          onclick: (e: Event) => {
            navigator.clipboard.writeText(code);
            const b = e.currentTarget as HTMLElement;
            b.classList.add('done');
            setTimeout(() => b.classList.remove('done'), 1200);
          },
        },
        icon('copy'),
        'Kopyala'
      ),
      opts.onApply &&
        h(
          'button',
          {
            class: 'code-btn',
            title: 'Aktif editörde imleç konumuna ekle veya seçili kodu değiştir',
            onclick: (e: Event) => {
              opts.onApply!(code);
              const b = e.currentTarget as HTMLElement;
              b.classList.add('done');
              setTimeout(() => b.classList.remove('done'), 1200);
            },
          },
          icon('apply'),
          'İmlece Ekle'
        ),
      opts.onRun && SHELL_LANGS.has(lang) && h('button', { class: 'code-btn', title: 'Terminale gönder', onclick: () => opts.onRun!(code) }, icon('terminal'), 'Terminalde çalıştır')
    );
    const box = h('div', { class: 'code-box' }, bar);
    pre.replaceWith(box);
    box.append(pre);
  });
  wrap.querySelectorAll('a').forEach((a) => a.setAttribute('title', a.getAttribute('href') ?? ''));
  return wrap;
}

export function escapeHtml(s: string) {
  return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
}
