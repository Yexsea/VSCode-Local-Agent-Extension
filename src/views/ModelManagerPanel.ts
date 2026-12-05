import * as vscode from 'vscode';
import * as crypto from 'crypto';
import { BackendManager, modelsDir } from '../backend/BackendManager';
import { ModelService } from '../backend/ModelService';
import { formatBytes } from '../util/gpu';

/** Model indirme / yönetme / hız testi (benchmark) paneli: Yüklü | Önerilenler | HF'te ara | URL'den indir. */
export class ModelManagerPanel implements vscode.Disposable {
  static current?: ModelManagerPanel;
  private readonly panel: vscode.WebviewPanel;
  private disposables: vscode.Disposable[] = [];
  private refreshTimer?: NodeJS.Timeout;
  private pollTimer?: NodeJS.Timeout;
  private lastBackendState = '';

  static show(ctx: vscode.ExtensionContext, backend: BackendManager, models: ModelService) {
    if (ModelManagerPanel.current) {
      ModelManagerPanel.current.panel.reveal();
      return;
    }
    ModelManagerPanel.current = new ModelManagerPanel(ctx, backend, models);
  }

  private constructor(private readonly ctx: vscode.ExtensionContext, private readonly backend: BackendManager, private readonly models: ModelService) {
    const media = vscode.Uri.joinPath(ctx.extensionUri, 'media');
    this.panel = vscode.window.createWebviewPanel('yerelAjan.models', 'Yerel Ajan · Modeller', vscode.ViewColumn.Active, {
      enableScripts: true,
      retainContextWhenHidden: true,
      localResourceRoots: [media],
    });
    this.panel.iconPath = vscode.Uri.joinPath(media, 'icon.svg');
    this.panel.webview.html = this.html();
    this.panel.webview.onDidReceiveMessage((m) => this.onMessage(m).catch((e) => this.post({ type: 'error', message: String(e.message ?? e) })), null, this.disposables);
    this.panel.onDidDispose(() => this.dispose(), null, this.disposables);
    this.disposables.push(
      models.onDidChange(() => {
        const state = this.backend.state;
        const becameReady = state === 'ready' && this.lastBackendState !== 'ready';
        this.lastBackendState = state;
        if (becameReady) {
          void this.pushData(true);
        } else {
          this.scheduleRefresh();
        }
      })
    );
    this.pollTimer = setInterval(() => {
      if (this.panel.visible && this.models.local.some((m) => m.incomplete)) {
        this.pushData();
      }
    }, 3000);
  }

  /** Motor gerektirmeyen mesajlar; diğerleri uyuyan motoru uyandırır. */
  private static readonly NO_BACKEND = new Set([
    'ready',
    'stopBackend',
    'setDefault',
    'setIdleMinutes',
    'setTemperature',
    'setEnableThinking',
    'setToken',
    'saveTokenInline',
    'openTokenPage',
    'changeModelsDir',
    'openFolder',
  ]);

  private post(m: any) {
    this.panel.webview.postMessage(m);
  }

  private scheduleRefresh() {
    if (this.refreshTimer) {
      return;
    }
    this.refreshTimer = setTimeout(() => {
      this.refreshTimer = undefined;
      this.pushData(false);
    }, 400);
  }

  private async pushData(fetchLists = true) {
    const client = this.backend.client;
    const cfg = vscode.workspace.getConfiguration('yerelAjan');
    const q = cfg.get<string>('quantization', '4bit');
    const ctxLen = cfg.get<number>('contextLength', 8192);
    const temp = cfg.get<number>('temperature', 0.2);
    const enableThinking = cfg.get<boolean>('enableThinking', true);
    const h = this.backend.health;
    let recommended: any[] | undefined;
    let hfUser: any = undefined;
    if (fetchLists) {
      await this.models.refresh();
    }
    if (client && fetchLists) {
      try {
        recommended = (await client.recommendedModels(ctxLen)).map((r) => ({
          id: r.id,
          name: r.name,
          category: r.category ?? 'Diğer',
          params: `${r.params_b}B`,
          note: r.note,
          size: `${r.size_gb} GB`,
          vram: formatBytes(r.vram_estimate[q]),
          fit: r.fit[q],
          installed: r.installed,
          gguf: !!r.gguf || r.id.toLowerCase().includes('gguf'),
          gated: !!r.gated,
          tools: !!r.tools,
          isMoe: !!(r.is_moe ?? r.moe),
          moeLabel: r.moe_label ?? null,
          archLabel: r.arch_label ?? 'Yoğun (Dense)',
          capabilities: r.capabilities ?? [],
          recommendedSettings: r.recommended_settings ?? '',
        }));
      } catch {
        recommended = [];
      }
      try {
        hfUser = await client.hfWhoami();
      } catch {
        hfUser = undefined;
      }
    }
    const benchMap: Record<string, any> = {};
    for (const [k, b] of Object.entries(this.models.benchmarks)) {
      benchMap[k] = {
        ...b,
        vramText: b.vram_used ? formatBytes(b.vram_used) : null,
      };
    }
    this.post({
      type: 'data',
      backend: this.backend.state,
      shared: this.backend.shared,
      quantization: q,
      contextLength: ctxLen,
      temperature: temp,
      enableThinking,
      defaultModel: cfg.get<string>('defaultModel'),
      idleUnloadMinutes: cfg.get<number>('idleUnloadMinutes', 20),
      gpu: h
        ? {
            name: h.gpu.name ?? 'GPU yok (CPU)',
            used: h.vram_used,
            total: h.vram_total,
            usedText: formatBytes(h.vram_used),
            totalText: formatBytes(h.vram_total),
            ramTotalText: h.gpu.ram_total ? formatBytes(h.gpu.ram_total) : null,
            torch: h.gpu.torch,
            cuda: h.gpu.cuda,
          }
        : null,
      loaded: this.models.loaded?.id ?? null,
      loadedDevice: this.models.loaded?.device ?? null,
      loading: this.models.loading ?? null,
      loadStatus: this.models.loadStatus,
      benchmarking: this.models.benchmarking ?? null,
      benchmarks: benchMap,
      modelsDir: h?.models_dir ?? modelsDir(),
      local: this.models.local.map((m) => ({
        id: m.id,
        name: m.name,
        path: m.path,
        sourceTag: m.source_tag ?? null,
        size: formatBytes(m.size),
        params: m.params ? `${(m.params / 1e9).toFixed(1)}B` : '?',
        vram: m.vram_estimate[q] ? formatBytes(m.vram_estimate[q]) : '—',
        fit: m.fit[q] ?? 'hazır',
        incomplete: m.incomplete,
        progress: m.progress,
        totalText: m.total_bytes ? formatBytes(m.total_bytes) : null,
        preQuantized: m.pre_quantized,
        gguf: !!m.gguf,
        isMoe: !!m.is_moe,
        moeLabel: m.moe_label ?? null,
        archLabel: m.arch_label ?? 'Yoğun (Dense)',
        capabilities: m.capabilities ?? ['Genel Sohbet'],
        note: m.note ?? '',
        recommendedSettings: m.recommended_settings ?? '',
      })),
      recommended,
      jobs: this.models.jobs.map((j) => ({
        id: j.id,
        label: j.label,
        source: j.source ?? 'hf',
        repo_id: j.repo_id,
        url: j.url,
        name: j.name,
        sha256: j.sha256,
        status: j.status,
        error: j.error,
        pct: j.total ? (j.downloaded / j.total) * 100 : 0,
        text: `${formatBytes(j.downloaded)} / ${formatBytes(j.total)} · ${formatBytes(j.speed)}/s`,
      })),
      hasToken: !!(await this.ctx.secrets.get('yerelAjan.hfToken')),
      hfUser,
    });
  }

  private async onMessage(m: any) {
    this.models.touchActivity();
    if (!ModelManagerPanel.NO_BACKEND.has(m.type) && !this.backend.client) {
      await vscode.commands.executeCommand('yerelAjan.startBackend');
      if (!this.backend.client) {
        if (this.backend.state !== 'needsSetup') {
          throw new Error(this.backend.error ?? 'Yerel motor başlatılamadı.');
        }
        await this.pushData(false);
        return;
      }
    }
    switch (m.type) {
      case 'ready':
      case 'refresh':
      case 'wakeBackend':
        await this.pushData();
        break;
      case 'stopBackend':
        await vscode.commands.executeCommand('yerelAjan.stopBackend');
        await this.pushData(false);
        break;
      case 'load':
        await this.models.load(m.id);
        break;
      case 'unload':
        await this.models.unload();
        break;
      case 'benchmark':
        await this.models.runBenchmark(m.id || undefined);
        await this.pushData(false);
        break;
      case 'setDefault':
        await vscode.workspace.getConfiguration('yerelAjan').update('defaultModel', m.id, vscode.ConfigurationTarget.Global);
        await this.pushData(false);
        break;
      case 'setIdleMinutes':
        await vscode.workspace.getConfiguration('yerelAjan').update('idleUnloadMinutes', Math.max(0, Number(m.minutes ?? 0) || 0), vscode.ConfigurationTarget.Global);
        await this.pushData(false);
        break;
      case 'setContextLength':
        await vscode.workspace.getConfiguration('yerelAjan').update('contextLength', Math.max(1024, Math.floor(Number(m.contextLength)) || 8192), vscode.ConfigurationTarget.Global);
        if (this.backend.client) {
          await this.models.applyContextLength();
        }
        await this.pushData(true);
        break;
      case 'setTemperature':
        await vscode.workspace.getConfiguration('yerelAjan').update('temperature', Math.max(0, Math.min(2, Number(m.temperature ?? 0.2) || 0)), vscode.ConfigurationTarget.Global);
        await this.pushData(false);
        break;
      case 'setEnableThinking':
        await vscode.workspace.getConfiguration('yerelAjan').update('enableThinking', !!m.enableThinking, vscode.ConfigurationTarget.Global);
        await this.pushData(false);
        break;
      case 'linkExternal':
        if (await this.models.linkExternalFromDisk()) {
          await this.pushData();
        }
        break;
      case 'delete':
        if (await this.models.remove(m.id)) {
          await this.pushData();
        }
        break;
      case 'download':
        await this.models.download({ source: 'hf', repo_id: m.id });
        await this.pushData();
        break;
      case 'downloadUrl':
        await this.models.download({ source: 'url', url: m.url, name: m.name || undefined, sha256: m.sha256 || undefined });
        await this.pushData();
        break;
      case 'search': {
        const client = this.backend.client;
        if (!client) {
          throw new Error('Backend hazır değil');
        }
        const cfg = vscode.workspace.getConfiguration('yerelAjan');
        const q = cfg.get<string>('quantization', '4bit');
        const ctxLen = cfg.get<number>('contextLength', 8192);
        const res = await client.hfSearch(String(m.q ?? ''), q, ctxLen);
        this.post({
          type: 'searchResults',
          items: res.map((r) => ({
            ...r,
            vramText: r.vram_estimate ? formatBytes(r.vram_estimate) : null,
          })),
        });
        break;
      }
      case 'cancelJob':
        await this.models.cancelDownload(m.id, !!m.pause);
        await this.pushData(false);
        break;
      case 'setToken':
        await vscode.commands.executeCommand('yerelAjan.setHfToken');
        await this.pushData(true);
        break;
      case 'saveTokenInline': {
        const raw = String(m.token ?? '').trim();
        if (raw) {
          await this.ctx.secrets.store('yerelAjan.hfToken', raw);
          vscode.window.showInformationMessage('Hugging Face token kaydedildi ve doğrulanıyor...');
        } else {
          await this.ctx.secrets.delete('yerelAjan.hfToken');
          vscode.window.showInformationMessage('Kayıtlı Hugging Face token silindi.');
        }
        await this.pushData(true);
        break;
      }
      case 'openTokenPage':
        vscode.env.openExternal(vscode.Uri.parse('https://huggingface.co/settings/tokens'));
        break;
      case 'changeModelsDir': {
        const pick = await vscode.window.showOpenDialog({
          canSelectFolders: true,
          canSelectFiles: false,
          canSelectMany: false,
          openLabel: 'Modelleri bu klasöre indir',
          title: 'Model klasörünü seç',
          defaultUri: vscode.workspace.workspaceFolders?.[0]?.uri,
        });
        if (pick?.[0]) {
          await vscode.workspace.getConfiguration('yerelAjan').update('modelsDir', pick[0].fsPath, vscode.ConfigurationTarget.Global);
          vscode.window.showInformationMessage(
            `Model klasörü: ${pick[0].fsPath}. Mevcut modeller taşınmadı; isterseniz "+ Harici Diskten Model Bağla" ile eski modelleri kopyalamadan bağlayabilirsiniz.`
          );
        }
        break;
      }
      case 'openFolder': {
        const dir = this.backend.health?.models_dir ?? modelsDir();
        if (dir) {
          vscode.env.openExternal(vscode.Uri.file(dir));
        }
        break;
      }
    }
  }

  private html(): string {
    const webview = this.panel.webview;
    const nonce = crypto.randomBytes(16).toString('hex');
    const media = (f: string) => webview.asWebviewUri(vscode.Uri.joinPath(this.ctx.extensionUri, 'media', f));
    return `<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${webview.cspSource} data:; style-src ${webview.cspSource} 'unsafe-inline'; font-src ${webview.cspSource}; script-src 'nonce-${nonce}';">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="${media('webview.css')}">
<title>Modeller</title>
</head>
<body class="manager">
<div id="app"></div>
<script nonce="${nonce}" src="${media('dist/manager.js')}"></script>
</body>
</html>`;
  }

  private disposed = false;

  dispose() {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    ModelManagerPanel.current = undefined;
    if (this.refreshTimer) {
      clearTimeout(this.refreshTimer);
    }
    clearInterval(this.pollTimer);
    this.disposables.forEach((d) => d.dispose());
    this.panel.dispose();
  }
}
