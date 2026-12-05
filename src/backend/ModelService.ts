import * as vscode from 'vscode';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { BackendManager, baseDir, modelsDir } from './BackendManager';
import { BenchmarkResult, DownloadJob, DownloadRequest, LoadedModelInfo, LocalModel } from './BackendClient';
import { formatBytes } from '../util/gpu';

function modelsCachePath(): string {
  return path.join(baseDir(), 'models-cache.json');
}

/** Model listeleme, önbellekleme, yükleme, seçme ve indirme akışları (motor kapalıyken bile önbellekten listeler). */
export class ModelService implements vscode.Disposable {
  private _local: LocalModel[] = [];
  private _loading?: string;
  private _loadStatus = '';
  private _jobs = new Map<string, DownloadJob>();
  private _benchmarks = new Map<string, BenchmarkResult>();
  private _benchmarking?: string;
  private _idleTimer?: NodeJS.Timeout;
  private _lastActive = Date.now();
  private _activeTurns = 0;
  private _lastBackendState = '';
  private readonly _onDidChange = new vscode.EventEmitter<void>();
  readonly onDidChange = this._onDidChange.event;
  private disposables: vscode.Disposable[] = [];

  constructor(private readonly backend: BackendManager) {
    // Motor çalışmasa bile disk + önbellek üzerinden kurulu modelleri sıfır bellek maliyetiyle yükle
    this._local = this.loadOfflineModels();
    this.disposables.push(
      backend.onDidChange(() => {
        const st = backend.state;
        const becameReady = st === 'ready' && this._lastBackendState !== 'ready';
        this._lastBackendState = st;
        if (becameReady) {
          void this.refresh();
        }
        this._onDidChange.fire();
      }),
      vscode.workspace.onDidChangeConfiguration((e) => {
        if (e.affectsConfiguration('yerelAjan.idleUnloadMinutes')) {
          this.resetIdleTimer();
        }
        if (e.affectsConfiguration('yerelAjan.modelsDir')) {
          void this.refresh();
        }
      })
    );
    this.resetIdleTimer();
  }

  /** Kullanıcı etkileşimi olduğunda hareketsizlik sayacını sıfırlar. */
  touchActivity() {
    this._lastActive = Date.now();
    this.resetIdleTimer();
  }

  /** Süren bir ajan turu / üretim başladı: bitene kadar model hareketsizlikten boşaltılmaz. */
  beginActivity() {
    this._activeTurns++;
    this.touchActivity();
  }

  endActivity() {
    this._activeTurns = Math.max(0, this._activeTurns - 1);
    this.touchActivity();
  }

  private resetIdleTimer() {
    if (this._idleTimer) {
      clearTimeout(this._idleTimer);
      this._idleTimer = undefined;
    }
    const mins = this.cfg().get<number>('idleUnloadMinutes', 20);
    if (!mins || mins <= 0) {
      return;
    }
    const ms = mins * 60 * 1000;
    this._idleTimer = setTimeout(async () => {
      const inUse =
        this._activeTurns > 0 || !!this._benchmarking || !!this._loading || !!this.backend.health?.busy || this.jobs.some((j) => j.status === 'running');
      if (inUse) {
        this.touchActivity();
        return;
      }
      if (Date.now() - this._lastActive < ms - 1000) {
        this.resetIdleTimer();
        return;
      }
      try {
        const clients = this.backend.health?.clients ?? 1;
        const id = this.loaded?.id;
        if (id && clients <= 1) {
          await this.unload();
          this.backend.info(`Hareketsizlik süresi (${mins} dk) dolduğu için '${id}' GPU belleğinden boşaltıldı.`);
        }
        if (this.backend.state === 'ready' && clients <= 1) {
          await this.backend.stop(true);
          this.backend.info(`Yerel motor ${mins} dk kullanılmadığı için kapatıldı (bellek serbest). İlk kullanımda yeniden başlar.`);
          vscode.window.setStatusBarMessage('$(chip) Yerel Ajan: kullanılmadığı için uykuya alındı', 6000);
        }
      } catch {
        // yoksay
      }
    }, ms);
  }

  get local() {
    return this._local;
  }
  get loading() {
    return this._loading;
  }
  get loadStatus() {
    return this._loadStatus;
  }
  get loaded(): LoadedModelInfo | null | undefined {
    return this.backend.health?.loaded_model;
  }
  get jobs() {
    return [...this._jobs.values()];
  }
  get benchmarks(): Record<string, BenchmarkResult> {
    return Object.fromEntries(this._benchmarks.entries());
  }
  get benchmarking() {
    return this._benchmarking;
  }

  private cfg() {
    return vscode.workspace.getConfiguration('yerelAjan');
  }

  private requireClient() {
    const c = this.backend.client;
    if (!c) {
      throw new Error('Backend hazır değil.');
    }
    return c;
  }

  private saveModelsCache(list: LocalModel[]) {
    try {
      fs.mkdirSync(baseDir(), { recursive: true });
      fs.writeFileSync(modelsCachePath(), JSON.stringify({ modelsDir: modelsDir(), updated: Date.now(), items: list }), 'utf8');
    } catch {
      // önbellek yazılamasa da çalışmayı engellemez
    }
  }

  /**
   * Motor kapalıyken ("uykuda") bile kurulu modelleri gösterebilmek için:
   * 1) models-cache.json önbelleğini okur (silinmiş yolları eler),
   * 2) modelsDir, harici bağlantılar ve HF önbelleğini hızlıca kontrol ederek yeni eklenmiş modelleri de listeye katar.
   */
  private loadOfflineModels(): LocalModel[] {
    const byPath = new Map<string, LocalModel>();
    try {
      if (fs.existsSync(modelsCachePath())) {
        const raw = JSON.parse(fs.readFileSync(modelsCachePath(), 'utf8'));
        const items: LocalModel[] = Array.isArray(raw?.items) ? raw.items : [];
        for (const m of items) {
          if (m?.path && fs.existsSync(m.path)) {
            byPath.set(path.resolve(m.path).toLowerCase(), m);
          }
        }
      }
    } catch {
      // bozuk önbellek yok sayılır
    }
    try {
      for (const stub of scanDiskModelsLightweight(modelsDir())) {
        const key = path.resolve(stub.path).toLowerCase();
        if (!byPath.has(key)) {
          byPath.set(key, stub);
        }
      }
    } catch {
      // yoksay
    }
    return [...byPath.values()];
  }

  async refresh(): Promise<LocalModel[]> {
    const c = this.backend.client;
    if (!c) {
      this._local = this.loadOfflineModels();
      this._onDidChange.fire();
      return this._local;
    }
    try {
      this._local = await c.localModels(this.cfg().get<number>('contextLength', 8192));
      this.saveModelsCache(this._local);
      this._onDidChange.fire();
    } catch (e: any) {
      this.backend.info(`Model listesi alınamadı: ${e.message}`);
    }
    return this._local;
  }

  async load(modelId: string, opts?: { quantization?: string }): Promise<boolean> {
    if (this._loading) {
      vscode.window.showInformationMessage(`Şu anda zaten bir model yükleniyor: ${shortName(this._loading)}`);
      return false;
    }
    const client = this.requireClient();
    const quantization = opts?.quantization ?? this.cfg().get<string>('quantization', '4bit');
    this._loading = modelId;
    this._loadStatus = 'Yükleniyor...';
    this._onDidChange.fire();
    try {
      const info = await vscode.window.withProgress(
        { location: vscode.ProgressLocation.Window, title: `Yerel Ajan: ${shortName(modelId)} yükleniyor` },
        () =>
          client.loadModel(
            {
              model_id: modelId,
              quantization,
              dtype: this.cfg().get<string>('dtype', 'auto'),
              trust_remote_code: this.cfg().get<boolean>('trustRemoteCode', false),
              context_length: this.cfg().get<number>('contextLength', 8192),
            },
            (ev) => {
              this._loadStatus = `${ev.message || 'Yükleniyor...'} ${ev.elapsed ?? 0} sn${ev.vram_used ? ' · VRAM ' + formatBytes(ev.vram_used) : ''}`;
              this._onDidChange.fire();
            }
          )
      );
      this.backend.info(`Model yüklendi: ${info.id} (${info.quantization}, ${info.dtype}) ${info.load_seconds} sn, VRAM ${formatBytes(info.vram_after_load)}`);
      this.backend.setLoadedModel(info);
      await this.cfg().update('defaultModel', modelId, vscode.ConfigurationTarget.Global);
      await this.backend.refreshHealth();
      this.touchActivity();
      return true;
    } catch (e: any) {
      vscode.window.showErrorMessage(`Model yüklenemedi: ${e.message}`);
      return false;
    } finally {
      this._loading = undefined;
      this._loadStatus = '';
      this._onDidChange.fire();
    }
  }

  async unload() {
    await this.requireClient().unloadModel();
    this.backend.setLoadedModel(null);
    await this.backend.refreshHealth();
  }

  async applyContextLength(): Promise<void> {
    const loaded = this.loaded;
    if (loaded?.dtype === 'gguf' && !this._loading && this._activeTurns === 0) {
      await this.load(loaded.id);
    }
  }

  async runBenchmark(modelId?: string): Promise<BenchmarkResult | undefined> {
    if (this._benchmarking) {
      return;
    }
    const targetId = modelId ?? this.loaded?.id;
    if (!targetId) {
      vscode.window.showWarningMessage('Hız testi için önce bir model seçin veya yükleyin.');
      return;
    }
    if (this.loaded?.id !== targetId) {
      const ok = await this.load(targetId);
      if (!ok) {
        return;
      }
    }
    const client = this.requireClient();
    this._benchmarking = targetId;
    this._onDidChange.fire();
    try {
      const res = await vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: `⚡ Hız testi yapılıyor: ${shortName(targetId)}...` },
        () => client.benchmarkModel({ model_id: targetId, max_new_tokens: 36 })
      );
      this._benchmarks.set(targetId, res);
      this.touchActivity();
      this._onDidChange.fire();
      vscode.window.showInformationMessage(
        `⚡ ${shortName(targetId)} Hız Testi: ${res.tokens_per_second} tok/sn · İlk yanıt (TTFT): ${res.ttft_ms != null ? Math.round(res.ttft_ms) + ' ms' : '—'} · (${res.quantization})`
      );
      return res;
    } catch (e: any) {
      vscode.window.showErrorMessage(`Hız testi başarısız: ${e.message}`);
      return undefined;
    } finally {
      this._benchmarking = undefined;
      this._onDidChange.fire();
    }
  }

  async linkExternalFromDisk(): Promise<boolean> {
    const uris = await vscode.window.showOpenDialog({
      title: 'Bağlanacak Model Klasörünü veya .gguf Dosyasını Seçin',
      canSelectFiles: true,
      canSelectFolders: true,
      canSelectMany: false,
      openLabel: 'Modeli Bağla',
      filters: { 'Model / GGUF': ['gguf', 'safetensors', 'json'] },
    });
    if (!uris?.[0]) {
      return false;
    }
    let targetPath = uris[0].fsPath;
    if (/\.(safetensors|json)$/i.test(targetPath)) {
      targetPath = path.dirname(targetPath);
    }
    const defaultName = path.basename(targetPath).replace(/\.gguf$/i, '');
    const alias = await vscode.window.showInputBox({
      title: 'Model Takma Adı (İsteğe Bağlı)',
      prompt: 'Model listesinde görünecek isim',
      value: defaultName,
      ignoreFocusOut: true,
    });
    if (alias === undefined) {
      return false;
    }
    try {
      await this.requireClient().linkExternalModel(targetPath, alias.trim() || undefined);
      await this.refresh();
      vscode.window.showInformationMessage(`Harici model bağlandı: ${alias.trim() || defaultName}`);
      return true;
    } catch (e: any) {
      vscode.window.showErrorMessage(`Model bağlanamadı: ${e.message}`);
      return false;
    }
  }

  async autoLoad() {
    const models = await this.refresh();
    if (!this.cfg().get<boolean>('autoLoadModel', false) || this.loaded) {
      return;
    }
    const def = this.cfg().get<string>('defaultModel');
    const target = models.find((m) => m.id === def && !m.incomplete) ?? (models.length === 1 && !models[0].incomplete ? models[0] : undefined);
    if (target) {
      await this.load(target.id);
    }
  }

  async whenNotLoading(): Promise<void> {
    while (this._loading) {
      await new Promise<void>((resolve) => {
        const sub = this.onDidChange(() => {
          sub.dispose();
          resolve();
        });
      });
    }
  }

  async ensureLoaded(): Promise<boolean> {
    this.touchActivity();
    await this.whenNotLoading();
    if (this.loaded) {
      return true;
    }
    const models = await this.refresh();
    const def = this.cfg().get<string>('defaultModel');
    const readyModels = models.filter((m) => !m.incomplete);
    const target = readyModels.find((m) => m.id === def) ?? readyModels[0];
    if (!target) {
      return false;
    }
    return this.load(target.id);
  }

  async pick(): Promise<void> {
    const models = await this.refresh();
    const q = this.cfg().get<string>('quantization', '4bit');
    type Item = vscode.QuickPickItem & { id?: string; action?: string };
    const items: Item[] = models.map((m) => ({
      label: `${this.loaded?.id === m.id ? '$(check) ' : ''}${m.name} (${m.arch_label ?? (m.is_moe ? 'MoE' : 'Yoğun/Dense')})`,
      description: `${formatBytes(m.size)}${m.vram_estimate[q] ? ` · ~${formatBytes(m.vram_estimate[q])} VRAM (${q})` : ''} · ${m.fit[q] ?? ''}`,
      detail: m.incomplete ? '⚠ İndirme tamamlanmamış' : `${m.note ? m.note + ' · ' : ''}${m.recommended_settings ? '💡 ' + m.recommended_settings : m.id}`,
      id: m.id,
    }));
    items.push(
      { label: '', kind: vscode.QuickPickItemKind.Separator },
      { label: '$(cloud-download) Model indir...', action: 'download' },
      { label: '$(folder-opened) Harici diskten model bağla...', action: 'linkExternal' },
      { label: '$(server-process) Model yöneticisini aç', action: 'manager' }
    );
    const sel = await vscode.window.showQuickPick(items, { placeHolder: models.length ? 'Yerel model seç' : 'Henüz model yok — indirerek başlayın' });
    if (!sel) {
      return;
    }
    if (sel.action === 'download') {
      return void vscode.commands.executeCommand('yerelAjan.downloadModel');
    }
    if (sel.action === 'linkExternal') {
      await this.linkExternalFromDisk();
      return;
    }
    if (sel.action === 'manager') {
      return void vscode.commands.executeCommand('yerelAjan.openModelManager');
    }
    if (sel.id) {
      await this.load(sel.id);
    }
  }

  async promptDownload(prefill?: string) {
    const input =
      prefill ??
      (await vscode.window.showInputBox({
        title: 'Model indir',
        prompt: 'Hugging Face repo id (örn. Qwen/Qwen2.5-Coder-7B-Instruct) ya da doğrudan indirme linki (https://...)',
        placeHolder: 'Qwen/Qwen2.5-Coder-7B-Instruct',
        ignoreFocusOut: true,
      }));
    if (!input?.trim()) {
      return;
    }
    const v = input.trim();
    if (/^https?:\/\//i.test(v)) {
      const hfMatch = v.match(/huggingface\.co\/([^/?#]+\/[^/?#]+)/i);
      if (hfMatch && !/\/(resolve|File)\//i.test(v)) {
        return this.download({ source: 'hf', repo_id: hfMatch[1] });
      }
      const name = await vscode.window.showInputBox({
        title: 'Klasör adı',
        prompt: 'Dosya models klasöründe bu adla bir alt klasöre kaydedilecek (aynı modelin diğer dosyalarını da aynı klasöre indirin).',
        ignoreFocusOut: true,
      });
      if (name === undefined) {
        return;
      }
      return this.download({ source: 'url', url: v, name: name.trim() || undefined });
    }
    return this.download({ source: 'hf', repo_id: v });
  }

  async download(req: DownloadRequest): Promise<boolean> {
    const client = this.requireClient();
    let plan;
    try {
      plan = await vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: 'Model bilgisi alınıyor...' },
        () => client.downloadPlan(req)
      );
    } catch (e: any) {
      const pick = await vscode.window.showErrorMessage(e.message, ...(e.status === 403 ? ['Token Ayarla'] : []));
      if (pick) {
        await vscode.commands.executeCommand('yerelAjan.setHfToken');
      }
      return false;
    }
    const q = this.cfg().get<string>('quantization', '4bit');
    const remaining = Math.max(0, plan.total_bytes - plan.already_bytes);
    const lines = [
      `${req.repo_id ?? req.url}`,
      `Dosya: ${plan.files.length} · Boyut: ${formatBytes(plan.total_bytes)}${plan.already_bytes ? ` (diskte ${formatBytes(plan.already_bytes)} var)` : ''}`,
      `Boş disk: ${formatBytes(plan.disk_free)}`,
      plan.vram_estimate[q] ? `Tahmini VRAM (${q}): ${formatBytes(plan.vram_estimate[q])} / ${formatBytes(plan.vram_total)} → ${plan.fit[q]}` : '',
      plan.safetensors === false ? '⚠ safetensors yok (.bin/pickle) — yüklemek için trustRemoteCode gerekir.' : '',
    ].filter(Boolean);
    if (remaining > plan.disk_free) {
      vscode.window.showErrorMessage(`Yetersiz disk alanı: ${formatBytes(remaining)} gerekli, ${formatBytes(plan.disk_free)} boş.`);
      return false;
    }
    const ok = await vscode.window.showInformationMessage('Modeli indir?', { modal: true, detail: lines.join('\n') }, 'İndir');
    if (ok !== 'İndir') {
      return false;
    }
    let id: string;
    try {
      ({ id } = await client.downloadStart(req));
    } catch (e: any) {
      vscode.window.showErrorMessage(`İndirme başlatılamadı: ${e.message ?? e}`);
      return false;
    }
    return this.track(id, req.repo_id ?? req.name ?? req.url ?? 'model');
  }

  private track(id: string, label: string): Promise<boolean> {
    const client = this.requireClient();
    return new Promise((resolve) => {
      vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: `İndiriliyor: ${shortName(label)}`, cancellable: true },
        async (progress, token) => {
          token.onCancellationRequested(() => client.cancelDownload(id, true));
          let lastPct = 0;
          const job = await client
            .watchDownload(id, (j) => {
              this._jobs.set(id, j);
              this._onDidChange.fire();
              const pct = j.total ? (j.downloaded / j.total) * 100 : 0;
              progress.report({
                increment: pct - lastPct,
                message: `${pct.toFixed(1)}% · ${formatBytes(j.downloaded)}/${formatBytes(j.total)} · ${formatBytes(j.speed)}/s${j.eta ? ` · ${fmtEta(j.eta)} kaldı` : ''}`,
              });
              lastPct = pct;
            })
            .catch((e) => {
              this.backend.info(`İndirme izlenemedi: ${e.message}`);
              return undefined;
            });
          await this.refresh();
          if (job?.status === 'done') {
            const choice = await vscode.window.showInformationMessage(`${shortName(label)} indirildi.`, 'Şimdi Yükle');
            if (choice) {
              const resNorm = job.result ? path.resolve(job.result).toLowerCase() : '';
              const m =
                this._local.find((x) => resNorm && (path.resolve(x.path).toLowerCase() === resNorm || path.resolve(x.path).toLowerCase().startsWith(resNorm + path.sep))) ??
                this._local.find((x) => x.id === label || x.name === label);
              if (m) {
                this.load(m.id);
              }
            }
            resolve(true);
          } else if (job?.status === 'error') {
            vscode.window.showErrorMessage(`İndirme başarısız: ${job.error}`);
            resolve(false);
          } else {
            if (job?.status === 'paused') {
              vscode.window.showInformationMessage('İndirme duraklatıldı. Aynı modeli tekrar indirince kaldığı yerden devam eder.');
            }
            resolve(false);
          }
        }
      );
    });
  }

  async cancelDownload(id: string, pause: boolean) {
    await this.requireClient().cancelDownload(id, pause);
    if (!pause) {
      await this.refresh();
    }
  }

  async remove(modelId: string): Promise<boolean> {
    const m = this._local.find((x) => x.id === modelId);
    const linked = m?.source_tag === 'harici disk';
    const detail = linked
      ? 'Yalnızca bağlantı kaldırılır; harici diskteki dosyalar silinmez.'
      : m?.source_tag === 'HF önbellek'
        ? `Model, Hugging Face önbelleğinden (${m.path}) kalıcı olarak silinir. Bu önbelleği kullanan diğer araçlar da modeli yeniden indirmek zorunda kalır.`
        : `Klasör kalıcı olarak silinir${m ? `: ${m.path}` : ''}`;
    const action = linked ? 'Bağlantıyı Kaldır' : 'Sil';
    const ok = await vscode.window.showWarningMessage(linked ? `'${modelId}' bağlantısı kaldırılsın mı?` : `'${modelId}' diskten silinsin mi?`, { modal: true, detail }, action);
    if (ok !== action) {
      return false;
    }
    await this.requireClient().deleteModel(modelId);
    await this.refresh();
    await this.backend.refreshHealth();
    return true;
  }

  dispose() {
    if (this._idleTimer) {
      clearTimeout(this._idleTimer);
    }
    this.disposables.forEach((d) => d.dispose());
  }
}

export function shortName(id: string) {
  return id.split('/').pop() ?? id;
}

function fmtEta(s: number) {
  if (s < 60) {
    return `${Math.round(s)} sn`;
  }
  if (s < 3600) {
    return `${Math.round(s / 60)} dk`;
  }
  return `${(s / 3600).toFixed(1)} sa`;
}

/** Python süreci çalışmazken bile yeni indirilmiş / klasöre atılmış modelleri milisaniyeler içinde keşfeder. */
function scanDiskModelsLightweight(mdir: string): LocalModel[] {
  const out: LocalModel[] = [];
  const makeStub = (id: string, name: string, p: string, size: number, gguf: boolean, sourceTag: string | null = null, incomplete = false): LocalModel => ({
    id,
    name,
    path: p,
    size,
    params: null,
    pre_quantized: gguf,
    gguf,
    arch_label: gguf ? 'GGUF' : 'Safetensors',
    capabilities: ['Yerel Model'],
    source_tag: sourceTag,
    safetensors: !gguf,
    vram_estimate: { '4bit': null, '8bit': null, none: null },
    fit: { '4bit': 'hazır', '8bit': 'hazır', none: 'hazır' },
    incomplete,
    total_bytes: null,
    progress: null,
  });

  if (fs.existsSync(mdir)) {
    for (const ent of fs.readdirSync(mdir, { withFileTypes: true })) {
      const full = path.join(mdir, ent.name);
      if (ent.isFile() && /\.gguf$/i.test(ent.name) && !/^(mmproj|imatrix|vocab)/i.test(ent.name) && (!/-\d{5}-of-\d{5}\.gguf$/i.test(ent.name) || /-00001-of-\d{5}\.gguf$/i.test(ent.name))) {
        out.push(makeStub(ent.name, ent.name.replace(/\.gguf$/i, ''), full, safeStatSize(full), true));
      } else if (ent.isDirectory() && !ent.name.startsWith('.')) {
        const files = safeReaddir(full);
        const hasGguf = files.some((f) => /\.gguf$/i.test(f));
        const hasSt = files.some((f) => /\.safetensors$/i.test(f)) || files.includes('config.json');
        const hasPart = files.some((f) => /\.part$/i.test(f));
        if (hasGguf || hasSt || hasPart) {
          let id = ent.name.replace(/__/g, '/');
          let incomplete = hasPart;
          const metaFile = path.join(full, '.yerel-ajan.json');
          if (fs.existsSync(metaFile)) {
            try {
              const meta = JSON.parse(fs.readFileSync(metaFile, 'utf8'));
              if (meta?.repo_id) {
                id = meta.repo_id;
              }
              if (meta?.complete === false) {
                incomplete = true;
              }
            } catch {
              // yoksay
            }
          }
          const size = files.reduce((s, f) => s + safeStatSize(path.join(full, f)), 0);
          out.push(makeStub(id, ent.name.split('__').pop() ?? ent.name, full, size, hasGguf, null, incomplete));
        }
      }
    }
    const linksFile = path.join(mdir, '.yerel-ajan-links.json');
    if (fs.existsSync(linksFile)) {
      try {
        const links = JSON.parse(fs.readFileSync(linksFile, 'utf8'));
        if (Array.isArray(links)) {
          for (const l of links) {
            if (l?.path && l?.id && fs.existsSync(l.path)) {
              out.push(makeStub(l.id, l.name || path.basename(l.path), l.path, safeStatSize(l.path), /\.gguf$/i.test(l.path), 'harici disk'));
            }
          }
        }
      } catch {
        // yoksay
      }
    }
  }

  const hfHub = process.env.HF_HUB_CACHE || path.join(process.env.HF_HOME || path.join(os.homedir(), '.cache', 'huggingface'), 'hub');
  if (fs.existsSync(hfHub)) {
    for (const ent of fs.readdirSync(hfHub, { withFileTypes: true })) {
      if (!ent.isDirectory() || !ent.name.startsWith('models--') || ent.name.includes('tiny-gpt2')) {
        continue;
      }
      const snapsDir = path.join(hfHub, ent.name, 'snapshots');
      if (!fs.existsSync(snapsDir)) {
        continue;
      }
      for (const snap of safeReaddir(snapsDir)) {
        const sd = path.join(snapsDir, snap);
        const files = safeReaddir(sd);
        const hasGguf = files.some((f) => /\.gguf$/i.test(f));
        const hasSt = files.some((f) => /\.safetensors$/i.test(f));
        if (hasGguf || hasSt) {
          const repoId = ent.name.slice('models--'.length).replace(/--/g, '/');
          const size = files.reduce((s, f) => s + safeStatSize(path.join(sd, f)), 0);
          out.push(makeStub(repoId, repoId.split('/').pop() ?? repoId, sd, size, hasGguf, 'HF önbellek'));
          break;
        }
      }
    }
  }
  return out;
}

function safeReaddir(dir: string): string[] {
  try {
    return fs.readdirSync(dir);
  } catch {
    return [];
  }
}

function safeStatSize(p: string): number {
  try {
    const st = fs.statSync(p);
    return st.isFile() ? st.size : 0;
  } catch {
    return 0;
  }
}
