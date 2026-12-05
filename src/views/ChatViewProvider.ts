import * as vscode from 'vscode';
import * as crypto from 'crypto';
import { BackendManager } from '../backend/BackendManager';
import { ModelService } from '../backend/ModelService';
import { AgentLoop, AgentUI, isSyntheticUser } from '../agent/AgentLoop';
import { Mode } from '../agent/prompts';
import { ToolExecutor } from '../agent/tools';
import { Attachment, mentionsInText, renderAttachments, suggestMentions } from '../context/Mentions';
import { parseSlash, SLASH_COMMANDS } from '../context/SlashCommands';
import { Conversation, History, TelemetryBadge, ViewItem } from '../storage/History';
import { formatBytes } from '../util/gpu';

export const CHAT_VIEW_IDS = ['yerelAjan.chatSecondary', 'yerelAjan.chat'];

export class ChatViewProvider implements vscode.WebviewViewProvider, vscode.Disposable {
  private view?: vscode.WebviewView;
  private viewReady = false;
  private conv: Conversation;
  private mode: Mode = 'agent';
  private abort?: AbortController;
  private approvals = new Map<string, { resolve: (ok: boolean) => void; showDiff?: () => void }>();
  private toolSeq = 0;
  private currentTool?: string;
  private disposables: vscode.Disposable[] = [];
  private pendingPost: any[] = [];
  private lastBackendState = '';

  constructor(
    private readonly ctx: vscode.ExtensionContext,
    private readonly backend: BackendManager,
    private readonly models: ModelService,
    private readonly history: History,
    private readonly agent: AgentLoop,
    private readonly tools: ToolExecutor
  ) {
    this.mode = ctx.globalState.get<Mode>('yerelAjan.mode', 'agent');
    this.conv = History.newConversation(this.mode);
    this.disposables.push(
      models.onDidChange(() => {
        const state = this.backend.state;
        const becameReady = state === 'ready' && this.lastBackendState !== 'ready';
        this.lastBackendState = state;
        this.pushState();
        if (becameReady) {
          void this.models.refresh().then((local) => {
            if (!local.length) {
              this.pushRecommended();
            }
          });
        }
      }),
      vscode.window.onDidChangeActiveTextEditor(() => this.pushActiveEditor())
    );
  }

  resolveWebviewView(view: vscode.WebviewView): void {
    this.view = view;
    this.viewReady = false;
    const media = vscode.Uri.joinPath(this.ctx.extensionUri, 'media');
    view.webview.options = { enableScripts: true, localResourceRoots: [media] };
    view.webview.html = this.html(view.webview);
    view.webview.onDidReceiveMessage((m) => this.onMessage(m).catch((e) => this.post({ type: 'error', message: String(e.message ?? e) })));
    view.onDidChangeVisibility(() => {
      if (view.visible) {
        this.pushState();
      }
    });
    view.onDidDispose(() => {
      if (this.view === view) {
        this.view = undefined;
        this.viewReady = false;
      }
    });
  }

  supportsSecondarySidebar = true;

  reveal() {
    if (this.view) {
      this.view.show(true);
    } else {
      vscode.commands.executeCommand(`${CHAT_VIEW_IDS[this.supportsSecondarySidebar ? 0 : 1]}.focus`);
    }
  }

  private static readonly QUEUEABLE = new Set(['addAttachment', 'prefill', 'error', 'notice']);

  private post(msg: any) {
    if (this.view && this.viewReady) {
      this.view.webview.postMessage(msg);
    } else if (ChatViewProvider.QUEUEABLE.has(msg?.type) && this.pendingPost.length < 50) {
      this.pendingPost.push(msg);
    }
  }

  // ---------------------------------------------------------------- durum

  pushState() {
    if (!this.view) {
      return;
    }
    const h = this.backend.health;
    const loaded = this.models.loaded;
    const cfg = vscode.workspace.getConfiguration('yerelAjan');
    const q = cfg.get<string>('quantization', '4bit');
    const contextLength = cfg.get<number>('contextLength', 8192);
    const temperature = cfg.get<number>('temperature', 0.2);
    const enableThinking = cfg.get<boolean>('enableThinking', true);
    this.post({
      type: 'state',
      backend: this.backend.state,
      shared: this.backend.shared,
      error: this.backend.error,
      gpu: h?.gpu?.name ?? this.backend.gpu?.name ?? null,
      vram: h ? `${formatBytes(h.vram_used)} / ${formatBytes(h.vram_total)}` : null,
      loaded: loaded ? { id: loaded.id, quantization: loaded.quantization } : null,
      defaultModel: cfg.get<string>('defaultModel') || null,
      loading: this.models.loading ?? null,
      loadStatus: this.models.loadStatus,
      models: this.models.local.map((m) => ({
        id: m.id,
        name: m.name,
        size: formatBytes(m.size),
        fit: m.fit[q] ?? 'hazır',
        incomplete: m.incomplete,
        progress: m.progress,
        quants: Object.fromEntries(
          ['4bit', '8bit', 'none'].map((k) => [
            k,
            { vram: m.vram_estimate[k] ? formatBytes(m.vram_estimate[k]) : '—', fit: m.fit[k] ?? 'hazır' },
          ])
        ),
      })),
      mode: this.mode,
      busy: !!this.abort,
      quantization: q,
      contextLength,
      temperature,
      enableThinking,
      slash: SLASH_COMMANDS,
      jobs: this.models.jobs
        .filter((j) => j.status === 'running')
        .map((j) => ({ id: j.id, label: j.label, pct: j.total ? Math.round((j.downloaded / j.total) * 100) : 0 })),
    });
  }

  private pushActiveEditor() {
    const ed = vscode.window.activeTextEditor;
    if (ed && ed.document.uri.scheme === 'file') {
      this.post({ type: 'activeEditor', label: vscode.workspace.asRelativePath(ed.document.uri), path: ed.document.uri.fsPath });
    } else if (!ed) {
      this.post({ type: 'activeEditor', label: null });
    }
  }

  private async pushRecommended() {
    const c = this.backend.client;
    if (!c) {
      return;
    }
    try {
      const rec = await c.recommendedModels(vscode.workspace.getConfiguration('yerelAjan').get<number>('contextLength', 8192));
      const q = vscode.workspace.getConfiguration('yerelAjan').get<string>('quantization', '4bit');
      this.post({
        type: 'recommended',
        items: rec.map((r) => ({ id: r.id, name: r.name, note: r.note, size: `${r.size_gb} GB`, vram: formatBytes(r.vram_estimate[q]), fit: r.fit[q], installed: r.installed, gated: !!r.gated })),
      });
    } catch {
      // backend henüz hazır değil
    }
  }

  // ---------------------------------------------------------------- mesajlar

  /** Bu mesajlar çalışan bir motor gerektirir; motor uykudaysa önce uyandırılır. */
  private static readonly NEEDS_BACKEND = new Set(['wake', 'loadModel', 'pickModel', 'download', 'downloadPrompt', 'linkExternal']);

  private async onMessage(m: any) {
    if (ChatViewProvider.NEEDS_BACKEND.has(m.type) && !this.backend.client) {
      await vscode.commands.executeCommand('yerelAjan.startBackend');
      if (!this.backend.client) {
        if (this.backend.state !== 'needsSetup') {
          this.post({ type: 'error', message: this.backend.error ?? 'Yerel motor başlatılamadı.' });
        }
        return;
      }
    }
    switch (m.type) {
      case 'wake':
        this.pushState();
        break;
      case 'stopBackend':
        await vscode.commands.executeCommand('yerelAjan.stopBackend');
        break;
      case 'ready': {
        this.viewReady = true;
        const queued = this.pendingPost.splice(0);
        await this.models.refresh();
        this.pushState();
        this.pushActiveEditor();
        this.post({ type: 'conversation', view: this.conv.view });
        queued.forEach((p) => this.post(p));
        if (this.backend.client && !this.models.local.length) {
          this.pushRecommended();
        }
        break;
      }
      case 'send':
        await this.send(String(m.text ?? ''), (m.attachments ?? []) as Attachment[]);
        break;
      case 'regenerate':
        await this.regenerateLast();
        break;
      case 'editMessage':
        await this.editAndResend(Number(m.viewIndex), String(m.text ?? ''));
        break;
      case 'revertCheckpoint':
        await this.handleRevertCheckpoint(String(m.id ?? ''));
        break;
      case 'stop':
        this.stop();
        break;
      case 'newChat':
        this.newChat();
        break;
      case 'history':
        await this.showHistory();
        break;
      case 'setMode':
        if (m.mode === 'ask' || m.mode === 'edit' || m.mode === 'agent') {
          this.mode = m.mode;
          this.ctx.globalState.update('yerelAjan.mode', this.mode);
        }
        this.pushState();
        break;
      case 'loadModel':
        await this.models.load(m.id);
        break;
      case 'setDefaultModel':
        await vscode.workspace.getConfiguration('yerelAjan').update('defaultModel', String(m.id ?? ''), vscode.ConfigurationTarget.Global);
        this.pushState();
        break;
      case 'unloadModel':
        if (this.backend.client) {
          await this.models.unload();
        }
        this.pushState();
        break;
      case 'setQuant': {
        if (!['4bit', '8bit', 'none'].includes(m.quant)) {
          break;
        }
        await vscode.workspace.getConfiguration('yerelAjan').update('quantization', m.quant, vscode.ConfigurationTarget.Global);
        const loaded = this.models.loaded;
        if (this.backend.client && loaded && loaded.quantization !== m.quant) {
          await this.models.load(loaded.id, { quantization: m.quant });
        }
        this.pushState();
        break;
      }
      case 'setContextLength': {
        const ctxLen = Math.max(1024, Math.floor(Number(m.contextLength)) || 8192);
        await vscode.workspace.getConfiguration('yerelAjan').update('contextLength', ctxLen, vscode.ConfigurationTarget.Global);
        await this.models.refresh();
        if (this.backend.client && !this.abort) {
          await this.models.applyContextLength();
        }
        this.pushState();
        break;
      }
      case 'setTemperature': {
        const temp = Math.max(0, Math.min(2, Number(m.temperature ?? 0.2)));
        await vscode.workspace.getConfiguration('yerelAjan').update('temperature', temp, vscode.ConfigurationTarget.Global);
        this.pushState();
        break;
      }
      case 'setEnableThinking': {
        await vscode.workspace.getConfiguration('yerelAjan').update('enableThinking', !!m.enableThinking, vscode.ConfigurationTarget.Global);
        this.pushState();
        break;
      }
      case 'cancelJob':
        if (this.backend.client) {
          await this.models.cancelDownload(String(m.id), !!m.pause);
        }
        this.pushState();
        break;
      case 'pickModel':
        await this.models.pick();
        break;
      case 'download':
        await this.models.download({ source: 'hf', repo_id: m.id });
        this.pushRecommended();
        break;
      case 'downloadPrompt':
        await this.models.promptDownload();
        break;
      case 'linkExternal':
        await this.models.linkExternalFromDisk();
        break;
      case 'openManager':
        vscode.commands.executeCommand('yerelAjan.openModelManager');
        break;
      case 'openProjectRules':
        vscode.commands.executeCommand('yerelAjan.openProjectRules');
        break;
      case 'setup':
        vscode.commands.executeCommand('yerelAjan.setupPython');
        break;
      case 'restart':
        vscode.commands.executeCommand('yerelAjan.restartBackend');
        break;
      case 'logs':
        this.backend.backendLog.show();
        break;
      case 'mentionQuery':
        this.post({ type: 'mentionResults', items: await suggestMentions(String(m.q ?? '')) });
        break;
      case 'addContext':
        await this.pickContext();
        break;
      case 'approve': {
        const a = this.approvals.get(m.id);
        if (a) {
          this.approvals.delete(m.id);
          a.resolve(!!m.ok);
        }
        break;
      }
      case 'showDiff':
        this.approvals.get(m.id)?.showDiff?.();
        break;
      case 'applyCode':
        await this.applyCode(String(m.code));
        break;
      case 'runInTerminal': {
        const t = vscode.window.terminals.find((x) => x.name === 'Yerel Ajan') ?? vscode.window.createTerminal({ name: 'Yerel Ajan', cwd: this.tools.root() });
        t.show();
        t.sendText(String(m.code), false);
        break;
      }
      case 'openFile': {
        try {
          const uri = this.tools.resolve(String(m.path));
          await vscode.window.showTextDocument(uri, { preview: true });
        } catch (e: any) {
          vscode.window.showWarningMessage(e.message);
        }
        break;
      }
    }
  }

  private async handleRevertCheckpoint(id: string) {
    if (!id) {
      return;
    }
    try {
      const files = await this.tools.diff.revertCheckpoint(id);
      if (!files.length) {
        vscode.window.showInformationMessage('Bu değişiklik zaten geri alınmış veya yedek bulunamadı.');
        return;
      }
      for (const item of this.conv.view) {
        if ((item.type === 'checkpoint' && item.id === id) || (item.type === 'tool' && item.revertId === id)) {
          item.reverted = true;
        }
      }
      const msg = `↩ Değişiklikler eski haline döndürüldü: ${files.join(', ')}`;
      this.conv.view.push({ type: 'notice', text: msg });
      await this.history.save(this.conv);
      this.post({ type: 'checkpointReverted', id, files, message: msg });
    } catch (e: any) {
      vscode.window.showErrorMessage(`Geri alma hatası: ${e.message ?? e}`);
    }
  }

  /**
   * Mesaj düzenlenirken ya da yanıt yeniden üretilirken o noktadan sonraki turlarda dosya değiştirilmişse
   * checkpoint kartlarının sessizce kaybolmasını önler: kullanıcıya geri almayı önerir, "Dosyalara Dokunma"
   * seçilirse aktif checkpoint kartlarını korur.
   */
  private async handlePendingCheckpointsBeforeRewrite(fromViewIdx: number): Promise<ViewItem[] | undefined> {
    const activeCheckpoints = this.conv.view
      .slice(fromViewIdx)
      .filter((v): v is Extract<ViewItem, { type: 'checkpoint' }> => v.type === 'checkpoint' && !v.reverted && this.tools.diff.hasCheckpoint(v.id));
    if (!activeCheckpoints.length) {
      return [];
    }
    const changedFiles = [...new Set(activeCheckpoints.flatMap((c) => c.files))];
    const choice = await vscode.window.showWarningMessage(
      `Önceki turda ${changedFiles.length} dosya değiştirilmişti (${changedFiles.slice(0, 3).join(', ')}). Yeniden çalıştırmadan önce geri alınsın mı?`,
      'Geri Al ve Devam Et',
      'Dosyalara Dokunma'
    );
    if (!choice) {
      return undefined; // kullanıcı vazgeçti
    }
    if (choice === 'Geri Al ve Devam Et') {
      for (const cp of [...activeCheckpoints].reverse()) {
        await this.tools.diff.revertCheckpoint(cp.id);
      }
      return [];
    }
    // Dosyalara dokunulmadıysa "Geri Al" kartları ekrandan silinmesin
    return activeCheckpoints;
  }

  private async regenerateLast() {
    if (this.abort) {
      return;
    }
    let lastUserMsgIdx = -1;
    for (let i = this.conv.messages.length - 1; i >= 0; i--) {
      if (this.conv.messages[i].role === 'user' && !isSyntheticUser(this.conv.messages[i].content)) {
        lastUserMsgIdx = i;
        break;
      }
    }
    let lastUserViewIdx = -1;
    for (let i = this.conv.view.length - 1; i >= 0; i--) {
      if (this.conv.view[i].type === 'user') {
        lastUserViewIdx = i;
        break;
      }
    }
    if (lastUserMsgIdx === -1 || lastUserViewIdx === -1) {
      return;
    }
    const preserved = await this.handlePendingCheckpointsBeforeRewrite(lastUserViewIdx + 1);
    if (preserved === undefined) {
      return;
    }
    this.conv.messages.splice(lastUserMsgIdx + 1);
    this.conv.view.splice(lastUserViewIdx + 1, this.conv.view.length, ...preserved);
    this.post({ type: 'conversation', view: this.conv.view });
    await this.runAgentTurn(this.mode);
  }

  private async editAndResend(viewIndex: number, newText: string) {
    const trimmed = newText.trim();
    if (!trimmed || this.abort) {
      return;
    }
    const preserved = await this.handlePendingCheckpointsBeforeRewrite(viewIndex);
    if (preserved === undefined) {
      return;
    }
    const prevItem = this.conv.view[viewIndex];
    const prevAttachments = prevItem?.type === 'user' ? (prevItem.rawAttachments ?? []) : [];

    let userOrdinal = 0;
    for (let i = 0; i < viewIndex && i < this.conv.view.length; i++) {
      if (this.conv.view[i].type === 'user') {
        userOrdinal++;
      }
    }
    let msgIdx = -1;
    let seenUsers = 0;
    for (let i = 0; i < this.conv.messages.length; i++) {
      if (this.conv.messages[i].role === 'user' && !isSyntheticUser(this.conv.messages[i].content)) {
        if (seenUsers === userOrdinal) {
          msgIdx = i;
          break;
        }
        seenUsers++;
      }
    }
    if (msgIdx !== -1) {
      this.conv.messages.splice(msgIdx);
    }
    if (viewIndex >= 0 && viewIndex < this.conv.view.length) {
      this.conv.view.splice(viewIndex, this.conv.view.length, ...preserved);
    }
    this.post({ type: 'conversation', view: this.conv.view });
    await this.send(trimmed, prevAttachments);
  }

  private async pickContext() {
    const files = await vscode.workspace.findFiles('**/*', '{**/node_modules/**,**/.git/**,**/dist/**,**/out/**,**/.venv/**,**/__pycache__/**}', 500);
    type Item = vscode.QuickPickItem & { att: Attachment };
    const items: Item[] = [
      { label: '$(selection) Seçim', att: { kind: 'selection', label: 'seçim' } },
      { label: '$(warning) Problemler', att: { kind: 'problems', label: 'problems' } },
      { label: '', kind: vscode.QuickPickItemKind.Separator, att: { kind: 'problems', label: '' } },
      ...files.map((f) => ({ label: `$(file) ${vscode.workspace.asRelativePath(f)}`, att: { kind: 'file', path: f.fsPath, label: vscode.workspace.asRelativePath(f) } as Attachment })),
    ];
    const picks = await vscode.window.showQuickPick(items, { canPickMany: true, placeHolder: 'Sohbete eklenecek bağlam' });
    for (const p of picks ?? []) {
      this.addAttachment(this.snapshotSelection(p.att));
    }
  }

  private snapshotSelection(att: Attachment): Attachment {
    if (att.kind !== 'selection' || att.text) {
      return att;
    }
    const ed = vscode.window.activeTextEditor;
    if (!ed || ed.selection.isEmpty) {
      return att;
    }
    const rel = vscode.workspace.asRelativePath(ed.document.uri);
    return {
      kind: 'selection',
      label: `${rel.split(/[\\/]/).pop()}:${ed.selection.start.line + 1}-${ed.selection.end.line + 1}`,
      path: ed.document.uri.fsPath,
      text: ed.document.getText(ed.selection),
      startLine: ed.selection.start.line + 1,
    };
  }

  addAttachment(att: Attachment) {
    this.reveal();
    this.post({ type: 'addAttachment', att: this.snapshotSelection(att) });
  }

  async runPrompt(text: string) {
    this.reveal();
    const sel = this.snapshotSelection({ kind: 'selection', label: 'seçim' });
    for (let i = 0; i < 30 && !this.viewReady; i++) {
      await new Promise((r) => setTimeout(r, 100));
    }
    await this.send(text, sel.kind === 'selection' && sel.text ? [sel] : []);
  }

  private async applyCode(code: string) {
    const active = vscode.window.activeTextEditor;
    const ed = (active?.document.uri.scheme === 'file' ? active : undefined) ?? vscode.window.visibleTextEditors.find((e) => e.document.uri.scheme === 'file') ?? active;
    if (!ed) {
      vscode.window.showWarningMessage('Kodu imlece eklemek için bir dosya açın.');
      return;
    }
    await ed.edit((b) => {
      if (ed.selection.isEmpty) {
        b.insert(ed.selection.active, code);
      } else {
        b.replace(ed.selection, code);
      }
    });
    vscode.window.showTextDocument(ed.document, ed.viewColumn);
  }

  // ---------------------------------------------------------------- sohbet

  newChat() {
    this.stop();
    this.conv = History.newConversation(this.mode);
    this.post({ type: 'conversation', view: [] });
    this.pushState();
  }

  async showHistory() {
    const list = await this.history.list();
    type Item = vscode.QuickPickItem & { id: string; action?: 'clearAll' };
    const qp = vscode.window.createQuickPick<Item>();
    const del: vscode.QuickInputButton = { iconPath: new vscode.ThemeIcon('trash'), tooltip: 'Sil' };
    qp.placeholder = list.length ? 'Sohbet geçmişi' : 'Henüz kayıtlı sohbet yok';
    const items: Item[] = list.map((c) => ({
      id: c.id,
      label: c.title,
      description: new Date(c.updated).toLocaleString('tr-TR'),
      detail: c.model,
      buttons: [del],
    }));
    if (items.length > 1) {
      items.push(
        { id: '__sep__', label: '', kind: vscode.QuickPickItemKind.Separator },
        { id: '__clear__', label: '$(trash) Tüm Sohbet Geçmişini Temizle', action: 'clearAll' }
      );
    }
    qp.items = items;
    qp.onDidTriggerItemButton(async (e) => {
      await this.history.delete(e.item.id);
      qp.items = qp.items.filter((i) => i.id !== e.item.id);
    });
    qp.onDidAccept(async () => {
      const sel = qp.selectedItems[0];
      qp.hide();
      if (!sel) {
        return;
      }
      if (sel.action === 'clearAll') {
        const ok = await vscode.window.showWarningMessage('Tüm kayıtlı sohbet geçmişi silinsin mi?', { modal: true }, 'Tümünü Sil');
        if (ok === 'Tümünü Sil') {
          await this.history.clearAll();
          vscode.window.showInformationMessage('Sohbet geçmişi temizlendi.');
        }
        return;
      }
      const c = await this.history.load(sel.id);
      if (c) {
        this.stop();
        this.conv = c;
        this.post({ type: 'conversation', view: c.view });
        this.reveal();
      }
    });
    qp.onDidHide(() => qp.dispose());
    qp.show();
  }

  stop() {
    if (this.abort) {
      this.abort.abort();
      this.backend.client?.cancelChat().catch(() => undefined);
    }
    for (const a of this.approvals.values()) {
      a.resolve(false);
    }
    this.approvals.clear();
  }

  private async send(rawText: string, attachments: Attachment[]) {
    let text = rawText.trim();
    if (!text && !attachments.length) {
      return;
    }
    if (this.abort) {
      this.post({ type: 'prefill', text: rawText });
      vscode.window.showInformationMessage('Yerel Ajan hâlâ yanıt üretiyor. Önce durdurun.');
      return;
    }
    let mode = this.mode;
    const slash = parseSlash(text);
    if (slash?.kind === 'action') {
      if (slash.action === 'clear') {
        return this.newChat();
      }
      if (slash.action === 'model') {
        if (!this.backend.client) {
          await vscode.commands.executeCommand('yerelAjan.startBackend');
        }
        return this.backend.client ? this.models.pick() : undefined;
      }
      if (slash.action === 'download') {
        if (!this.backend.client) {
          await vscode.commands.executeCommand('yerelAjan.startBackend');
        }
        return this.backend.client ? void this.models.promptDownload(slash.arg) : undefined;
      }
    } else if (slash?.kind === 'prompt') {
      text = slash.text;
      mode = slash.mode ?? mode;
      if (slash.needsSelection && !attachments.some((a) => a.kind === 'selection' || a.kind === 'file' || a.kind === 'activeFile')) {
        const sel = this.snapshotSelection({ kind: 'selection', label: 'seçim' });
        attachments = [...attachments, sel.kind === 'selection' && sel.text ? sel : { kind: 'activeFile', label: 'aktif-dosya' }];
      }
    }

    const all = [...attachments, ...(await mentionsInText(text))];
    const seen = new Set<string>();
    const unique = all.filter((a) => {
      const k = `${a.kind}:${'path' in a ? a.path : a.label}:${'text' in a ? a.text?.length : ''}`;
      return seen.has(k) ? false : (seen.add(k), true);
    });
    const ctxText = await renderAttachments(unique);
    const content = ctxText ? `${ctxText}\n\n---\n\n${text}` : text;

    const userViewIdx = this.conv.view.length;
    this.conv.messages.push({ role: 'user', content });
    this.conv.view.push({ type: 'user', text: rawText.trim() || text, attachments: unique.map((a) => a.label), rawAttachments: attachments });
    if (this.conv.title === 'Yeni sohbet') {
      this.conv.title = (rawText.trim() || text).slice(0, 60);
    }
    this.post({ type: 'userMessage', text: rawText.trim() || text, attachments: unique.map((a) => a.label), viewIndex: userViewIdx });

    await this.runAgentTurn(mode);
  }

  private async prepareTurn(signal: AbortSignal, fail: (message: string) => void) {
    if (!this.backend.client) {
      await vscode.commands.executeCommand('yerelAjan.startBackend');
      if (!this.backend.client) {
        if (!signal.aborted) {
          fail(
            this.backend.state === 'needsSetup'
              ? 'Önce Python ortamını kurun (bildirimdeki "Şimdi Kur" ya da "Yerel Ajan: Python Ortamını Kur / Onar" komutu).'
              : (this.backend.error ?? 'Yerel motor başlatılamadı. "Yerel Ajan: Logları Göster" ile ayrıntıya bakın.')
          );
        }
        return undefined;
      }
    }
    await this.models.whenNotLoading();
    if (signal.aborted) {
      return undefined;
    }
    if (!this.models.loaded) {
      const local = await this.models.refresh();
      if (!local.some((m) => !m.incomplete)) {
        fail('İndirilmiş model yok. Aşağıdaki model seçiciden bir model indirin.');
        return undefined;
      }
      if (!(await this.models.ensureLoaded()) || !this.models.loaded) {
        if (!signal.aborted) {
          fail('Model belleğe yüklenemedi. Daha küçük bir model ya da 4bit / GGUF sürümünü deneyin.');
        }
        return undefined;
      }
    }
    return signal.aborted ? undefined : this.backend.client;
  }

  private async runAgentTurn(mode: Mode) {
    const conv = this.conv;
    const post = (msg: any) => {
      if (this.conv === conv) {
        this.post(msg);
      }
    };
    this.abort = new AbortController();
    const abort = this.abort;
    this.models.beginActivity();
    this.pushState();
    this.tools.diff.startTurnCheckpoint();

    let assistantText = '';
    let lastTelemetry: TelemetryBadge | undefined;
    const ui: AgentUI = {
      beginAssistant: () => {
        assistantText = '';
        lastTelemetry = undefined;
        post({ type: 'assistantBegin' });
      },
      token: (t) => {
        assistantText += t;
        post({ type: 'token', text: t });
      },
      endAssistant: (visible) => {
        post({ type: 'assistantEnd', text: visible, telemetry: lastTelemetry });
        if (visible) {
          conv.view.push({ type: 'assistant', text: visible, telemetry: lastTelemetry });
        }
        assistantText = '';
      },
      toolStart: (call) => {
        this.currentTool = `t${++this.toolSeq}`;
        post({ type: 'toolStart', id: this.currentTool, name: call.name, args: summarizeArgs(call.arguments) });
      },
      toolEnd: (res) => {
        const relFile = res.changedFile ? vscode.workspace.asRelativePath(res.changedFile) : undefined;
        post({
          type: 'toolEnd',
          id: this.currentTool,
          ok: res.ok,
          summary: res.summary,
          detail: res.detail,
          file: relFile,
          revertId: res.revertId,
        });
        conv.view.push({
          type: 'tool',
          summary: res.summary,
          detail: res.detail,
          ok: res.ok,
          file: relFile,
          revertId: res.revertId,
        });
      },
      output: (chunk) => post({ type: 'toolOutput', id: this.currentTool, chunk }),
      approve: (req) =>
        new Promise<boolean>((resolve) => {
          if (this.conv !== conv || abort.signal.aborted) {
            return resolve(false);
          }
          const id = this.currentTool ?? `a${++this.toolSeq}`;
          this.approvals.set(id, { resolve, showDiff: req.showDiff });
          post({ type: 'approval', id, kind: req.kind, title: req.title, detail: req.detail, dangerous: !!req.dangerous, hasDiff: !!req.showDiff });
        }),
      stats: (s) => {
        const ttft = s.prefill_seconds ?? s.time_to_first_token;
        const vram = s.vram_used ? formatBytes(s.vram_used) : null;
        const cached = s.cached_tokens ? `${s.cached_tokens}/${s.prompt_tokens}` : null;
        const text = `${s.tokens_per_second ?? '?'} tok/s · ${s.completion_tokens} token (${s.seconds} sn) · TTFT ${ttft} sn${cached ? ` · ${cached} önbellek` : ''}${
          vram ? ' · VRAM ' + vram : ''
        }`;
        lastTelemetry = {
          tps: s.tokens_per_second,
          ttft,
          tokens: s.completion_tokens,
          seconds: s.seconds,
          vram,
          cached,
          text,
        };
        post({
          type: 'stats',
          tps: s.tokens_per_second,
          text,
          telemetry: lastTelemetry,
        });
      },
      progress: (p) => post({ type: 'live', tps: p.tokens_per_second, tokens: p.tokens, prefill: p.prefill_seconds }),
      notice: (t) => {
        post({ type: 'notice', text: t });
        conv.view.push({ type: 'notice', text: t });
      },
    };

    try {
      const client = await this.prepareTurn(abort.signal, (message) => {
        conv.view.push({ type: 'notice', text: `Hata: ${message}` });
        post({ type: 'error', message });
      });
      if (!client) {
        if (abort.signal.aborted) {
          post({ type: 'notice', text: 'Durduruldu.' });
        }
        return;
      }
      conv.model = this.models.loaded?.id;
      await this.agent.run({ client, history: conv.messages, mode, ui, signal: abort.signal, nativeTools: !!this.models.loaded?.native_tools });
    } catch (e: any) {
      if (abort.signal.aborted || e?.name === 'AbortError') {
        if (assistantText) {
          conv.messages.push({ role: 'assistant', content: assistantText });
          conv.view.push({ type: 'assistant', text: assistantText, telemetry: lastTelemetry });
        }
        post({ type: 'assistantEnd', text: assistantText, stopped: true, telemetry: lastTelemetry });
        post({ type: 'notice', text: 'Durduruldu.' });
      } else {
        if (assistantText.trim()) {
          conv.messages.push({ role: 'assistant', content: assistantText });
          conv.view.push({ type: 'assistant', text: assistantText, telemetry: lastTelemetry });
        }
        const message = String(e.message ?? e);
        conv.view.push({ type: 'notice', text: `Hata: ${message}` });
        post({ type: 'assistantEnd', text: assistantText, telemetry: lastTelemetry });
        post({ type: 'error', message });
      }
    } finally {
      const cp = this.tools.diff.endTurnCheckpoint();
      if (cp && cp.files.length > 0) {
        conv.view.push({ type: 'checkpoint', id: cp.id, files: cp.files });
        post({ type: 'checkpoint', id: cp.id, files: cp.files });
      }
      this.models.endActivity();
      if (this.abort === abort) {
        this.abort = undefined;
      }
      this.approvals.clear();
      this.pushState();
      this.history.save(conv).catch((e) => this.backend.info(`Sohbet kaydedilemedi: ${e?.message ?? e}`));
    }
  }

  // ---------------------------------------------------------------- html

  private html(webview: vscode.Webview): string {
    const nonce = crypto.randomBytes(16).toString('hex');
    const media = (f: string) => webview.asWebviewUri(vscode.Uri.joinPath(this.ctx.extensionUri, 'media', f));
    return `<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${webview.cspSource} data:; style-src ${webview.cspSource} 'unsafe-inline'; font-src ${webview.cspSource}; script-src 'nonce-${nonce}';">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="${media('webview.css')}">
<title>Yerel Ajan</title>
</head>
<body>
<div id="app" data-icon="${media('icon.svg')}"></div>
<script nonce="${nonce}" src="${media('dist/chat.js')}"></script>
</body>
</html>`;
  }

  dispose() {
    this.stop();
    this.disposables.forEach((d) => d.dispose());
  }
}

function summarizeArgs(a: Record<string, any>): string {
  if (a.command) {
    return String(a.command);
  }
  if (a.path && a.old_str !== undefined) {
    return String(a.path);
  }
  if (a.query) {
    return `"${a.query}"${a.glob ? ' in ' + a.glob : ''}`;
  }
  return a.path ? String(a.path) : '';
}
