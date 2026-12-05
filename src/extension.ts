import * as vscode from 'vscode';
import * as fs from 'fs';
import * as path from 'path';
import { BackendManager } from './backend/BackendManager';
import { ModelService, shortName } from './backend/ModelService';
import { AgentLoop } from './agent/AgentLoop';
import { DiffApplier } from './agent/DiffApplier';
import { ToolExecutor } from './agent/tools';
import { ChatViewProvider, CHAT_VIEW_IDS } from './views/ChatViewProvider';
import { ModelManagerPanel } from './views/ModelManagerPanel';
import { History } from './storage/History';

let backend: BackendManager | undefined;

export async function activate(ctx: vscode.ExtensionContext) {
  const [major, minor] = vscode.version.split('.').map(Number);
  const secondary = major > 1 || (major === 1 && minor >= 106);
  await vscode.commands.executeCommand('setContext', 'yerelAjan.noSecondarySidebar', !secondary);

  backend = new BackendManager(ctx);
  const models = new ModelService(backend);
  const history = new History(ctx);
  const diff = new DiffApplier();
  const tools = new ToolExecutor(diff);
  const agent = new AgentLoop(tools);
  const chat = new ChatViewProvider(ctx, backend, models, history, agent, tools);
  chat.supportsSecondarySidebar = secondary;
  ctx.subscriptions.push(backend, models, diff, chat);

  for (const id of CHAT_VIEW_IDS) {
    ctx.subscriptions.push(vscode.window.registerWebviewViewProvider(id, chat, { webviewOptions: { retainContextWhenHidden: true } }));
  }

  // ------------------------------------------------------------ durum çubuğu
  const status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  status.command = 'yerelAjan.selectModel';
  ctx.subscriptions.push(status);
  const gpuName = () => (backend!.health?.gpu.name ?? backend!.gpu?.name ?? 'CPU').replace(/NVIDIA GeForce |Laptop GPU/g, '').trim();
  const updateStatus = () => {
    const b = backend!;
    const loaded = models.loaded;
    status.tooltip = 'Yerel Ajan';
    switch (b.state) {
      case 'ready':
        if (models.loading) {
          status.text = `$(loading~spin) Yerel Ajan: ${shortName(models.loading)} yükleniyor`;
        } else if (loaded) {
          status.text = `$(hubot) ${shortName(loaded.id)} · ${gpuName()} · hazır`;
        } else {
          status.text = `$(hubot) Yerel Ajan: ${gpuName()} · model yok`;
        }
        status.tooltip = `Yerel Ajan${b.shared ? ' (paylaşımlı motor)' : ''}\nGPU: ${b.health?.gpu.name ?? '-'}\nVRAM: ${((b.health?.vram_used ?? 0) / 2 ** 30).toFixed(1)} / ${((b.health?.vram_total ?? 0) / 2 ** 30).toFixed(1)} GB\nTıkla: model seç`;
        break;
      case 'starting':
        status.text = '$(loading~spin) Yerel Ajan başlatılıyor';
        break;
      case 'settingUp':
        status.text = '$(loading~spin) Yerel Ajan kuruluyor';
        break;
      case 'needsSetup':
        status.text = '$(warning) Yerel Ajan: kurulum gerekli';
        status.command = 'yerelAjan.setupPython';
        status.show();
        return;
      case 'error':
        status.text = '$(error) Yerel Ajan';
        status.tooltip = b.error;
        status.command = 'yerelAjan.showLogs';
        status.show();
        return;
      default: {
        // Motor çalışmıyor: hiçbir Python süreci, RAM ya da GPU kullanımı yok (modeller önbellekten listelenir)
        const cachedCount = models.local.length;
        status.text = '$(hubot) Yerel Ajan: uykuda';
        status.tooltip = `Yerel Ajan uykuda (bellek kullanmıyor)${cachedCount ? `\nÖnbellekte ${cachedCount} kurulu model hazır.` : ''}\nİlk mesajda ya da model işleminde kendiliğinden başlar.\nTıkla: sohbeti aç`;
        status.command = 'yerelAjan.openChat';
        status.show();
        return;
      }
    }
    status.command = 'yerelAjan.selectModel';
    status.show();
  };
  ctx.subscriptions.push(models.onDidChange(updateStatus));
  updateStatus();

  // ------------------------------------------------------------ komutlar
  let starting: Promise<boolean> | undefined;
  const ensureStarted = (): Promise<boolean> => {
    if (backend!.client) {
      return Promise.resolve(true);
    }
    starting ??= startAndLoad(false).finally(() => {
      starting = undefined;
    });
    return starting;
  };
  const needClient = async () => {
    if (await ensureStarted()) {
      return true;
    }
    if (backend!.state !== 'needsSetup') {
      vscode.window.showWarningMessage(`Yerel Ajan motoru başlatılamadı${backend!.error ? ': ' + backend!.error : '.'}`, 'Logları Göster').then((c) => c && backend!.backendLog.show());
    }
    return false;
  };
  const reg = (id: string, fn: (...a: any[]) => any) => ctx.subscriptions.push(vscode.commands.registerCommand(id, fn));

  reg('yerelAjan.startBackend', () => ensureStarted());
  reg('yerelAjan.wakeBackend', async () => {
    if (await needClient()) {
      vscode.window.setStatusBarMessage('$(check) Yerel Ajan motoru başlatıldı', 4000);
    }
  });
  reg('yerelAjan.stopBackend', async () => {
    chat.stop();
    if (backend!.state === 'stopped' && !backend!.client) {
      vscode.window.showInformationMessage('Yerel Ajan motoru zaten uykuda (bellek kullanmıyor).');
      return;
    }
    await backend!.stop(true);
    chat.pushState();
    vscode.window.setStatusBarMessage('$(debug-stop) Yerel Ajan motoru kapatıldı (bellek serbest)', 5000);
  });
  reg('yerelAjan.openProjectRules', async () => {
    const folder = vscode.workspace.workspaceFolders?.[0];
    if (!folder) {
      vscode.window.showWarningMessage('Proje kuralları oluşturmak için önce bir çalışma klasörü açın.');
      return;
    }
    const rulesUri = vscode.Uri.joinPath(folder.uri, '.yerel-ajan.md');
    try {
      await vscode.workspace.fs.stat(rulesUri);
    } catch {
      const template = [
        '# Proje Kuralları (Yerel Ajan)',
        '',
        'Bu dosyadaki yönergeler Yerel Ajan her çalıştığında sistem istemine otomatik eklenir.',
        '',
        '- Yanıtları ve kod açıklamalarını Türkçe yaz.',
        '- Mevcut dosya yapısına ve isimlendirme kurallarına uy.',
        '- Değişiklik yaptıktan sonra ilgili testleri veya tip denetimini çalıştır.',
        '',
      ].join('\n');
      await vscode.workspace.fs.writeFile(rulesUri, new TextEncoder().encode(template));
    }
    await vscode.window.showTextDocument(rulesUri);
  });
  reg('yerelAjan.openChat', () => chat.reveal());
  reg('yerelAjan.newChat', () => {
    chat.newChat();
    chat.reveal();
  });
  reg('yerelAjan.history', () => chat.showHistory());
  reg('yerelAjan.selectModel', async () => (await needClient()) && models.pick());
  reg('yerelAjan.downloadModel', async (arg?: string) => (await needClient()) && models.promptDownload(typeof arg === 'string' ? arg : undefined));
  reg('yerelAjan.openModelManager', () => {
    ModelManagerPanel.show(ctx, backend!, models);
    void ensureStarted();
  });
  reg('yerelAjan.unloadModel', () => backend!.client && models.unload());
  reg('yerelAjan.showLogs', () => backend!.backendLog.show());
  reg('yerelAjan.restartBackend', async () => {
    if (await backend!.restart()) {
      await models.autoLoad();
    } else if (backend!.state === 'needsSetup') {
      vscode.commands.executeCommand('yerelAjan.setupPython');
    }
  });
  reg('yerelAjan.setupPython', async () => {
    await backend!.stop(true);
    if (await backend!.setup()) {
      await startAndLoad(true);
    }
  });
  reg('yerelAjan.setHfToken', async () => {
    const v = await vscode.window.showInputBox({
      title: "Hugging Face erişim token'ı",
      prompt: 'huggingface.co/settings/tokens adresinden "Read" token oluşturun. Boş bırakırsanız kayıtlı token silinir. (SecretStorage\'da saklanır)',
      password: true,
      ignoreFocusOut: true,
    });
    if (v === undefined) {
      return;
    }
    if (v.trim()) {
      await ctx.secrets.store('yerelAjan.hfToken', v.trim());
      vscode.window.showInformationMessage('Hugging Face token kaydedildi.');
    } else {
      await ctx.secrets.delete('yerelAjan.hfToken');
      vscode.window.showInformationMessage('Hugging Face token silindi.');
    }
  });
  reg('yerelAjan.explainSelection', () => chat.runPrompt('/explain'));
  reg('yerelAjan.fixSelection', () => chat.runPrompt('/fix'));
  reg('yerelAjan.addSelectionToChat', () => {
    const ed = vscode.window.activeTextEditor;
    if (ed && !ed.selection.isEmpty) {
      chat.addAttachment({ kind: 'selection', label: 'seçim' });
    } else if (ed) {
      chat.addAttachment({ kind: 'file', path: ed.document.uri.fsPath, label: vscode.workspace.asRelativePath(ed.document.uri) });
    } else {
      chat.reveal();
    }
  });

  ctx.subscriptions.push(
    vscode.workspace.onDidChangeConfiguration(async (e) => {
      if (backend!.state !== 'stopped' && ['yerelAjan.pythonPath', 'yerelAjan.modelsDir', 'yerelAjan.hfEndpoint', 'yerelAjan.backendPort'].some((k) => e.affectsConfiguration(k))) {
        const c = await vscode.window.showInformationMessage('Yerel Ajan ayarı değişti. Backend yeniden başlatılsın mı?', 'Yeniden Başlat');
        if (c) {
          await vscode.commands.executeCommand('yerelAjan.restartBackend');
          await models.refresh();
        }
      }
    })
  );

  // ------------------------------------------------------------ başlangıç
  async function startAndLoad(waitForSetup: boolean): Promise<boolean> {
    if (await backend!.start()) {
      await models.autoLoad();
      chat.pushState();
      return true;
    }
    if (backend!.state === 'needsSetup') {
      const offer = vscode.window
        .showInformationMessage(
          'Yerel Ajan: Modelleri ekran kartınızda çalıştırmak için bir Python ortamı (PyTorch CUDA, transformers ~3–4 GB) kurulmalı.',
          'Şimdi Kur',
          'Daha Sonra'
        )
        .then(async (choice) => choice === 'Şimdi Kur' && (await backend!.setup()) && (await startAndLoad(true)));
      if (waitForSetup) {
        return !!(await offer);
      }
    }
    return false;
  }
  if (vscode.workspace.getConfiguration('yerelAjan').get<boolean>('startBackendOnStartup', false)) {
    void ensureStarted();
  }
}

export async function deactivate() {
  await backend?.stop(false);
}
