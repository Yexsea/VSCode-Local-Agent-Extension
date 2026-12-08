import * as vscode from 'vscode';
import * as cp from 'child_process';
import * as crypto from 'crypto';
import * as fs from 'fs';
import * as net from 'net';
import * as os from 'os';
import * as path from 'path';
import { BackendClient, Health, LoadedModelInfo } from './BackendClient';
import { detectGpu, GpuInfo, llamaCppIndexFor, torchIndexFor } from '../util/gpu';

export type BackendState = 'stopped' | 'needsSetup' | 'settingUp' | 'starting' | 'ready' | 'error';

const MAX_RESTARTS = 3;
const HEALTH_TIMEOUT_MS = 90_000;
const EXTENSION_VERSION = '0.1.7';

interface ServerLockInfo {
  port: number;
  token: string;
  pid: number;
  pythonPath: string;
  modelsDir: string;
  version: string;
}

export function baseDir(): string {
  return path.join(os.homedir(), '.yerel-ajan');
}

export function modelsDir(): string {
  const configured = vscode.workspace.getConfiguration('yerelAjan').get<string>('modelsDir');
  return configured?.trim() || path.join(baseDir(), 'models');
}

function serverLockPath(): string {
  return path.join(baseDir(), 'server.lock.json');
}

function envStampPath(): string {
  return path.join(baseDir(), 'env-verified.json');
}

function venvPython(): string {
  return process.platform === 'win32'
    ? path.join(baseDir(), 'venv', 'Scripts', 'python.exe')
    : path.join(baseDir(), 'venv', 'bin', 'python');
}

export class BackendManager implements vscode.Disposable {
  private proc?: cp.ChildProcess;
  private startPromise?: Promise<boolean>;
  private restarts = 0;
  private stopping = false;
  private _state: BackendState = 'stopped';
  private _client?: BackendClient;
  private _health?: Health;
  private _error?: string;
  private _shared = false;
  private _missedPolls = 0;
  private pollTimer?: NodeJS.Timeout;
  gpu?: GpuInfo;

  readonly log: vscode.OutputChannel;
  readonly backendLog: vscode.OutputChannel;
  private readonly _onDidChange = new vscode.EventEmitter<void>();
  readonly onDidChange = this._onDidChange.event;

  constructor(private readonly ctx: vscode.ExtensionContext) {
    this.log = vscode.window.createOutputChannel('Yerel Ajan');
    this.backendLog = vscode.window.createOutputChannel('Yerel Ajan Backend');
  }

  get state() {
    return this._state;
  }
  get client() {
    return this._client;
  }
  get health() {
    return this._health;
  }
  get error() {
    return this._error;
  }
  get shared() {
    return this._shared;
  }

  /** Model yükleme biter bitmez /health beklemeden yüklü model bilgisini günceller (yarış durumunu önler). */
  setLoadedModel(info: LoadedModelInfo | null) {
    if (this._health) {
      this._health = { ...this._health, loaded_model: info };
      this._onDidChange.fire();
    }
  }

  private setState(s: BackendState, error?: string) {
    this._state = s;
    this._error = error;
    this._onDidChange.fire();
  }

  info(msg: string) {
    this.log.appendLine(`[${new Date().toLocaleTimeString()}] ${msg}`);
  }

  // ------------------------------------------------------------------ Python ortamı

  private pythonPath(): string {
    const configured = vscode.workspace.getConfiguration('yerelAjan').get<string>('pythonPath')?.trim();
    return configured || venvPython();
  }

  private run(cmd: string, args: string[], token?: vscode.CancellationToken, onLine?: (l: string) => void): Promise<string> {
    return new Promise((resolve, reject) => {
      this.info(`$ ${cmd} ${args.join(' ')}`);
      const p = cp.spawn(cmd, args, { windowsHide: true, env: { ...process.env, PYTHONIOENCODING: 'utf-8', PIP_DISABLE_PIP_VERSION_CHECK: '1' } });
      let out = '';
      const handle = (d: Buffer) => {
        const s = d.toString();
        out += s;
        this.log.append(s);
        s.split(/\r?\n/).filter(Boolean).forEach((l) => onLine?.(l));
      };
      p.stdout.on('data', handle);
      p.stderr.on('data', handle);
      token?.onCancellationRequested(() => killTree(p.pid));
      p.on('error', reject);
      p.on('close', (code) => (code === 0 ? resolve(out) : reject(new Error(`${path.basename(cmd)} çıkış kodu ${code}\n${out.slice(-2000)}`))));
    });
  }

  /** Python ortamı backend için hazır mı? */
  async checkEnvironment(): Promise<{ ok: boolean; detail: string }> {
    const py = this.pythonPath();
    if (!fs.existsSync(py)) {
      return { ok: false, detail: `Python bulunamadı: ${py}` };
    }
    try {
      const out = await this.run(py, [
        '-c',
        'import torch, transformers, fastapi, uvicorn, accelerate, huggingface_hub, psutil, gguf;' +
          'print("OK", torch.__version__, torch.cuda.is_available(), transformers.__version__)',
      ]);
      return { ok: out.includes('OK'), detail: out.trim() };
    } catch (e: any) {
      return { ok: false, detail: String(e.message ?? e) };
    }
  }

  /** Mevcut sanal ortamda gguf veya llama-cpp-python eksikse otomatik tamamlar. */
  private async ensureExtraPackages(py: string): Promise<void> {
    try {
      const checkOut = await this.run(py, [
        '-c',
        'import importlib.util;' +
          'missing = [p for p in ("gguf", "llama_cpp") if importlib.util.find_spec(p) is None];' +
          'print("MISSING:" + ",".join(missing))',
      ]);
      const mLine = checkOut.split(/\r?\n/).find((l) => l.startsWith('MISSING:')) ?? 'MISSING:';
      const missing = mLine.replace('MISSING:', '').split(',').filter(Boolean);
      if (missing.length === 0) {
        return;
      }
      await vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: 'Yerel Ajan: GGUF motoru tamamlanıyor...', cancellable: false },
        async (progress) => {
          if (missing.includes('gguf')) {
            progress.report({ message: 'gguf paketi kuruluyor...' });
            await this.run(py, ['-m', 'pip', 'install', 'gguf>=0.10.0']).catch((e) =>
              this.info(`gguf kurulum uyarısı: ${e.message ?? e}`)
            );
          }
          if (missing.includes('llama_cpp')) {
            progress.report({ message: 'llama-cpp-python (hızlı GGUF motoru) kuruluyor...' });
            await this.installLlamaCppWheel(py, undefined, (l) => {
              if (/Downloading|Installing|Successfully/.test(l)) {
                progress.report({ message: l.slice(0, 100) });
              }
            });
          }
        }
      );
    } catch (e: any) {
      this.info(`Ek paket kontrolü uyarısı: ${e.message ?? e}`);
    }
  }

  /** C++ derleyicisi gerektirmeden hazır binary wheel ile llama-cpp-python kurar. */
  private async installLlamaCppWheel(
    py: string,
    token?: vscode.CancellationToken,
    onLine?: (l: string) => void
  ): Promise<void> {
    this.gpu ??= await detectGpu();
    const extraIndex = llamaCppIndexFor(this.gpu);
    try {
      await this.run(
        py,
        ['-m', 'pip', 'install', 'llama-cpp-python', '--only-binary=:all:', '--extra-index-url', extraIndex],
        token,
        onLine
      );
    } catch (e1: any) {
      this.info(`llama-cpp-python (${extraIndex}) kurulamadı, PyPI/CPU hazır paketi deneniyor: ${e1.message ?? e1}`);
      try {
        await this.run(
          py,
          ['-m', 'pip', 'install', 'llama-cpp-python', '--only-binary=:all:', '--extra-index-url', 'https://abetlen.github.io/llama-cpp-python/whl/cpu'],
          token,
          onLine
        );
      } catch (e2: any) {
        this.info(`llama-cpp-python hazır binary bulunamadı (transformers GGUF yedek modu kullanılacak): ${e2.message ?? e2}`);
      }
    }
  }

  private async findBasePython(): Promise<string | undefined> {
    const home = os.homedir();
    const localPrograms = process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, 'Programs', 'Python') : '';
    const programFiles = process.env.ProgramFiles || 'C:\\Program Files';
    const pyDirs = ['Python313', 'Python312', 'Python311', 'Python310'];
    const candidates: { cmd: string; preArgs: string[] }[] = [
      ...(localPrograms ? pyDirs.map((d) => ({ cmd: path.join(localPrograms, d, 'python.exe'), preArgs: [] })) : []),
      ...(process.platform === 'win32'
        ? [
            ...pyDirs.map((d) => ({ cmd: path.join('C:\\', d, 'python.exe'), preArgs: [] })),
            ...pyDirs.map((d) => ({ cmd: path.join(programFiles, d, 'python.exe'), preArgs: [] })),
          ]
        : []),
      { cmd: path.join(home, 'anaconda3', 'python.exe'), preArgs: [] },
      { cmd: path.join(home, 'miniconda3', 'python.exe'), preArgs: [] },
      ...(process.platform === 'win32'
        ? ['-3.13', '-3.12', '-3.11', '-3.10', '-3'].map((v) => ({ cmd: 'py', preArgs: [v] }))
        : []),
      { cmd: 'python', preArgs: [] },
      { cmd: 'python3', preArgs: [] },
    ];
    for (const { cmd, preArgs } of candidates) {
      if (path.isAbsolute(cmd) && !fs.existsSync(cmd)) {
        continue;
      }
      try {
        const out = await this.run(cmd, [...preArgs, '-c', 'import sys;print(f"{sys.version_info[0]}\\t{sys.version_info[1]}\\t{sys.executable}")']);
        const lastLine = out.trim().split(/\r?\n/).pop() ?? '';
        const [maj, min, exe] = lastLine.split('\t');
        if (Number(maj) === 3 && Number(min) >= 10 && Number(min) <= 13 && exe) {
          return exe.trim();
        }
        this.info(`Python ${maj}.${min} uygun değil (3.10–3.13 gerekli): ${cmd} ${preArgs.join(' ')}`);
      } catch {
        // sonraki aday
      }
    }
    return undefined;
  }

  /** venv oluşturur, PyTorch (CUDA), requirements ve llama-cpp-python bağımlılıklarını kurar. */
  async setup(): Promise<boolean> {
    this.setState('settingUp');
    this.log.show(true);
    try {
      return await vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: 'Yerel Ajan: Python ortamı kuruluyor', cancellable: true },
        async (progress, token) => {
          this.gpu ??= await detectGpu();
          const torchIndex = torchIndexFor(this.gpu);
          if (!this.gpu) {
            vscode.window.showWarningMessage('Yerel Ajan: NVIDIA GPU bulunamadı, CPU modunda kurulacak (çok yavaş olur).');
          }

          let py = vscode.workspace.getConfiguration('yerelAjan').get<string>('pythonPath')?.trim();
          if (!py) {
            let venvValid = fs.existsSync(venvPython());
            if (venvValid) {
              try {
                await this.run(venvPython(), ['-m', 'pip', '--version'], token);
              } catch {
                venvValid = false;
              }
            }
            if (!venvValid) {
              progress.report({ message: 'Python aranıyor...' });
              let base = await this.findBasePython();
              if (!base && process.platform === 'win32') {
                progress.report({ message: 'Python bulunamadı; winget ile Python 3.12 otomatik kuruluyor...' });
                try {
                  await this.run(
                    'winget',
                    [
                      'install',
                      '-e',
                      '--id',
                      'Python.Python.3.12',
                      '--scope',
                      'user',
                      '--accept-package-agreements',
                      '--accept-source-agreements',
                    ],
                    token,
                    (l) => progress.report({ message: `Python 3.12: ${l.slice(0, 90)}` })
                  );
                  base = await this.findBasePython();
                } catch (we: any) {
                  this.info(`winget ile otomatik Python kurulumu yapılamadı: ${we.message ?? we}`);
                }
              }
              if (!base) {
                throw new Error('Python 3.10–3.13 bulunamadı. python.org veya Anaconda kurun ya da yerelAjan.pythonPath ayarını girin.');
              }
              progress.report({ message: `venv oluşturuluyor (${base})` });
              fs.mkdirSync(baseDir(), { recursive: true });
              await this.run(base, ['-m', 'venv', '--clear', path.join(baseDir(), 'venv')], token);
            }
            py = venvPython();
          }

          progress.report({ message: 'pip güncelleniyor', increment: 5 });
          await this.run(py, ['-m', 'pip', 'install', '-U', 'pip'], token);

          progress.report({ message: `PyTorch (${torchIndex.label}) indiriliyor — birkaç GB, sürebilir`, increment: 5 });
          await this.run(py, ['-m', 'pip', 'install', 'torch', '--index-url', torchIndex.url], token, (l) => {
            if (/Downloading|Installing|Successfully/.test(l)) {
              progress.report({ message: l.slice(0, 120) });
            }
          });

          progress.report({ message: 'transformers, accelerate, bitsandbytes, gguf, fastapi kuruluyor', increment: 40 });
          const req = path.join(this.ctx.extensionPath, 'python', 'requirements.txt');
          await this.run(py, ['-m', 'pip', 'install', '-r', req], token, (l) => {
            if (/Collecting|Installing|Successfully/.test(l)) {
              progress.report({ message: l.slice(0, 120) });
            }
          });

          progress.report({ message: 'llama-cpp-python (hızlı GGUF motoru) kuruluyor', increment: 25 });
          await this.installLlamaCppWheel(py, token, (l) => {
            if (/Downloading|Installing|Successfully/.test(l)) {
              progress.report({ message: l.slice(0, 120) });
            }
          });

          progress.report({ message: 'CUDA doğrulanıyor', increment: 25 });
          const out = await this.run(py, ['-c', 'import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")']);
          this.info(`Doğrulama: ${out.trim()}`);
          if (this.gpu && !out.startsWith('True')) {
            vscode.window.showWarningMessage('Yerel Ajan: PyTorch kuruldu ama CUDA görünmüyor. Logları kontrol edin.');
          }
          this.writeEnvStamp(py);
          return true;
        }
      );
    } catch (e: any) {
      this.info(`Kurulum hatası: ${e.message ?? e}`);
      this.setState('error', `Kurulum başarısız: ${e.message ?? e}`);
      vscode.window.showErrorMessage(`Yerel Ajan kurulumu başarısız: ${String(e.message ?? e).split('\n')[0]}`, 'Logları Göster').then((c) => {
        if (c) {
          this.log.show();
        }
      });
      return false;
    }
  }

  private hasValidEnvStamp(py: string): boolean {
    try {
      if (!fs.existsSync(py) || !fs.existsSync(envStampPath())) {
        return false;
      }
      const data = JSON.parse(fs.readFileSync(envStampPath(), 'utf8'));
      return data?.pythonPath === py && data?.version === EXTENSION_VERSION;
    } catch {
      return false;
    }
  }

  private writeEnvStamp(py: string) {
    try {
      fs.mkdirSync(baseDir(), { recursive: true });
      fs.writeFileSync(envStampPath(), JSON.stringify({ pythonPath: py, version: EXTENSION_VERSION, ts: Date.now() }), 'utf8');
    } catch {
      // damga yazılamasa da çalışmayı engellemez
    }
  }

  /** Başka bir editör penceresinin başlattığı uyumlu bir motor varsa ona bağlanır (VRAM çakışmasını önler). */
  private async tryAttachExisting(py: string, mdir: string, configuredPort: number): Promise<boolean> {
    try {
      const lockFile = serverLockPath();
      if (!fs.existsSync(lockFile)) {
        return false;
      }
      const lock = JSON.parse(fs.readFileSync(lockFile, 'utf8')) as ServerLockInfo;
      if (
        !lock?.port ||
        !lock?.token ||
        lock.version !== EXTENSION_VERSION ||
        path.resolve(lock.modelsDir) !== path.resolve(mdir) ||
        path.resolve(lock.pythonPath) !== path.resolve(py) ||
        (configuredPort > 0 && lock.port !== configuredPort)
      ) {
        return false;
      }
      const client = new BackendClient(`http://127.0.0.1:${lock.port}`, lock.token, async () => (await this.ctx.secrets.get('yerelAjan.hfToken')) || undefined);
      const h = await client.health(AbortSignal.timeout(2000));
      await client.registerSession(process.pid);
      this._client = client;
      this._health = h;
      this._shared = true;
      this._missedPolls = 0;
      this.restarts = 0;
      this.setState('ready');
      this.startPolling();
      this.info(`Çalışan yerel motora bağlanıldı (paylaşımlı, 127.0.0.1:${lock.port}).`);
      return true;
    } catch {
      return false;
    }
  }

  // ------------------------------------------------------------------ süreç yönetimi

  async start(): Promise<boolean> {
    if (this._client && this._state === 'ready') {
      return true;
    }
    if (this.proc) {
      return this._state === 'ready';
    }
    if (this.startPromise) {
      return this.startPromise;
    }
    this.stopping = false;
    this.startPromise = this._doStart().finally(() => {
      this.startPromise = undefined;
    });
    return this.startPromise;
  }

  private async _doStart(): Promise<boolean> {
    const cfg = vscode.workspace.getConfiguration('yerelAjan');
    const py = this.pythonPath();
    const mdir = modelsDir();
    const configuredPort = cfg.get<number>('backendPort') || 0;

    // 1) Başka bir pencerede çalışan uyumlu motor varsa ek Python süreci açmadan bağlan
    if (await this.tryAttachExisting(py, mdir, configuredPort)) {
      this.gpu ??= await detectGpu();
      return true;
    }

    this.gpu ??= await detectGpu();
    if (this.stopping) {
      return false;
    }
    if (!fs.existsSync(py)) {
      this.info(`Python bulunamadı: ${py}`);
      this.setState('needsSetup', 'Python ortamı kurulu değil');
      return false;
    }

    // 2) Ortam daha önce doğrulandıysa torch/transformers'ı ayrı bir süreçte ikinci kez yükleme
    if (!this.hasValidEnvStamp(py)) {
      let env = await this.checkEnvironment();
      if (this.stopping) {
        return false;
      }
      if (!env.ok && env.detail.includes("No module named 'gguf'")) {
        await this.ensureExtraPackages(py);
        env = await this.checkEnvironment();
      }
      if (!env.ok) {
        this.info(`Ortam hazır değil: ${env.detail}`);
        this.setState('needsSetup', 'Python ortamı kurulu değil');
        return false;
      }
      await this.ensureExtraPackages(py);
      this.writeEnvStamp(py);
      this.info(`Ortam doğrulandı: ${env.detail}`);
    }
    this.setState('starting');

    const port = configuredPort || (await freePort());
    if (this.stopping) {
      return false;
    }
    const token = crypto.randomBytes(24).toString('hex');
    const server = path.join(this.ctx.extensionPath, 'python', 'server.py');
    const lockFile = serverLockPath();
    fs.mkdirSync(mdir, { recursive: true });
    fs.mkdirSync(baseDir(), { recursive: true });

    const childEnv: NodeJS.ProcessEnv = {
      ...process.env,
      PYTHONIOENCODING: 'utf-8',
      PYTHONUTF8: '1',
      PYTHONUNBUFFERED: '1',
      HF_HUB_DISABLE_TELEMETRY: '1',
      TOKENIZERS_PARALLELISM: 'false',
      PYTORCH_CUDA_ALLOC_CONF: 'expandable_segments:True',
      // Oturum token'ı komut satırı yerine ortam değişkeniyle verilir: argümanlar süreç listesinde
      // (Görev Yöneticisi, wmic, ps) diğer yerel süreçlerce okunabilir. Sunucu okuyunca ortamdan siler.
      YEREL_AJAN_TOKEN: token,
    };
    const hfEndpoint = cfg.get<string>('hfEndpoint')?.trim();
    if (hfEndpoint) {
      childEnv.HF_ENDPOINT = hfEndpoint;
    }

    this.info(`Backend başlatılıyor: 127.0.0.1:${port}`);
    const proc = cp.spawn(
      py,
      ['-u', server, '--port', String(port), '--models-dir', mdir, '--parent-pid', String(process.pid), '--lock-file', lockFile],
      {
        cwd: path.dirname(server),
        env: childEnv,
        windowsHide: true,
      }
    );
    this.proc = proc;
    this._shared = false;
    let exitedEarly = false;
    proc.stdout?.on('data', (d) => this.backendLog.append(d.toString()));
    proc.stderr?.on('data', (d) => this.backendLog.append(d.toString()));
    proc.on('exit', (code, signal) => {
      exitedEarly = true;
      this.backendLog.appendLine(`[backend sonlandı: kod=${code} sinyal=${signal}]`);
      if (this.proc === proc) {
        this.proc = undefined;
        this._client = undefined;
        this._health = undefined;
        this.stopPolling();
        try {
          if (fs.existsSync(lockFile)) {
            const cur = JSON.parse(fs.readFileSync(lockFile, 'utf8')) as ServerLockInfo;
            if (cur.pid === proc.pid) {
              fs.unlinkSync(lockFile);
            }
          }
        } catch {
          // yoksay
        }
        if (!this.stopping) {
          this.handleCrash(code);
        } else {
          this.setState('stopped');
        }
      }
    });

    const client = new BackendClient(`http://127.0.0.1:${port}`, token, async () => (await this.ctx.secrets.get('yerelAjan.hfToken')) || undefined);
    const deadline = Date.now() + HEALTH_TIMEOUT_MS;
    while (Date.now() < deadline) {
      if (this.proc !== proc || exitedEarly) {
        if (!this.stopping) {
          try {
            fs.unlinkSync(envStampPath());
          } catch {
            // yoksay
          }
          const env = await this.checkEnvironment();
          if (!env.ok) {
            this.setState('needsSetup', 'Python ortamı kurulu değil veya eksik paket var');
          }
        }
        return false;
      }
      try {
        this._health = await client.health(AbortSignal.timeout(3000));
        this._client = client;
        this._missedPolls = 0;
        this.restarts = 0;
        if (proc.pid) {
          try {
            const info: ServerLockInfo = { port, token, pid: proc.pid, pythonPath: py, modelsDir: mdir, version: EXTENSION_VERSION };
            fs.writeFileSync(lockFile, JSON.stringify(info), { encoding: 'utf8', mode: 0o600 });
          } catch {
            // kilit dosyası yazılamasa da bu pencere normal çalışır
          }
        }
        this.setState('ready');
        this.startPolling();
        this.info(`Backend hazır. GPU: ${this._health.gpu.name ?? 'yok'}`);
        return true;
      } catch {
        await sleep(500);
      }
    }
    this.info('Backend /health zaman aşımı');
    await this.stop(true);
    this.setState('error', 'Backend başlatılamadı (zaman aşımı). Logları kontrol edin.');
    return false;
  }

  private handleCrash(code: number | null) {
    if (this.restarts < MAX_RESTARTS) {
      this.restarts++;
      this.info(`Backend çöktü (kod ${code}). Yeniden başlatılıyor (${this.restarts}/${MAX_RESTARTS})...`);
      this.setState('starting');
      setTimeout(() => this.start(), 1500 * this.restarts);
    } else {
      this.setState('error', 'Backend tekrar tekrar çöktü. "Yerel Ajan Backend" loglarına bakın.');
      vscode.window.showErrorMessage('Yerel Ajan backend çöktü.', 'Logları Göster', 'Yeniden Başlat').then((c) => {
        if (c === 'Logları Göster') {
          this.backendLog.show();
        } else if (c === 'Yeniden Başlat') {
          this.restart();
        }
      });
    }
  }

  /**
   * Motoru durdurur.
   * @param forceShutdown true ise (kullanıcı 'Motoru Kapat' dediyse) paylaşımlı olsa bile sunucuyu tamamen kapatır;
   * false ise (pencere kapanıyorsa) başka açık pencere bağlıysa yalnızca bu pencerenin kaydını siler.
   */
  async stop(forceShutdown = false): Promise<void> {
    this.stopping = true;
    this.stopPolling();
    const c = this._client;
    const p = this.proc;
    this.proc = undefined;
    this._client = undefined;
    this._health = undefined;
    this._shared = false;

    if (c && !forceShutdown) {
      try {
        const res = await c.unregisterSession(process.pid);
        if (res && res.clients > 0) {
          this.info(`Bu pencere paylaşımlı motordan ayrıldı (${res.clients} pencere hâlâ bağlı).`);
          this.setState('stopped');
          return;
        }
      } catch {
        // sunucu zaten kapanmış olabilir
      }
    }

    if (c) {
      await c.shutdown().catch(() => undefined);
    }
    try {
      if (fs.existsSync(serverLockPath())) {
        fs.unlinkSync(serverLockPath());
      }
    } catch {
      // yoksay
    }
    if (p && p.exitCode === null) {
      p.kill();
      await Promise.race([new Promise((r) => p.once('exit', r)), sleep(3000)]);
      if (p.exitCode === null) {
        killTree(p.pid);
      }
    }
    this.setState('stopped');
  }

  async restart(): Promise<boolean> {
    await this.stop(true);
    this.restarts = 0;
    return this.start();
  }

  async refreshHealth(): Promise<Health | undefined> {
    if (!this._client) {
      return undefined;
    }
    try {
      this._health = await this._client.health(AbortSignal.timeout(5000));
      this._missedPolls = 0;
      this._onDidChange.fire();
    } catch {
      this._missedPolls++;
      if (!this.proc && this._missedPolls >= 2) {
        this.stopPolling();
        this._client = undefined;
        this._health = undefined;
        this._shared = false;
        this.setState('stopped');
      }
    }
    return this._health;
  }

  private startPolling() {
    this.stopPolling();
    this.pollTimer = setInterval(() => this.refreshHealth(), 5000);
  }

  private stopPolling() {
    if (this.pollTimer) {
      clearInterval(this.pollTimer);
      this.pollTimer = undefined;
    }
  }

  dispose() {
    void this.stop(false).finally(() => {
      this._onDidChange.dispose();
      this.log.dispose();
      this.backendLog.dispose();
    });
  }
}

function killTree(pid?: number) {
  if (!pid) {
    return;
  }
  if (process.platform === 'win32') {
    cp.spawn('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true });
  } else {
    try {
      process.kill(pid, 'SIGKILL');
    } catch {
      // zaten kapanmış
    }
  }
}

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const port = (srv.address() as net.AddressInfo).port;
      srv.close(() => resolve(port));
    });
  });
}

export function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}
