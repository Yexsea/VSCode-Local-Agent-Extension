import * as vscode from 'vscode';
import * as cp from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import { StringDecoder } from 'string_decoder';
import { DiffApplier } from './DiffApplier';
import { Mode, TOOL_SPECS } from './prompts';

const MAX_RESULT_CHARS = 8000;
const READ_CHUNK_LINES = 250;
/** Komut çıktısı için bellekte tutulan üst sınır (karakter); aşılırsa ortası atılır. */
const MAX_CAPTURE_CHARS = 400_000;
/** Araç kartında / geçmişte saklanan çıktı üst sınırı (webview zaten son 20000 karakteri gösterir). */
const MAX_DETAIL_CHARS = 20_000;
/** Proje kuralları (.yerel-ajan.md) bağlam penceresini şişirmesin diye üst sınır. */
const MAX_PROJECT_RULES_CHARS = 4_000;

/**
 * Onaysız çalıştırma açık olsa bile her zaman onay isteyen komut kalıpları.
 * Bu bir güvenlik sınırı DEĞİL, ek bir emniyet ağıdır: asıl koruma varsayılan olarak her komutun onaya düşmesidir.
 */
const DANGEROUS = [
  // silme / biçimlendirme
  /\brm\s+(?:.*\s)?(?:-[a-z]*r[a-z]*\b|--recursive\b)/i,
  /\bdel\s+.*\/[sq]\b/i,
  /\b(rd|rmdir)\s+.*\/s\b/i,
  /\b(Remove-Item|ri|rm|del|erase|rd|rmdir)\b.*\s-(Recurse|r)\b/i,
  /\bformat(\.com)?\s+[a-z]:/i,
  /\bmkfs\b/i,
  /\bdiskpart\b/i,
  /\bdd\s+.*\bof=/i,
  />\s*\/dev\/(sd|hd|nvme|disk)/i,
  /\bcipher\s+\/w/i,
  // sistem durumu / yetki
  /\bshutdown\b/i,
  /\breg(\.exe)?\s+(delete|add)\b/i,
  /\bbcdedit\b/i,
  /\bsudo\b/i,
  /\b(takeown|icacls|schtasks)\b/i,
  /\bnet\s+(user|localgroup)\b/i,
  /\bchmod\s+(?:.*\s)?-R\b/,
  /\bchown\s+(?:.*\s)?-R\b/,
  // geri alınamaz git işlemleri
  /\bgit\s+(push\s+.*(--force\b|-f\b)|reset\s+--hard|clean\s+-\w*f|checkout\s+(--\s+)?\.(\s|$)|restore\s+(?:.*\s)?\.(\s|$))/i,
  // indir-çalıştır / gizlenmiş kod
  /:\(\)\s*\{/,
  /\b(curl|wget|iwr|irm|Invoke-WebRequest|Invoke-RestMethod)\b.*\|\s*(sh|bash|zsh|python\d?|node|powershell|pwsh|iex)\b/i,
  /\b(Invoke-Expression|iex)\b/i,
  /\b(powershell|pwsh)(\.exe)?\b.*\s-(e|ec|enc|encodedcommand)\b/i,
];

export function isDangerous(cmd: string): boolean {
  return DANGEROUS.some((r) => r.test(cmd));
}

export interface ToolHost {
  /** Onay kartı gösterir; kullanıcı izin verirse true. */
  approve(req: { kind: 'read' | 'write' | 'command'; title: string; detail?: string; dangerous?: boolean; showDiff?: () => void }): Promise<boolean>;
  /** Komut çıktısını canlı akıtır. */
  output(chunk: string): void;
}

export interface ToolResult {
  ok: boolean;
  /** Modele dönecek metin. */
  result: string;
  /** Kartta gösterilecek kısa özet. */
  summary: string;
  /** Kartta katlanabilir detay. */
  detail?: string;
  changedFile?: string;
  revertId?: string;
}

export class ToolExecutor {
  constructor(public readonly diff: DiffApplier) {}

  root(): vscode.Uri | undefined {
    return vscode.workspace.workspaceFolders?.[0]?.uri;
  }

  hasProjectRules(): boolean {
    const r = this.root();
    if (!r) {
      return false;
    }
    return ['.yerel-ajan.md', path.join('.vscode', 'yerel-ajan.md')].some((rel) => {
      try {
        return fs.existsSync(path.join(r.fsPath, rel));
      } catch {
        return false;
      }
    });
  }

  /** Çalışma klasöründe .yerel-ajan.md (veya .vscode/yerel-ajan.md) varsa okur. */
  async readProjectRules(): Promise<string | undefined> {
    const r = this.root();
    if (!r) {
      return undefined;
    }
    for (const rel of ['.yerel-ajan.md', '.vscode/yerel-ajan.md']) {
      const uri = vscode.Uri.joinPath(r, rel);
      try {
        if (await this.diff.exists(uri)) {
          const text = (await this.diff.readText(uri)).trim();
          if (text && !text.includes('\u0000')) {
            return text.length > MAX_PROJECT_RULES_CHARS ? text.slice(0, MAX_PROJECT_RULES_CHARS) + '\n... [kısaltıldı]' : text;
          }
        }
      } catch {
        // yoksay
      }
    }
    return undefined;
  }

  /** Yolu çalışma klasörüne göre çözer; dışarı çıkmaya çalışırsa hata verir (path traversal engeli). */
  resolve(p: string | undefined): vscode.Uri {
    const folders = vscode.workspace.workspaceFolders ?? [];
    if (!folders.length) {
      throw new Error('Açık bir çalışma klasörü yok. Önce bir klasör açın (File > Open Folder).');
    }
    const raw = (p ?? '.').trim().replace(/^["']|["']$/g, '') || '.';
    for (const f of folders) {
      const rootPath = f.uri.fsPath;
      const abs = path.isAbsolute(raw) ? path.normalize(raw) : path.resolve(rootPath, raw);
      if (isInside(rootPath, abs)) {
        return vscode.Uri.file(abs);
      }
    }
    throw new Error(`Çalışma klasörü dışındaki yollara erişim engellendi: ${raw}`);
  }

  rel(uri: vscode.Uri): string {
    return vscode.workspace.asRelativePath(uri, false);
  }

  async execute(
    name: string,
    args: Record<string, any>,
    host: ToolHost,
    opts: { mode: Mode; editTarget?: string; signal?: AbortSignal }
  ): Promise<ToolResult> {
    const spec = TOOL_SPECS.find((t) => t.name === name);
    if (!spec) {
      return { ok: false, result: `Unknown tool "${name}". Available: ${TOOL_SPECS.map((t) => t.name).join(', ')}`, summary: `Bilinmeyen araç: ${name}` };
    }
    for (const [k, v] of Object.entries(spec.parameters)) {
      if (v.required && (args[k] === undefined || args[k] === null)) {
        return { ok: false, result: `Missing required argument "${k}" for ${name}.`, summary: `${name}: eksik parametre ${k}` };
      }
    }
    if (spec.kind === 'read' && !vscode.workspace.getConfiguration('yerelAjan').get<boolean>('autoApproveReads', true)) {
      const targetLabel = args.path ?? args.query ?? '.';
      const ok = await host.approve({ kind: 'read', title: `${name}: ${targetLabel}`, detail: 'Dosya okuma / arama onay bekliyor' });
      if (!ok) {
        return { ok: false, result: 'The user declined this read operation.', summary: `✋ ${name} reddedildi` };
      }
    }
    try {
      switch (name) {
        case 'list_dir':
          return await this.listDir(args.path);
        case 'get_symbols':
          return await this.getSymbols(args.path);
        case 'read_file':
          return await this.readFile(args.path, args.start_line, args.end_line);
        case 'search':
          return await this.search(String(args.query), args.glob, !!args.regex);
        case 'write_file':
          return await this.writeFile(args.path, typeof args.content === 'string' ? args.content : JSON.stringify(args.content, null, 2), host, opts);
        case 'edit_file':
          return await this.editFile(args.path, String(args.old_str), String(args.new_str), host, opts);
        case 'run_command':
          return await this.runCommand(String(args.command), host, opts.signal);
        case 'get_diagnostics':
          return this.diagnostics(args.path);
      }
    } catch (e: any) {
      return { ok: false, result: `Error: ${e.message ?? e}`, summary: `${name} hata: ${e.message ?? e}` };
    }
    return { ok: false, result: 'Not implemented', summary: name };
  }

  private async listDir(p?: string): Promise<ToolResult> {
    const uri = this.resolve(p);
    const entries = await vscode.workspace.fs.readDirectory(uri);
    const skip = new Set(['.git', 'node_modules', '__pycache__', '.venv', 'venv', 'dist', 'out', '.next', 'build']);
    const lines = entries
      .sort((a, b) => (a[1] === b[1] ? a[0].localeCompare(b[0]) : a[1] === vscode.FileType.Directory ? -1 : 1))
      .map(([n, t]) => (t === vscode.FileType.Directory ? `${n}/${skip.has(n) ? ' (skipped)' : ''}` : n));
    const relPath = this.rel(uri) || '.';
    return { ok: true, result: truncate(lines.join('\n') || '(empty)'), summary: `📁 ${relPath} listelendi (${entries.length} öğe)`, detail: lines.join('\n') };
  }

  private async getSymbols(p: string): Promise<ToolResult> {
    const uri = this.resolve(p);
    const relPath = this.rel(uri);
    const text = await this.diff.readText(uri);
    if (text.includes('\u0000')) {
      return { ok: false, result: `${relPath} is a binary file.`, summary: `🧭 ${relPath}: ikili dosya` };
    }
    const totalLines = text.split(/\r?\n/).length;
    let lines: string[] = [];
    try {
      const raw = await vscode.commands.executeCommand<(vscode.DocumentSymbol | vscode.SymbolInformation)[]>('vscode.executeDocumentSymbolProvider', uri);
      if (Array.isArray(raw) && raw.length > 0) {
        const kindLabel = (k: vscode.SymbolKind) => vscode.SymbolKind[k]?.toLowerCase() ?? 'symbol';
        const walk = (syms: (vscode.DocumentSymbol | vscode.SymbolInformation)[], depth: number) => {
          for (const s of syms) {
            if ('range' in s) {
              const l1 = s.range.start.line + 1;
              const l2 = s.range.end.line + 1;
              lines.push(`${'  '.repeat(depth)}L${l1}-L${l2} ${kindLabel(s.kind)} ${s.name}`);
              if (s.children?.length && depth < 3) {
                walk(s.children, depth + 1);
              }
            } else if ('location' in s && s.location?.range) {
              const l1 = s.location.range.start.line + 1;
              const l2 = s.location.range.end.line + 1;
              lines.push(`L${l1}-L${l2} ${kindLabel(s.kind)} ${s.name}`);
            }
          }
        };
        walk(raw, 0);
      }
    } catch {
      // LSP yoksa yedek regex ayrıştırıcıya düş
    }
    if (!lines.length) {
      lines = extractSymbolsFallback(text);
    }
    const header = `File: ${relPath} (${totalLines} lines)`;
    const body = lines.length ? `${header}\n${lines.join('\n')}` : `${header}\nNo top-level symbols detected; use read_file to inspect lines.`;
    return {
      ok: true,
      result: truncate(body),
      summary: `🧭 ${relPath} sembolleri alındı (${lines.length} sembol)`,
      detail: body,
    };
  }

  private async readFile(p: string, start?: number, end?: number): Promise<ToolResult> {
    const uri = this.resolve(p);
    const text = await this.diff.readText(uri);
    if (text.includes('\u0000')) {
      return { ok: false, result: `${this.rel(uri)} is a binary file and cannot be read as text.`, summary: `📄 ${this.rel(uri)}: ikili dosya, okunmadı` };
    }
    const all = text.split(/\r?\n/);
    const s = Math.max(1, Number(start) || 1);
    const e = Math.min(all.length, Number(end) || s + READ_CHUNK_LINES - 1);
    const width = String(e).length;
    const body = all
      .slice(s - 1, e)
      .map((l, i) => `${String(s + i).padStart(width)}| ${l}`)
      .join('\n');
    const more = e < all.length ? `\n... (${all.length} lines total; call read_file with start_line=${e + 1} to read more)` : '';
    return {
      ok: true,
      result: truncate(body + more),
      summary: `📄 ${this.rel(uri)} okundu${s > 1 || e < all.length ? ` (satır ${s}-${e}/${all.length})` : ''}`,
    };
  }

  private async search(query: string, glob?: string, regex?: boolean): Promise<ToolResult> {
    const files = await vscode.workspace.findFiles(glob || '**/*', '{**/node_modules/**,**/.git/**,**/dist/**,**/out/**,**/.venv/**,**/venv/**,**/__pycache__/**}', 2000);
    let re: RegExp;
    try {
      re = regex ? new RegExp(query, 'i') : new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i');
    } catch (e: any) {
      return { ok: false, result: `Invalid regex: ${e.message}`, summary: 'Geçersiz regex' };
    }
    const hits: string[] = [];
    for (const f of files) {
      if (hits.length >= 100) {
        break;
      }
      let text: string;
      try {
        const st = await vscode.workspace.fs.stat(f);
        if (st.size > 1_000_000) {
          continue;
        }
        text = await this.diff.readText(f);
      } catch {
        continue;
      }
      if (text.includes('\u0000')) {
        continue;
      }
      const lines = text.split(/\r?\n/);
      for (let i = 0; i < lines.length && hits.length < 100; i++) {
        if (re.test(lines[i])) {
          hits.push(`${this.rel(f)}:${i + 1}: ${lines[i].trim().slice(0, 200)}`);
        }
      }
    }
    return { ok: true, result: truncate(hits.join('\n') || 'No matches.'), summary: `🔎 "${query}" arandı (${hits.length} sonuç)`, detail: hits.join('\n') };
  }

  private checkEditTarget(uri: vscode.Uri, opts: { mode: Mode; editTarget?: string }) {
    if (opts.mode === 'edit' && (!opts.editTarget || uri.fsPath.toLowerCase() !== opts.editTarget.toLowerCase())) {
      throw new Error(`Düzenle modunda yalnızca açık dosya değiştirilebilir (${opts.editTarget ? this.rel(vscode.Uri.file(opts.editTarget)) : 'açık dosya yok'}).`);
    }
  }

  private async confirmAndApply(uri: vscode.Uri, newContent: string, verb: string, host: ToolHost): Promise<ToolResult> {
    const auto = autoApprove('autoApproveWrites');
    const name = this.rel(uri);
    const { statsLabel, snippet } = await this.diff.summarizeDiff(uri, newContent);
    const showDiff = () => this.diff.showDiff(uri, newContent);
    if (!auto) {
      host.output(snippet);
      await showDiff();
      const ok = await host.approve({
        kind: 'write',
        title: `${verb}: ${name}`,
        detail: `${statsLabel} · Yan yana diff editörde açıldı`,
        showDiff,
      });
      if (!ok) {
        this.diff.closeProposedTabs();
        return {
          ok: false,
          result: 'The user rejected this change. Ask what they want instead, or try a different approach.',
          summary: `✋ ${name} değişikliği reddedildi (${statsLabel})`,
          detail: snippet,
        };
      }
    }
    const revertId = await this.diff.apply(uri, newContent);
    return {
      ok: true,
      result: `OK. ${verb} ${name} (${statsLabel}).`,
      summary: `✏️ ${name} ${verb === 'Oluştur' ? 'oluşturuldu' : 'düzenlendi'} (${statsLabel})`,
      detail: snippet,
      changedFile: uri.fsPath,
      revertId,
    };
  }

  private async writeFile(p: string, content: string, host: ToolHost, opts: { mode: Mode; editTarget?: string }): Promise<ToolResult> {
    const uri = this.resolve(p);
    this.checkEditTarget(uri, opts);
    const exists = await this.diff.exists(uri);
    return this.confirmAndApply(uri, content, exists ? 'Üzerine yaz' : 'Oluştur', host);
  }

  private async editFile(p: string, oldStr: string, newStr: string, host: ToolHost, opts: { mode: Mode; editTarget?: string }): Promise<ToolResult> {
    const uri = this.resolve(p);
    this.checkEditTarget(uri, opts);
    const text = await this.diff.readText(uri);
    const eol = text.includes('\r\n') ? '\r\n' : '\n';
    const norm = (s: string) => s.replace(/\r?\n/g, eol);
    const o = norm(oldStr);
    if (!o.trim()) {
      return { ok: false, result: 'old_str must not be empty. Use write_file to create or overwrite a file.', summary: `${this.rel(uri)}: boş old_str` };
    }
    const count = text.split(o).length - 1;
    if (count === 0) {
      const loose = replaceLinesLoose(text, o, norm(newStr), eol);
      if (typeof loose === 'string') {
        return this.confirmAndApply(uri, loose, 'Düzenle', host);
      }
      if (loose > 1) {
        return { ok: false, result: `old_str matches ${loose} places in ${this.rel(uri)}. Include more surrounding lines to make it unique.`, summary: `${this.rel(uri)}: ${loose} eşleşme (belirsiz)` };
      }
      return { ok: false, result: `old_str was not found in ${this.rel(uri)}. Read the file again and copy the exact text.`, summary: `${this.rel(uri)}: eşleşme bulunamadı` };
    }
    if (count > 1) {
      return { ok: false, result: `old_str matches ${count} places in ${this.rel(uri)}. Include more surrounding lines to make it unique.`, summary: `${this.rel(uri)}: ${count} eşleşme (belirsiz)` };
    }
    const newText = text.replace(o, () => norm(newStr));
    return this.confirmAndApply(uri, newText, 'Düzenle', host);
  }

  private async runCommand(command: string, host: ToolHost, signal?: AbortSignal): Promise<ToolResult> {
    const root = this.root();
    if (!root) {
      throw new Error('Açık bir çalışma klasörü yok.');
    }
    const cfg = vscode.workspace.getConfiguration('yerelAjan');
    const dangerous = isDangerous(command);
    if (!autoApprove('autoApproveCommands') || dangerous) {
      const ok = await host.approve({ kind: 'command', title: command, dangerous, detail: dangerous ? '⚠ Bu komut tehlikeli olabilir (silme/biçimlendirme vb.).' : undefined });
      if (!ok) {
        return { ok: false, result: 'The user declined to run this command.', summary: `✋ Komut reddedildi: ${command}` };
      }
    }
    const timeoutMs = Math.max(1, Number(cfg.get<number>('commandTimeoutSeconds', 120)) || 120) * 1000;
    if (signal?.aborted) {
      return { ok: false, result: 'Cancelled by user.', summary: `✋ Komut iptal edildi: ${command}` };
    }
    const isWin = process.platform === 'win32';
    return new Promise((resolve) => {
      const full = isWin ? `chcp 65001>nul & ${command}` : command;
      const p = cp.spawn(full, {
        cwd: root.fsPath,
        shell: true,
        windowsHide: true,
        detached: !isWin,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1', FORCE_COLOR: '0' },
      });
      let out = '';
      const onData = (dec: StringDecoder) => (d: Buffer) => {
        const s = dec.write(d);
        if (!s) {
          return;
        }
        out = capOutput(out + s);
        host.output(s);
      };
      p.stdout.on('data', onData(new StringDecoder('utf8')));
      p.stderr.on('data', onData(new StringDecoder('utf8')));
      let killedReason = '';
      const kill = (reason: string) => {
        killedReason = reason;
        if (isWin && p.pid) {
          cp.spawn('taskkill', ['/PID', String(p.pid), '/T', '/F'], { windowsHide: true });
          return;
        }
        try {
          process.kill(-p.pid!, 'SIGKILL');
        } catch {
          p.kill('SIGKILL');
        }
      };
      const onAbort = () => kill('cancelled by user');
      const timer = setTimeout(() => kill(`timed out after ${timeoutMs / 1000}s`), timeoutMs);
      signal?.addEventListener('abort', onAbort, { once: true });
      p.on('close', (code) => {
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
        const tail = killedReason ? `\n[process ${killedReason}]` : '';
        const result = `Exit code: ${code}${tail}\n${out.trim() ? truncate(out, 6000) : '(no output)'}`;
        resolve({ ok: code === 0, result, summary: `▶ ${command} (çıkış ${code}${killedReason ? ', ' + killedReason : ''})`, detail: truncate(out, MAX_DETAIL_CHARS) });
      });
      p.on('error', (e) => {
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
        resolve({ ok: false, result: `Failed to start: ${e.message}`, summary: `▶ ${command} başlatılamadı` });
      });
    });
  }

  private diagnostics(p?: string): ToolResult {
    const list: [vscode.Uri, readonly vscode.Diagnostic[]][] = p ? [[this.resolve(p), vscode.languages.getDiagnostics(this.resolve(p))]] : vscode.languages.getDiagnostics();
    const sev = ['error', 'warning', 'info', 'hint'];
    const lines: string[] = [];
    for (const [uri, diags] of list) {
      for (const d of diags) {
        if (d.severity <= vscode.DiagnosticSeverity.Warning) {
          lines.push(`${this.rel(uri)}:${d.range.start.line + 1}:${d.range.start.character + 1} ${sev[d.severity]}: ${d.message}`);
        }
      }
    }
    return { ok: true, result: truncate(lines.join('\n') || 'No errors or warnings.'), summary: `🩺 Tanılamalar alındı (${lines.length})` };
  }
}

function autoApprove(key: 'autoApproveWrites' | 'autoApproveCommands'): boolean {
  return vscode.workspace.isTrusted !== false && vscode.workspace.getConfiguration('yerelAjan').get<boolean>(key, false);
}

/** Dil sunucusu henüz hazır değilse metinden sınıf/fonksiyon/metod satırlarını çıkaran hafif yedek. */
export function extractSymbolsFallback(text: string): string[] {
  const lines = text.split(/\r?\n/);
  const out: string[] = [];
  const patterns: [RegExp, string][] = [
    [/^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)/, 'class'],
    [/^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)/, 'interface'],
    [/^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*=/, 'type'],
    [/^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)/, 'function'],
    [/^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(/, 'def'],
    [/^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)\s*\(/, 'func'],
    [/^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)/, 'fn'],
    [/^\s*(?:pub\s+)?(?:struct|enum|trait)\s+([A-Za-z_]\w*)/, 'type'],
  ];
  for (let i = 0; i < lines.length && out.length < 200; i++) {
    const line = lines[i];
    for (const [re, kind] of patterns) {
      const m = line.match(re);
      if (m) {
        const indent = (line.match(/^\s*/)?.[0].length ?? 0) >= 2 ? '  ' : '';
        out.push(`${indent}L${i + 1} ${kind} ${m[1]}`);
        break;
      }
    }
  }
  return out;
}

export function isInside(root: string, abs: string): boolean {
  const rel = path.relative(root, abs);
  return rel === '' || (rel !== '..' && !rel.startsWith('..' + path.sep) && !path.isAbsolute(rel));
}

function capOutput(s: string): string {
  if (s.length <= MAX_CAPTURE_CHARS) {
    return s;
  }
  const head = Math.floor(MAX_CAPTURE_CHARS * 0.25);
  return `${s.slice(0, head)}\n... [çıktı çok uzun, ortası atıldı] ...\n${s.slice(-(MAX_CAPTURE_CHARS - head - 1000))}`;
}

export function replaceLinesLoose(text: string, oldStr: string, newStr: string, eol: string): string | number {
  const lines = text.split(eol);
  const want = oldStr.split(eol).map((l) => l.trimEnd());
  const oldEndsWithEol = want.length > 1 && want[want.length - 1] === '';
  if (oldEndsWithEol) {
    want.pop();
  }
  if (!want.some((l) => l.length)) {
    return 0;
  }
  const hay = lines.map((l) => l.trimEnd());
  const starts: number[] = [];
  for (let i = 0; i + want.length <= hay.length; i++) {
    let match = true;
    for (let j = 0; j < want.length; j++) {
      if (hay[i + j] !== want[j]) {
        match = false;
        break;
      }
    }
    if (match) {
      starts.push(i);
    }
  }
  if (starts.length !== 1) {
    return starts.length;
  }
  const repl = newStr.split(eol);
  if (oldEndsWithEol) {
    if (repl.length > 1 && repl[repl.length - 1] === '') {
      repl.pop();
    } else {
      const after = lines.slice(starts[0] + want.length);
      repl[repl.length - 1] += after.shift() ?? '';
      return [...lines.slice(0, starts[0]), ...repl, ...after].join(eol);
    }
  }
  return [...lines.slice(0, starts[0]), ...repl, ...lines.slice(starts[0] + want.length)].join(eol);
}

export function truncate(s: string, max = MAX_RESULT_CHARS): string {
  if (s.length <= max) {
    return s;
  }
  const head = Math.floor(max * 0.6);
  return `${s.slice(0, head)}\n... [${s.length - max} characters truncated] ...\n${s.slice(s.length - (max - head))}`;
}
