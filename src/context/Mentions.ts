import * as vscode from 'vscode';
import * as path from 'path';

export type Attachment =
  | { kind: 'file'; path: string; label: string }
  | { kind: 'folder'; path: string; label: string }
  | { kind: 'selection'; label: string; path?: string; text?: string; startLine?: number }
  | { kind: 'activeFile'; label: string }
  | { kind: 'problems'; label: string };

const MAX_FILE_CHARS = 12000;
const EXCLUDE = '{**/node_modules/**,**/.git/**,**/dist/**,**/out/**,**/.venv/**,**/venv/**,**/__pycache__/**}';

export const SPECIAL_MENTIONS: Attachment[] = [
  { kind: 'activeFile', label: 'aktif-dosya' },
  { kind: 'selection', label: 'seçim' },
  { kind: 'problems', label: 'problems' },
];

/** @ yazınca gösterilecek öneriler. */
export async function suggestMentions(query: string): Promise<Attachment[]> {
  const q = query.toLowerCase();
  const special = SPECIAL_MENTIONS.filter((s) => s.label.startsWith(q));
  const root = vscode.workspace.workspaceFolders?.[0]?.uri;
  if (!root) {
    return special;
  }
  const glob = q ? `**/*${q.replace(/[{}[\]*?]/g, '')}*` : '**/*';
  const files = await vscode.workspace.findFiles(glob, EXCLUDE, 40);
  const folders = new Set<string>();
  const items: Attachment[] = files.map((f) => {
    const rel = vscode.workspace.asRelativePath(f, false);
    const dir = path.posix.dirname(rel.replace(/\\/g, '/'));
    if (dir !== '.' && dir.toLowerCase().includes(q)) {
      folders.add(dir);
    }
    return { kind: 'file', path: f.fsPath, label: rel };
  });
  items.sort((a, b) => a.label.length - b.label.length);
  const folderItems: Attachment[] = [...folders].slice(0, 5).map((d) => ({
    kind: 'folder',
    path: vscode.Uri.joinPath(root, d).fsPath,
    label: d + '/',
  }));
  return [...special, ...folderItems, ...items].slice(0, 30);
}

function fence(lang: string, body: string) {
  const ticks = body.includes('```') ? '````' : '```';
  return `${ticks}${lang}\n${body}\n${ticks}`;
}

function langOf(p: string) {
  return path.extname(p).slice(1) || '';
}

async function readText(uri: vscode.Uri): Promise<string> {
  const open = vscode.workspace.textDocuments.find((d) => d.uri.toString() === uri.toString());
  if (open) {
    return open.getText();
  }
  const text = new TextDecoder('utf-8').decode(await vscode.workspace.fs.readFile(uri));
  if (text.includes('\u0000')) {
    throw new Error('ikili dosya');
  }
  return text;
}

function clip(s: string) {
  return s.length > MAX_FILE_CHARS ? s.slice(0, MAX_FILE_CHARS) + `\n... [dosyanın kalanı kesildi, ${s.length} karakter]` : s;
}

/** Eklentileri modele gönderilecek bağlam metnine çevirir. */
export async function renderAttachments(atts: Attachment[]): Promise<string> {
  const parts: string[] = [];
  for (const a of atts) {
    try {
      switch (a.kind) {
        case 'file': {
          const uri = vscode.Uri.file(a.path);
          parts.push(`### Dosya: ${vscode.workspace.asRelativePath(uri)}\n${fence(langOf(a.path), clip(await readText(uri)))}`);
          break;
        }
        case 'folder': {
          const entries = await vscode.workspace.fs.readDirectory(vscode.Uri.file(a.path));
          parts.push(`### Klasör: ${a.label}\n${entries.map(([n, t]) => (t === vscode.FileType.Directory ? n + '/' : n)).join('\n')}`);
          break;
        }
        case 'activeFile': {
          const ed = vscode.window.activeTextEditor;
          if (ed) {
            parts.push(`### Aktif dosya: ${vscode.workspace.asRelativePath(ed.document.uri)}\n${fence(ed.document.languageId, clip(ed.document.getText()))}`);
          }
          break;
        }
        case 'selection': {
          if (a.text) {
            parts.push(`### Seçim: ${a.path ? vscode.workspace.asRelativePath(a.path) : ''}${a.startLine ? ` (satır ${a.startLine})` : ''}\n${fence(langOf(a.path ?? ''), clip(a.text))}`);
            break;
          }
          const ed = vscode.window.activeTextEditor;
          if (ed && !ed.selection.isEmpty) {
            parts.push(
              `### Seçim: ${vscode.workspace.asRelativePath(ed.document.uri)} (satır ${ed.selection.start.line + 1}-${ed.selection.end.line + 1})\n${fence(ed.document.languageId, clip(ed.document.getText(ed.selection)))}`
            );
          }
          break;
        }
        case 'problems': {
          const lines: string[] = [];
          for (const [uri, diags] of vscode.languages.getDiagnostics()) {
            for (const d of diags) {
              if (d.severity <= vscode.DiagnosticSeverity.Warning) {
                lines.push(`${vscode.workspace.asRelativePath(uri)}:${d.range.start.line + 1} ${d.severity === 0 ? 'error' : 'warning'}: ${d.message}`);
              }
            }
          }
          parts.push(`### Problemler\n${lines.slice(0, 100).join('\n') || 'Hata/uyarı yok.'}`);
          break;
        }
      }
    } catch (e: any) {
      parts.push(`### ${a.label}: okunamadı (${e.message})`);
    }
  }
  return parts.join('\n\n');
}

/** Mesaj metnindeki @dosya yollarını eklentiye dönüştürür. */
export async function mentionsInText(text: string): Promise<Attachment[]> {
  const out: Attachment[] = [];
  const root = vscode.workspace.workspaceFolders?.[0]?.uri;
  for (const m of text.matchAll(/(?:^|\s)@([^\s@]+)/g)) {
    const token = m[1].replace(/[.,;:!?)]+$/, '');
    const special = SPECIAL_MENTIONS.find((s) => s.label === token);
    if (special) {
      out.push(special);
      continue;
    }
    if (!root) {
      continue;
    }
    const uri = vscode.Uri.joinPath(root, token);
    // "@../../gizli" gibi bir yol çalışma klasörünün dışındaki dosyayı bağlama eklemesin
    const rel = path.relative(root.fsPath, uri.fsPath);
    if (rel === '..' || rel.startsWith('..' + path.sep) || path.isAbsolute(rel)) {
      continue;
    }
    try {
      const st = await vscode.workspace.fs.stat(uri);
      out.push(st.type === vscode.FileType.Directory ? { kind: 'folder', path: uri.fsPath, label: token } : { kind: 'file', path: uri.fsPath, label: token });
    } catch {
      // var olmayan yol; düz metin olarak kalır
    }
  }
  return out;
}
