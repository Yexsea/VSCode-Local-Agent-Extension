// Birim testleri için asgari 'vscode' sahtesi. Yalnızca saf mantığı (ayrıştırıcılar, bağlam kırpma, yol denetimi)
// test eden dosyaların içe aktarmalarını karşılar; gerçek editör davranışı F5 ile elle doğrulanır (bkz. proje.md).
import * as path from 'path';

export const workspaceFolders: { uri: { fsPath: string } }[] = [];
export const settings: Record<string, unknown> = {};

export const Uri = {
  file: (fsPath: string) => ({ fsPath, scheme: 'file', path: fsPath.replace(/\\/g, '/'), toString: () => `file://${fsPath}` }),
};

export const workspace = {
  get workspaceFolders() {
    return workspaceFolders.length ? workspaceFolders : undefined;
  },
  getConfiguration: () => ({ get: <T>(key: string, fallback?: T) => (key in settings ? (settings[key] as T) : fallback) }),
  asRelativePath: (p: string | { fsPath: string }) => {
    const abs = typeof p === 'string' ? p : p.fsPath;
    const root = workspaceFolders[0]?.uri.fsPath;
    return root ? path.relative(root, abs).replace(/\\/g, '/') : abs;
  },
};

export const window = { activeTextEditor: undefined, visibleTextEditors: [] };
export const commands = { executeCommand: async () => undefined };
export const languages = { getDiagnostics: () => [] };
export const FileType = { File: 1, Directory: 2 };
export const DiagnosticSeverity = { Error: 0, Warning: 1, Information: 2, Hint: 3 };
export const SymbolKind: Record<number, string> = { 4: 'Class', 5: 'Method', 10: 'Interface', 11: 'Function' };
