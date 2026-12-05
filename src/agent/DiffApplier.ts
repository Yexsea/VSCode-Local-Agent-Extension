import * as vscode from 'vscode';

export const PROPOSED_SCHEME = 'yerel-ajan-proposed';
/** Bellekte tutulan en fazla geri alma noktası ve toplam karakter bütçesi (~25 MB). */
const MAX_SNAPSHOTS = 200;
const MAX_SNAPSHOT_CHARS = 25_000_000;

export interface FileSnapshot {
  uri: vscode.Uri;
  existed: boolean;
  oldContent: string;
}

/** Önerilen değişiklikleri sanal belge olarak tutar; vscode.diff ile yan yana gösterir, WorkspaceEdit ile uygular ve Checkpoint Geri Alma (Revert) destekler. */
export class DiffApplier implements vscode.TextDocumentContentProvider, vscode.Disposable {
  private contents = new Map<string, string>();
  private snapshots = new Map<string, Map<string, FileSnapshot>>();
  private activeTurnCheckpoint?: string;
  private counter = 0;
  private readonly _onDidChange = new vscode.EventEmitter<vscode.Uri>();
  readonly onDidChange = this._onDidChange.event;
  private readonly reg: vscode.Disposable;

  constructor() {
    this.reg = vscode.workspace.registerTextDocumentContentProvider(PROPOSED_SCHEME, this);
  }

  provideTextDocumentContent(uri: vscode.Uri): string {
    return this.contents.get(uri.toString()) ?? '';
  }

  startTurnCheckpoint(): string {
    const id = `cp-${Date.now()}-${++this.counter}`;
    this.activeTurnCheckpoint = id;
    this.snapshots.set(id, new Map());
    return id;
  }

  endTurnCheckpoint(): { id: string; files: string[] } | undefined {
    const id = this.activeTurnCheckpoint;
    this.activeTurnCheckpoint = undefined;
    if (!id) {
      return undefined;
    }
    const files = this.getCheckpointFiles(id);
    if (!files.length) {
      this.snapshots.delete(id);
      return undefined;
    }
    return { id, files };
  }

  getCheckpointFiles(id: string): string[] {
    const m = this.snapshots.get(id);
    if (!m) {
      return [];
    }
    return [...m.values()].map((s) => vscode.workspace.asRelativePath(s.uri, false));
  }

  hasCheckpoint(id: string): boolean {
    const m = this.snapshots.get(id);
    return !!m && m.size > 0;
  }

  async revertCheckpoint(id: string): Promise<string[]> {
    const m = this.snapshots.get(id);
    if (!m || !m.size) {
      return [];
    }
    const reverted: string[] = [];
    for (const snap of m.values()) {
      const rel = vscode.workspace.asRelativePath(snap.uri, false);
      if (snap.existed) {
        const edit = new vscode.WorkspaceEdit();
        if (await this.exists(snap.uri)) {
          const doc = await vscode.workspace.openTextDocument(snap.uri);
          const full = new vscode.Range(doc.positionAt(0), doc.positionAt(doc.getText().length));
          edit.replace(snap.uri, full, snap.oldContent);
        } else {
          edit.createFile(snap.uri, { ignoreIfExists: true });
          edit.insert(snap.uri, new vscode.Position(0, 0), snap.oldContent);
        }
        await vscode.workspace.applyEdit(edit);
        const doc = await vscode.workspace.openTextDocument(snap.uri);
        await doc.save();
        reverted.push(rel);
      } else if (await this.exists(snap.uri)) {
        try {
          await vscode.workspace.fs.delete(snap.uri, { useTrash: true });
        } catch {
          await vscode.workspace.fs.delete(snap.uri, { useTrash: false });
        }
        reverted.push(`${rel} (silindi)`);
      }
    }
    this.snapshots.delete(id);
    return reverted;
  }

  private virtualUri(target: vscode.Uri, label: string, content: string): vscode.Uri {
    const uri = vscode.Uri.from({
      scheme: PROPOSED_SCHEME,
      path: target.path,
      query: `${label}-${++this.counter}`,
    });
    this.contents.set(uri.toString(), content);
    return uri;
  }

  async exists(uri: vscode.Uri): Promise<boolean> {
    try {
      await vscode.workspace.fs.stat(uri);
      return true;
    } catch {
      return false;
    }
  }

  async readText(uri: vscode.Uri): Promise<string> {
    const open = vscode.workspace.textDocuments.find((d) => d.uri.toString() === uri.toString());
    if (open) {
      return open.getText();
    }
    const bytes = await vscode.workspace.fs.readFile(uri);
    return new TextDecoder('utf-8').decode(bytes);
  }

  async summarizeDiff(target: vscode.Uri, newContent: string): Promise<{ firstLine: number; statsLabel: string; snippet: string }> {
    const exists = await this.exists(target);
    const oldContent = exists ? await this.readText(target) : '';
    const oldLines = oldContent ? oldContent.split(/\r?\n/) : [];
    const newLines = newContent.split(/\r?\n/);

    let prefix = 0;
    while (prefix < oldLines.length && prefix < newLines.length && oldLines[prefix] === newLines[prefix]) {
      prefix++;
    }
    let oldEnd = oldLines.length - 1;
    let newEnd = newLines.length - 1;
    while (oldEnd >= prefix && newEnd >= prefix && oldLines[oldEnd] === newLines[newEnd]) {
      oldEnd--;
      newEnd--;
    }

    const removed = oldLines.slice(prefix, oldEnd + 1);
    const added = newLines.slice(prefix, newEnd + 1);
    const firstLine = Math.max(0, prefix - 2);

    const ctxBefore = oldLines.slice(Math.max(0, prefix - 2), prefix).map((l) => `  ${l}`);
    const ctxAfter = newLines.slice(newEnd + 1, Math.min(newLines.length, newEnd + 3)).map((l) => `  ${l}`);
    const remLines = removed.slice(0, 40).map((l) => `- ${l}`);
    if (removed.length > 40) {
      remLines.push(`- ... (${removed.length - 40} satır daha silindi)`);
    }
    const addLines = added.slice(0, 40).map((l) => `+ ${l}`);
    if (added.length > 40) {
      addLines.push(`+ ... (${added.length - 40} satır daha eklendi)`);
    }

    const header = `@@ satır ${prefix + 1} (+${added.length} / -${removed.length}) @@`;
    const snippet = [header, ...ctxBefore, ...remLines, ...addLines, ...ctxAfter].join('\n');
    return {
      firstLine,
      statsLabel: `+${added.length} / -${removed.length} satır`,
      snippet,
    };
  }

  async showDiff(target: vscode.Uri, newContent: string, title?: string): Promise<void> {
    const exists = await this.exists(target);
    const { firstLine, statsLabel } = await this.summarizeDiff(target, newContent);
    const left = exists ? target : this.virtualUri(target, 'empty', '');
    const right = this.virtualUri(target, 'proposed', newContent);
    const name = vscode.workspace.asRelativePath(target);
    await vscode.commands.executeCommand(
      'vscode.diff',
      left,
      right,
      title ?? `${name} ↔ Yerel Ajan Önerisi (${statsLabel})`,
      {
        preview: true,
        preserveFocus: true,
        selection: new vscode.Range(firstLine, 0, firstLine, 0),
      }
    );
  }

  async apply(target: vscode.Uri, newContent: string): Promise<string> {
    const existed = await this.exists(target);
    const oldContent = existed ? await this.readText(target) : '';
    const key = target.fsPath.toLowerCase();

    const singleId = `rev-${Date.now()}-${++this.counter}`;
    this.snapshots.set(singleId, new Map([[key, { uri: target, existed, oldContent }]]));

    if (this.activeTurnCheckpoint) {
      const turnMap = this.snapshots.get(this.activeTurnCheckpoint);
      if (turnMap && !turnMap.has(key)) {
        turnMap.set(key, { uri: target, existed, oldContent });
      }
    }
    this.pruneSnapshots();

    const edit = new vscode.WorkspaceEdit();
    if (existed) {
      const doc = await vscode.workspace.openTextDocument(target);
      const full = new vscode.Range(doc.positionAt(0), doc.positionAt(doc.getText().length));
      edit.replace(target, full, newContent);
    } else {
      edit.createFile(target, { ignoreIfExists: true });
      edit.insert(target, new vscode.Position(0, 0), newContent);
    }
    const ok = await vscode.workspace.applyEdit(edit);
    if (!ok) {
      throw new Error('Düzenleme uygulanamadı');
    }
    const doc = await vscode.workspace.openTextDocument(target);
    await doc.save();
    this.closeProposedTabs();
    return singleId;
  }

  private totalSnapshotChars(): number {
    let total = 0;
    for (const m of this.snapshots.values()) {
      for (const s of m.values()) {
        total += s.oldContent.length;
      }
    }
    return total;
  }

  /** Hem sayı (200) hem de toplam bellek boyutu (~25 MB) sınırına göre en eski yedekleri temizler. */
  private pruneSnapshots() {
    for (const id of this.snapshots.keys()) {
      if (this.snapshots.size <= MAX_SNAPSHOTS && this.totalSnapshotChars() <= MAX_SNAPSHOT_CHARS) {
        break;
      }
      if (id !== this.activeTurnCheckpoint) {
        this.snapshots.delete(id);
      }
    }
  }

  closeProposedTabs() {
    for (const group of vscode.window.tabGroups.all) {
      for (const tab of group.tabs) {
        const input = tab.input;
        if (input instanceof vscode.TabInputTextDiff && input.modified.scheme === PROPOSED_SCHEME) {
          vscode.window.tabGroups.close(tab, true);
        }
      }
    }
    this.contents.clear();
  }

  dispose() {
    this.reg.dispose();
    this._onDidChange.dispose();
  }
}
