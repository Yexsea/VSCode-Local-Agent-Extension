import * as vscode from 'vscode';
import { ChatMessage } from '../backend/BackendClient';
import type { Attachment } from '../context/Mentions';

/** Disk şişmesini önlemek için saklanan en fazla sohbet sayısı ve öğe başına metin sınırı. */
const MAX_CONVERSATIONS = 100;
const MAX_SAVED_MESSAGES = 120;
const MAX_SAVED_DETAIL_CHARS = 8_000;
const MAX_SAVED_MSG_CHARS = 32_000;

export interface TelemetryBadge {
  tps?: number | null;
  ttft?: number | null;
  tokens?: number;
  seconds?: number;
  vram?: string | null;
  cached?: string | null;
  text: string;
}

/** Webview'de yeniden çizmek için saklanan görünüm öğeleri. */
export type ViewItem =
  | { type: 'user'; text: string; attachments?: string[]; rawAttachments?: Attachment[] }
  | { type: 'assistant'; text: string; telemetry?: TelemetryBadge }
  | { type: 'tool'; summary: string; detail?: string; ok: boolean; file?: string; revertId?: string; reverted?: boolean }
  | { type: 'checkpoint'; id: string; files: string[]; reverted?: boolean }
  | { type: 'notice'; text: string };

export interface Conversation {
  id: string;
  title: string;
  created: number;
  updated: number;
  model?: string;
  mode: string;
  messages: ChatMessage[];
  view: ViewItem[];
}

export type ConversationSummary = Pick<Conversation, 'id' | 'title' | 'updated' | 'model'>;

/** Sohbetleri globalStorage/history/<id>.json olarak saklar; hızlı listeleme için index.json tutar ve eski sohbetleri budar. */
export class History {
  private readonly dir: vscode.Uri;
  private readonly indexUri: vscode.Uri;

  constructor(ctx: vscode.ExtensionContext) {
    this.dir = vscode.Uri.joinPath(ctx.globalStorageUri, 'history');
    this.indexUri = vscode.Uri.joinPath(this.dir, 'index.json');
  }

  static newConversation(mode: string): Conversation {
    const now = Date.now();
    return { id: now.toString(36) + Math.random().toString(36).slice(2, 6), title: 'Yeni sohbet', created: now, updated: now, mode, messages: [], view: [] };
  }

  private trimForStorage(c: Conversation): Conversation {
    const clip = (s: string, max: number) => (s.length <= max ? s : s.slice(0, max) + '\n... [geçmiş kaydında kısaltıldı]');
    return {
      ...c,
      messages: c.messages.slice(-MAX_SAVED_MESSAGES).map((m) => ({ ...m, content: clip(m.content, MAX_SAVED_MSG_CHARS) })),
      view: c.view.map((v) => (v.type === 'tool' && v.detail ? { ...v, detail: clip(v.detail, MAX_SAVED_DETAIL_CHARS) } : v)),
    };
  }

  private async readIndex(): Promise<ConversationSummary[] | undefined> {
    try {
      const bytes = await vscode.workspace.fs.readFile(this.indexUri);
      const parsed = JSON.parse(new TextDecoder().decode(bytes));
      return Array.isArray(parsed) ? parsed : undefined;
    } catch {
      return undefined;
    }
  }

  private async writeIndex(list: ConversationSummary[]): Promise<void> {
    await vscode.workspace.fs.createDirectory(this.dir);
    const sorted = [...list].sort((a, b) => b.updated - a.updated);
    await vscode.workspace.fs.writeFile(this.indexUri, new TextEncoder().encode(JSON.stringify(sorted)));
  }

  async save(c: Conversation): Promise<void> {
    if (!c.messages.length) {
      return;
    }
    c.updated = Date.now();
    await vscode.workspace.fs.createDirectory(this.dir);
    const compact = this.trimForStorage(c);
    await vscode.workspace.fs.writeFile(vscode.Uri.joinPath(this.dir, `${c.id}.json`), new TextEncoder().encode(JSON.stringify(compact)));

    const existing = (await this.list()).filter((x) => x.id !== c.id);
    existing.unshift({ id: c.id, title: c.title, updated: c.updated, model: c.model });
    // Depolama kotası: en eski sohbetleri diskten sil
    const overflow = existing.splice(MAX_CONVERSATIONS);
    for (const old of overflow) {
      await vscode.workspace.fs.delete(vscode.Uri.joinPath(this.dir, `${old.id}.json`)).then(undefined, () => undefined);
    }
    await this.writeIndex(existing);
  }

  async load(id: string): Promise<Conversation | undefined> {
    if (!/^[\w-]+$/.test(id) || id === 'index') {
      return undefined;
    }
    try {
      const bytes = await vscode.workspace.fs.readFile(vscode.Uri.joinPath(this.dir, `${id}.json`));
      return JSON.parse(new TextDecoder().decode(bytes));
    } catch {
      return undefined;
    }
  }

  async list(): Promise<ConversationSummary[]> {
    const idx = await this.readIndex();
    if (idx) {
      return idx.sort((a, b) => b.updated - a.updated);
    }
    let entries: [string, vscode.FileType][] = [];
    try {
      entries = await vscode.workspace.fs.readDirectory(this.dir);
    } catch {
      return [];
    }
    const out: ConversationSummary[] = [];
    for (const [name] of entries.filter(([n]) => n.endsWith('.json') && n !== 'index.json')) {
      const c = await this.load(name.slice(0, -5));
      if (c) {
        out.push({ id: c.id, title: c.title, updated: c.updated, model: c.model });
      }
    }
    out.sort((a, b) => b.updated - a.updated);
    if (out.length) {
      await this.writeIndex(out).catch(() => undefined);
    }
    return out;
  }

  async delete(id: string): Promise<void> {
    try {
      await vscode.workspace.fs.delete(vscode.Uri.joinPath(this.dir, `${id}.json`));
    } catch {
      // zaten yok
    }
    const idx = await this.readIndex();
    if (idx) {
      await this.writeIndex(idx.filter((x) => x.id !== id)).catch(() => undefined);
    }
  }

  async clearAll(): Promise<void> {
    try {
      await vscode.workspace.fs.delete(this.dir, { recursive: true, useTrash: false });
    } catch {
      // zaten yok
    }
  }
}
