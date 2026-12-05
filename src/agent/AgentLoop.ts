import * as vscode from 'vscode';
import { BackendClient, ChatMessage, GenStats, LiveProgress } from '../backend/BackendClient';
import { Mode, systemPrompt, TOOL_SPECS, toolSchemas, toolsForMode } from './prompts';
import { ToolExecutor, ToolHost, ToolResult } from './tools';

export interface ToolCall {
  name: string;
  arguments: Record<string, any>;
}

export interface AgentUI extends ToolHost {
  beginAssistant(): void;
  token(text: string): void;
  endAssistant(visibleText: string): void;
  toolStart(call: ToolCall): void;
  toolEnd(res: ToolResult): void;
  stats(s: GenStats): void;
  progress(p: LiveProgress): void;
  notice(text: string): void;
}

const CONTINUE_HINT =
  "[Continue with the next step of the user's request yourself, using a tool call if needed (e.g. run_command to run code). Only when every step is done, reply with a short final summary and no tool call.]";

const SHELL_BLOCK = /```(?:bash|sh|shell|cmd|bat|powershell|ps1|pwsh|console)\s*\n/i;
const NUDGE_RUN =
  'You showed a command instead of running it. Do not ask me to run it: call the run_command tool now with that command, then report the real output. If it must not be run, just say why.';

const EMPTY_NUDGE = 'Your last reply was empty. Answer my previous request now: either call a tool or write the answer.';
const REPEAT_MSG =
  'You already made this exact tool call and nothing has changed since; it was NOT executed again. Use the result you already have. Do something different, or if the task is done reply with a short final summary and no tool call.';
const CUTOFF_MSG = (limit: number) =>
  `Error: your tool call was cut off because the reply hit the output limit (${limit} tokens) before </tool_call>. Nothing was executed. Do NOT resend the same large call. Write large files in parts: create the file with write_file containing only the first part (about 100 lines), then add the rest with separate edit_file calls.`;

const STOP = ['</tool_call>', '<tool_response>', '<|im_end|>', '<|endoftext|>', '<|eot_id|>'];

const MAX_CONSECUTIVE_FAILURES = 5;
const REPEAT_WINDOW_STEPS = 4;

export function isSyntheticUser(content: string): boolean {
  return content === NUDGE_RUN || content === EMPTY_NUDGE;
}

/** Araç çağıran ajan döngüsü: model yanıtı → araç → sonuç → tekrar üret. */
export class AgentLoop {
  constructor(private readonly tools: ToolExecutor) {}

  async run(opts: {
    client: BackendClient;
    history: ChatMessage[];
    mode: Mode;
    ui: AgentUI;
    signal: AbortSignal;
    nativeTools?: boolean;
  }): Promise<void> {
    const { client, history, mode, ui, signal, nativeTools } = opts;
    const cfg = vscode.workspace.getConfiguration('yerelAjan');
    const maxSteps = cfg.get<number>('maxAgentSteps', 25);
    const contextLength = cfg.get<number>('contextLength', 8192);
    const maxNew = Math.min(cfg.get<number>('maxNewTokens', 2048), Math.floor(contextLength / 2));
    const enableThinking = cfg.get<boolean>('enableThinking', true);
    const editor =
      (vscode.window.activeTextEditor?.document.uri.scheme === 'file' ? vscode.window.activeTextEditor : undefined) ??
      vscode.window.visibleTextEditors.find((e) => e.document.uri.scheme === 'file');
    const activeFile = editor ? editor.document.uri.fsPath : undefined;
    const projectRules = typeof this.tools.readProjectRules === 'function' ? await this.tools.readProjectRules() : undefined;
    const sys: ChatMessage = {
      role: 'system',
      content: systemPrompt({
        mode,
        workspaceRoot: this.tools.root()?.fsPath,
        activeFile: activeFile ? vscode.workspace.asRelativePath(activeFile) : undefined,
        editTarget: activeFile ? vscode.workspace.asRelativePath(activeFile) : undefined,
        nativeTools,
        projectRules,
      }),
    };
    const allowed = new Set(toolsForMode(mode).map((t) => t.name));
    const toolReserve = nativeTools && allowed.size ? estimateTokens(JSON.stringify(toolSchemas(mode))) : 0;

    let nudged = false;
    let noticedTrim = false;
    let noticedTruncation = false;
    let emptyRetried = false;
    let failures = 0;
    let lengthCuts = 0;
    const seen = new Map<string, { count: number; step: number }>();
    const ranCommands = new Set<string>();
    const tooManyFailures = () => {
      if (failures < MAX_CONSECUTIVE_FAILURES) {
        return false;
      }
      ui.notice(`Art arda ${failures} araç adımı başarısız oldu; döngüye girmemek için tur durduruldu. İsteği daha küçük adımlara bölmeyi ya da daha yetenekli bir model kullanmayı deneyin.`);
      return true;
    };
    for (let step = 0; step < Math.max(1, maxSteps); step++) {
      if (signal.aborted) {
        return;
      }
      const { messages, dropped } = fitContext([sys, ...history], contextLength - maxNew - 64 - toolReserve);
      if (dropped && !noticedTrim) {
        noticedTrim = true;
        ui.notice(`Bağlam penceresi doldu: eski mesajlar kısaltıldı (${dropped}). Daha uzun geçmiş için bağlam uzunluğunu artırın ya da yeni sohbet açın.`);
      }
      ui.beginAssistant();
      let raw = '';
      let lastRepeatCheck = 0;
      let repeatAt = -1;
      const stepAbort = new AbortController();
      const forwardAbort = () => stepAbort.abort();
      signal.addEventListener('abort', forwardAbort, { once: true });
      let stats: GenStats | undefined;
      try {
        stats = await client.chat(
          {
            messages,
            max_new_tokens: maxNew,
            temperature: cfg.get<number>('temperature', 0.2),
            stop: allowed.size ? STOP : STOP.slice(2),
            context_length: contextLength,
            tools: allowed.size ? toolSchemas(mode) : undefined,
            enable_thinking: enableThinking,
          },
          (t) => {
            raw += t;
            ui.token(t);
            if (repeatAt === -1 && raw.length - lastRepeatCheck >= 160) {
              lastRepeatCheck = raw.length;
              repeatAt = findRepetition(raw);
              if (repeatAt !== -1) {
                stepAbort.abort();
              }
            }
          },
          stepAbort.signal,
          (p) => ui.progress(p)
        );
      } catch (e) {
        if (repeatAt === -1 || signal.aborted) {
          throw e;
        }
      } finally {
        signal.removeEventListener('abort', forwardAbort);
      }

      if (repeatAt !== -1) {
        client.cancelChat().catch(() => undefined);
        const kept = stripThink(raw.slice(0, repeatAt)).split('<tool_call>')[0].trim();
        ui.endAssistant(preserveThink(raw.slice(0, repeatAt), kept));
        history.push({ role: 'assistant', content: kept || '(output stopped: the model was repeating itself)' });
        ui.notice('Model aynı metni tekrar etmeye başladı; üretim durduruldu. İsteği yeniden ifade etmeyi, sıcaklığı biraz artırmayı ya da başka bir model kullanmayı deneyin.');
        return;
      }

      if (stats) {
        ui.stats(stats);
        calibrateTokens(messages, stats);
        if (stats.truncated_input && !noticedTruncation) {
          noticedTruncation = true;
          ui.notice('İstem bağlam penceresine sığmadı ve baştan kırpıldı; yanıt kalitesi düşebilir. Bağlam uzunluğunu artırın ya da yeni sohbet açın.');
        }
      }
      if (stats?.stopped_by === '</tool_call>') {
        raw += '</tool_call>';
      }
      const cutOff = stats?.stopped_by === 'length';
      let call = allowed.size ? parseToolCall(raw, allowed) : undefined;

      if (cutOff && allowed.size && (call?.error || stripThink(raw).includes('<tool_call>'))) {
        lengthCuts++;
        failures++;
        const before = stripThink(raw).split('<tool_call>')[0].trim();
        ui.endAssistant(preserveThink(raw, before));
        history.push({ role: 'assistant', content: `${before}\n[tool call cut off at the output limit]`.trim() });
        history.push({ role: 'tool', content: CUTOFF_MSG(maxNew) });
        ui.toolStart({ name: 'parse_error', arguments: {} });
        ui.toolEnd({ ok: false, result: 'cut off', summary: `⚠ Araç çağrısı ${maxNew} token sınırında kesildi; çalıştırılmadı` });
        if (lengthCuts >= 2) {
          ui.notice('Model iki kez çıktı token sınırına takıldı; tur durduruldu. Ayarlardan "maxNewTokens" (ve gerekirse bağlam uzunluğu) değerini artırın ya da dosyayı parçalar hâlinde yazmasını isteyin.');
          return;
        }
        continue;
      }

      if (!call && !stripThink(raw).trim()) {
        ui.endAssistant(preserveThink(raw, ''));
        if (cutOff) {
          history.push({ role: 'assistant', content: '(no answer: the output limit was reached while thinking)' });
          ui.notice('Model düşünme aşamasında çıktı token sınırına ulaştı ve yanıt yazamadı. "maxNewTokens" değerini artırın ya da daha kısa bir istek deneyin.');
          return;
        }
        if (!emptyRetried) {
          emptyRetried = true;
          history.push({ role: 'user', content: EMPTY_NUDGE });
          continue;
        }
        history.push({ role: 'assistant', content: '(empty reply)' });
        ui.notice('Model boş yanıt döndürdü. Mesajı düzenleyip yeniden gönderin; sürerse yeni sohbet açın ya da başka bir model deneyin.');
        return;
      }

      let shellCmd = !call && !cutOff && allowed.has('run_command') && step + 1 < maxSteps ? extractShellCommand(raw) : undefined;
      if (shellCmd && ranCommands.has(shellCmd)) {
        shellCmd = undefined;
      }
      if (shellCmd && !nudged) {
        nudged = true;
        ui.endAssistant(preserveThink(raw, stripThink(raw).trim()));
        history.push({ role: 'assistant', content: raw.trim() });
        history.push({ role: 'user', content: NUDGE_RUN });
        continue;
      }
      if (shellCmd) {
        const cleanRaw = stripThink(raw);
        const at = cleanRaw.search(SHELL_BLOCK);
        call = { call: { name: 'run_command', arguments: { command: shellCmd } }, before: at !== -1 ? cleanRaw.slice(0, at) : cleanRaw };
      }

      const visible = preserveThink(raw, call ? call.before.trim() : stripThink(raw).trim());
      ui.endAssistant(visible);
      history.push({ role: 'assistant', content: call ? `${call.before}<tool_call>\n${JSON.stringify(call.call)}\n</tool_call>` : raw.trim() });

      if (!call) {
        if (cutOff) {
          ui.notice('Yanıt çıktı token sınırında kesildi. Devam etmesi için "devam et" yazabilirsiniz.');
        }
        return;
      }
      if (call.error) {
        failures++;
        history.push({ role: 'tool', content: `Error: could not parse the tool call: ${call.error}. Output valid JSON exactly in the required format.` });
        ui.toolStart({ name: 'parse_error', arguments: {} });
        ui.toolEnd({ ok: false, result: call.error, summary: `⚠ Araç çağrısı ayrıştırılamadı: ${call.error}` });
        if (tooManyFailures()) {
          return;
        }
        continue;
      }

      const sig = `${call.call.name}:${JSON.stringify(call.call.arguments)}`;
      const prev = seen.get(sig);
      const count = prev && step - prev.step <= REPEAT_WINDOW_STEPS ? prev.count + 1 : 1;
      seen.set(sig, { count, step });
      if (count >= 2) {
        failures++;
        ui.toolStart(call.call);
        ui.toolEnd({ ok: false, result: REPEAT_MSG, summary: `↻ Aynı çağrı yinelendi, yeniden çalıştırılmadı: ${call.call.name}` });
        history.push({ role: 'tool', content: REPEAT_MSG });
        if (count >= 3) {
          ui.notice(`Model aynı araç çağrısını (${call.call.name}) tekrar edip duruyor; tur durduruldu.`);
          return;
        }
        if (tooManyFailures()) {
          return;
        }
        continue;
      }

      ui.toolStart(call.call);
      const res = await this.tools.execute(call.call.name, call.call.arguments, ui, {
        mode,
        editTarget: activeFile,
        signal,
      });
      ui.toolEnd(res);
      if (call.call.name === 'run_command') {
        ranCommands.add(String(call.call.arguments.command));
      }
      if (res.ok) {
        failures = 0;
        if (TOOL_SPECS.find((t) => t.name === call.call.name)?.kind !== 'read') {
          seen.clear();
          seen.set(sig, { count: 1, step });
        }
      } else {
        failures++;
      }
      history.push({ role: 'tool', content: `${res.result}\n\n${CONTINUE_HINT}` });
      if (signal.aborted) {
        return;
      }
      if (tooManyFailures()) {
        return;
      }
    }
    ui.notice(`En fazla ${maxSteps} ajan adımına ulaşıldı. Devam etmek için "devam et" yazabilirsiniz.`);
  }
}

export function extractShellCommand(raw: string): string | undefined {
  const m = stripThink(raw).match(/```(?:bash|sh|shell|cmd|bat|powershell|ps1|pwsh|console)\s*\n([\s\S]*?)```/i);
  if (!m) {
    return undefined;
  }
  const lines = m[1]
    .split(/\r?\n/)
    .map((l) => l.replace(/^\s*(\$|>|PS [^>]*>)\s*/, '').trim())
    .filter((l) => l && !l.startsWith('#') && !l.startsWith('REM '));
  return lines.length ? lines.join(' && ') : undefined;
}

function preserveThink(raw: string, bodyWithoutThink: string): string {
  const blocks: string[] = [];
  const re = /<think>([\s\S]*?)(?:<\/think>|$)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(raw))) {
    if (m[1].trim()) {
      blocks.push(m[1].trim());
    }
  }
  if (!blocks.length) {
    return bodyWithoutThink;
  }
  const thinkTag = `<think>${blocks.join('\n\n')}</think>`;
  return bodyWithoutThink ? `${thinkTag}\n\n${bodyWithoutThink}` : thinkTag;
}

function stripThink(s: string) {
  return s.replace(/<think>[\s\S]*?(<\/think>|$)/g, '');
}

export function parseToolCall(
  raw: string,
  allowed: Set<string>
): { call: ToolCall; before: string; error?: undefined } | { call: ToolCall; before: string; error: string } | undefined {
  const text = stripThink(raw);
  let start = text.indexOf('<tool_call>');
  let body: string | undefined;
  let before = '';
  if (start !== -1) {
    before = text.slice(0, start);
    const after = text.slice(start + '<tool_call>'.length);
    const end = after.indexOf('</tool_call>');
    body = (end === -1 ? after : after.slice(0, end)).trim();
  } else {
    const re = /\{\s*"name"\s*:/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text))) {
      const end = matchBrace(text, m.index);
      if (end === -1) {
        continue;
      }
      const candidate = text.slice(m.index, end + 1);
      if (/"(arguments|parameters)"\s*:/.test(candidate)) {
        start = m.index;
        before = text.slice(0, start).replace(/```(?:json|tool_call)?\s*$/, '');
        body = candidate;
        break;
      }
    }
  }
  if (body === undefined) {
    return undefined;
  }
  body = body.replace(/^```(?:json)?\s*/, '').replace(/\s*```$/, '');
  const parsed = lenientJson(body);
  const fallback: ToolCall = { name: 'unknown', arguments: {} };
  if (!parsed || typeof parsed !== 'object') {
    return { call: fallback, before, error: 'invalid JSON' };
  }
  const name = parsed.name ?? parsed.function?.name ?? parsed.tool;
  let args = parsed.arguments ?? parsed.parameters ?? parsed.function?.arguments ?? parsed.args ?? {};
  if (typeof args === 'string') {
    args = lenientJson(args) ?? {};
  }
  if (typeof name !== 'string' || !allowed.has(name)) {
    return { call: fallback, before, error: `unknown or unavailable tool "${name}". Available: ${[...allowed].join(', ')}` };
  }
  return { call: { name, arguments: args }, before };
}

function matchBrace(text: string, open: number): number {
  let depth = 0;
  let inStr = false;
  let triple = false;
  for (let i = open; i < text.length; i++) {
    const ch = text[i];
    if (triple) {
      if (text.startsWith('"""', i)) {
        triple = false;
        i += 2;
      }
      continue;
    }
    if (inStr) {
      if (ch === '\\') {
        i++;
      } else if (ch === '"') {
        inStr = false;
      }
      continue;
    }
    if (text.startsWith('"""', i)) {
      triple = true;
      i += 2;
    } else if (ch === '"') {
      inStr = true;
    } else if (ch === '{') {
      depth++;
    } else if (ch === '}' && --depth === 0) {
      return i;
    }
  }
  return -1;
}

export function lenientJson(s: string): any {
  try {
    return JSON.parse(s);
  } catch {
    // devam
  }
  s = s.replace(/"""\n?([\s\S]*?)"""/g, (_, body: string) => JSON.stringify(body));
  let out = '';
  let inStr = false;
  let esc = false;
  for (const ch of s) {
    if (inStr) {
      if (esc) {
        esc = false;
        out += ch;
        continue;
      }
      if (ch === '\\') {
        esc = true;
        out += ch;
        continue;
      }
      if (ch === '"') {
        inStr = false;
        out += ch;
        continue;
      }
      if (ch === '\n') {
        out += '\\n';
        continue;
      }
      if (ch === '\r') {
        out += '\\r';
        continue;
      }
      if (ch === '\t') {
        out += '\\t';
        continue;
      }
      out += ch;
    } else {
      if (ch === '"') {
        inStr = true;
      }
      out += ch;
    }
  }
  for (const candidate of [out, out.replace(/\}\s*$/, ''), out + '}']) {
    try {
      return JSON.parse(candidate);
    } catch {
      // sonraki
    }
  }
  return undefined;
}

const DEFAULT_CHARS_PER_TOKEN = 3.2;
let charsPerToken = DEFAULT_CHARS_PER_TOKEN;

export function estimateTokens(s: string): number {
  return Math.ceil(s.length / charsPerToken) + 4;
}

export function calibrateTokens(messages: ChatMessage[], stats: { prompt_tokens: number; truncated_input: boolean }): void {
  if (stats.truncated_input) {
    charsPerToken = Math.max(1.8, charsPerToken * 0.8);
    return;
  }
  if (stats.prompt_tokens < 200) {
    return;
  }
  const chars = messages.reduce((n, m) => n + m.content.length, 0);
  const observed = Math.max(1.8, Math.min(DEFAULT_CHARS_PER_TOKEN, chars / stats.prompt_tokens));
  charsPerToken = charsPerToken * 0.5 + observed * 0.5;
}

export function resetTokenCalibration(): void {
  charsPerToken = DEFAULT_CHARS_PER_TOKEN;
}

export function findRepetition(text: string): number {
  const n = text.length;
  if (n < 400) {
    return -1;
  }
  const maxPeriod = Math.min(600, Math.floor(n / 4));
  for (let p = 12; p <= maxPeriod; p++) {
    const reps = p >= 80 ? 4 : Math.max(6, Math.ceil(400 / p));
    if (p * reps > n) {
      continue;
    }
    const block = text.slice(n - p);
    let same = true;
    for (let k = 2; k <= reps; k++) {
      if (text.slice(n - k * p, n - (k - 1) * p) !== block) {
        same = false;
        break;
      }
    }
    if (!same || new Set(block).size < 10) {
      continue;
    }
    let start = n - reps * p;
    while (start - p >= 0 && text.slice(start - p, start) === block) {
      start -= p;
    }
    return start + p;
  }
  return -1;
}

export function fitContext(messages: ChatMessage[], budget: number): { messages: ChatMessage[]; dropped: number } {
  const msgs = messages.map((m) => ({ ...m }));
  const total = () => msgs.reduce((n, m) => n + estimateTokens(m.content), 0);
  let dropped = 0;
  for (let i = 1; i < msgs.length - 4 && total() > budget; i++) {
    if ((msgs[i].role === 'tool' || msgs[i].role === 'user') && msgs[i].content.length > 600) {
      msgs[i].content = msgs[i].content.slice(0, 300) + '\n... [kısaltıldı: bağlam penceresi] ...';
      dropped++;
    }
  }
  let lastUserIdx = -1;
  for (let i = msgs.length - 1; i >= 1; i--) {
    if (msgs[i].role === 'user') {
      lastUserIdx = i;
      break;
    }
  }
  while (total() > budget && lastUserIdx > 1) {
    msgs.splice(1, 1);
    lastUserIdx--;
    dropped++;
  }
  while (total() > budget && msgs.length > Math.max(2, lastUserIdx + 2)) {
    msgs.splice(lastUserIdx + 1, 1);
    dropped++;
  }
  if (total() > budget && msgs.length > 1) {
    let longestIdx = msgs.length - 1;
    for (let i = 1; i < msgs.length; i++) {
      if (msgs[i].content.length > msgs[longestIdx].content.length) {
        longestIdx = i;
      }
    }
    const target = msgs[longestIdx];
    const otherTokens = msgs.reduce((n, m, idx) => (idx === longestIdx ? n : n + estimateTokens(m.content)), 0);
    const keep = Math.max(400, Math.floor(Math.max(120, budget - otherTokens) * 3.2));
    if (target.content.length > keep) {
      target.content = target.content.slice(0, Math.floor(keep / 2)) + '\n... [kısaltıldı] ...\n' + target.content.slice(-Math.floor(keep / 2));
    }
  }
  while (msgs.length > 2 && msgs[1].role !== 'user') {
    msgs.splice(1, 1);
  }
  return { messages: msgs, dropped };
}
