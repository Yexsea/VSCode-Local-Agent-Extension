// Ajan döngüsünün "takılma" ve "sessiz kalma" korumaları: sahte model + sahte araçlarla uçtan uca.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { AgentLoop, AgentUI, calibrateTokens, estimateTokens, findRepetition, isSyntheticUser, resetTokenCalibration } from '../src/agent/AgentLoop';
import type { ChatMessage } from '../src/backend/BackendClient';
import { settings } from './vscode-stub';

type Reply = { text: string; stopped_by?: string; truncated_input?: boolean };

const call = (name: string, args: Record<string, unknown>) => `<tool_call>\n${JSON.stringify({ name, arguments: args })}\n`;

/** Sırayla verilen yanıtları akıtan sahte backend; yanıtlar biterse son yanıtı yineler (sonsuz döngü deneyen model). */
function harness(replies: Reply[], toolResult: (name: string, args: any) => { ok: boolean; result: string } = () => ({ ok: true, result: 'OK' })) {
  const executed: { name: string; args: any }[] = [];
  const notices: string[] = [];
  const shown: string[] = [];
  const cards: string[] = [];
  let requests = 0;
  let cancels = 0;
  const client = {
    async chat(_req: unknown, onToken: (t: string) => void, signal?: AbortSignal) {
      const r = replies[Math.min(requests++, replies.length - 1)];
      for (let i = 0; i < r.text.length; i += 40) {
        if (signal?.aborted) {
          throw Object.assign(new Error('aborted'), { name: 'AbortError' });
        }
        onToken(r.text.slice(i, i + 40));
      }
      if (signal?.aborted) {
        throw Object.assign(new Error('aborted'), { name: 'AbortError' });
      }
      const stopped_by = r.stopped_by ?? (r.text.includes('<tool_call>') ? '</tool_call>' : 'eos');
      return { prompt_tokens: 0, completion_tokens: 10, seconds: 1, time_to_first_token: 0, tokens_per_second: 10, stopped_by, truncated_input: !!r.truncated_input, vram_used: null };
    },
    cancelChat: async () => void cancels++,
  };
  const tools = {
    root: () => undefined,
    async execute(name: string, args: any) {
      executed.push({ name, args });
      const r = toolResult(name, args);
      return { ...r, summary: name };
    },
  };
  const ui: AgentUI = {
    beginAssistant() {},
    token() {},
    endAssistant: (t) => void shown.push(t),
    toolStart() {},
    toolEnd: (r) => void cards.push(r.summary),
    stats() {},
    progress() {},
    notice: (t) => void notices.push(t),
    approve: async () => true,
    output() {},
  };
  const history: ChatMessage[] = [{ role: 'user', content: 'görev' }];
  const run = (mode: 'ask' | 'edit' | 'agent' = 'agent') =>
    new AgentLoop(tools as any).run({ client: client as any, history, mode, ui, signal: new AbortController().signal });
  return { run, history, executed, notices, shown, cards, requests: () => requests, cancels: () => cancels };
}

test('normal akış: araç çağrısı → sonuç → özet', async () => {
  const h = harness([{ text: 'Bakıyorum.\n' + call('read_file', { path: 'a.py' }) }, { text: 'Dosya şunu yapıyor: ...' }]);
  await h.run();
  assert.deepEqual(h.executed, [{ name: 'read_file', args: { path: 'a.py' } }]);
  assert.equal(h.requests(), 2);
  assert.deepEqual(h.notices, []);
  assert.deepEqual(h.history.map((m) => m.role), ['user', 'assistant', 'tool', 'assistant']);
});

test('döngü: aynı araç çağrısını yineleyen model bir kez çalıştırılır, sonra tur durdurulur', async () => {
  const h = harness([{ text: call('read_file', { path: 'a.py' }) }]); // hep aynı çağrı
  await h.run();
  assert.equal(h.executed.length, 1, 'aynı çağrı yalnızca bir kez çalışmalı');
  assert.equal(h.requests(), 3, '1: çalıştır, 2: uyar, 3: durdur');
  assert.match(h.notices.at(-1)!, /aynı araç çağrısını \(read_file\) tekrar edip duruyor/);
  assert.ok(h.history.some((m) => m.role === 'tool' && m.content.includes('NOT executed again')));
});

test('döngü değil: arada dosya değişince aynı komut yeniden çalıştırılabilir (test → düzelt → test)', async () => {
  const h = harness([
    { text: call('run_command', { command: 'pytest -q' }) },
    { text: call('edit_file', { path: 'a.py', old_str: 'x', new_str: 'y' }) },
    { text: call('run_command', { command: 'pytest -q' }) },
    { text: 'Testler geçti.' },
  ]);
  await h.run();
  assert.deepEqual(h.executed.map((e) => e.name), ['run_command', 'edit_file', 'run_command']);
  assert.deepEqual(h.notices, []);
});

test('döngü: başarılı komutun hemen ardından aynı komut yeniden çalıştırılmaz', async () => {
  const h = harness([{ text: call('run_command', { command: 'python main.py' }) }]);
  await h.run();
  assert.equal(h.executed.length, 1);
  assert.match(h.notices.at(-1)!, /tekrar edip duruyor/);
});

test('döngü: özetteki "çalıştırmak için" kabuk bloğu, zaten çalışmış komutu yeniden tetiklemez', async () => {
  const summary = 'Bitti. Çalıştırmak için:\n```bash\npython main.py\n```\n';
  const h = harness([
    { text: 'Şunu çalıştırın:\n```bash\npython main.py\n```\n' }, // 1: komut gösterdi → bir kez uyarılır
    { text: 'Tamam:\n```bash\npython main.py\n```\n' }, // 2: yine gösterdi → biz çalıştırırız
    { text: summary }, // 3: özet aynı komutu gösteriyor → son yanıt sayılmalı
  ]);
  await h.run();
  assert.deepEqual(h.executed, [{ name: 'run_command', args: { command: 'python main.py' } }]);
  assert.equal(h.requests(), 3);
  assert.deepEqual(h.notices, []);
  assert.equal(h.shown.at(-1), summary.trim());
});

test('döngü: art arda başarısız araç adımları sınırda durdurulur', async () => {
  let n = 0;
  const h = harness(
    Array.from({ length: 30 }, (_, i) => ({ text: call('edit_file', { path: 'a.py', old_str: `yok${i}`, new_str: 'x' }) })),
    () => ({ ok: false, result: `old_str was not found (${n++})` })
  );
  await h.run();
  assert.equal(h.executed.length, 5);
  assert.match(h.notices.at(-1)!, /Art arda 5 araç adımı başarısız/);
});

test('döngü: bozuk araç çağrısı yineleyen model 25 adım değil 5 adımda durur', async () => {
  const h = harness([{ text: '<tool_call>\n{"name": "read_file", "arguments": {bozuk\n' }]);
  await h.run();
  assert.equal(h.requests(), 5);
  assert.equal(h.executed.length, 0);
  assert.match(h.notices.at(-1)!, /Art arda 5 araç adımı başarısız/);
});

test('token sınırında kesilen araç çağrısı çalıştırılmaz; model parçalı yazmaya yönlendirilir, ikincide durulur', async () => {
  const big = '<tool_call>\n{"name": "write_file", "arguments": {"path": "big.py", "content": "' + 'x = 1\\n'.repeat(300);
  const h = harness([{ text: big, stopped_by: 'length' }]);
  await h.run();
  assert.equal(h.executed.length, 0, 'yarım içerik dosyaya yazılmamalı');
  assert.equal(h.requests(), 2);
  assert.ok(h.history.some((m) => m.role === 'tool' && /cut off[\s\S]*in parts/.test(m.content)));
  assert.ok(!h.history.some((m) => m.role === 'assistant' && m.content.length > 500), 'dev yarım çağrı bağlama geri konmamalı');
  assert.match(h.notices.at(-1)!, /maxNewTokens/);
});

test('sessizlik: boş yanıt bir kez yeniden denenir, yanıt gelirse kullanıcı fark etmez', async () => {
  const h = harness([{ text: '' }, { text: 'İşte yanıt.' }]);
  await h.run('ask');
  assert.equal(h.requests(), 2);
  assert.equal(h.shown.at(-1), 'İşte yanıt.');
  assert.deepEqual(h.notices, []);
  assert.ok(h.history.some((m) => m.role === 'user' && isSyntheticUser(m.content)));
});

test('sessizlik: iki kez boş (ya da yalnızca <think>) yanıt açık bir bildirimle biter', async () => {
  const h = harness([{ text: '<think>hmm</think>' }, { text: '   ' }]);
  await h.run('ask');
  assert.equal(h.requests(), 2);
  assert.match(h.notices.at(-1)!, /boş yanıt döndürdü/);
});

test('sessizlik: düşünürken token sınırı dolarsa ve yanıt kesilirse kullanıcıya söylenir', async () => {
  const thinking = harness([{ text: '<think>' + 'uzun düşünce '.repeat(20), stopped_by: 'length' }]);
  await thinking.run('ask');
  assert.equal(thinking.requests(), 1);
  assert.match(thinking.notices.at(-1)!, /düşünme aşamasında/);

  const cut = harness([{ text: 'Yarım kalan bir açıklama', stopped_by: 'length' }]);
  await cut.run('ask');
  assert.match(cut.notices.at(-1)!, /token sınırında kesildi/);

  const trunc = harness([{ text: 'yanıt', truncated_input: true }]);
  await trunc.run('ask');
  assert.match(trunc.notices.at(-1)!, /baştan kırpıldı/);
  resetTokenCalibration();
});

test('döngü: kendini tekrar eden metin üretimi kesilir, ilk kopya korunur', async () => {
  const sentence = 'Bu işlemi tamamlamak için dosyayı güncelliyorum, lütfen bekleyin. ';
  const h = harness([{ text: 'Başlıyorum.\n' + sentence.repeat(200) }]);
  await h.run('ask');
  assert.equal(h.requests(), 1);
  assert.equal(h.cancels(), 1, 'backend üretimi iptal edilmeli');
  assert.match(h.notices.at(-1)!, /tekrar etmeye başladı/);
  const kept = h.shown.at(-1)!;
  assert.ok(kept.startsWith('Başlıyorum.') && kept.length < sentence.length * 3, `korunan metin çok uzun: ${kept.length}`);
});

test('findRepetition: gerçek döngüleri bulur, meşru yinelemeleri döngü saymaz', () => {
  const loop = 'Önce şunu yapalım. ' + 'Sonra dosyayı okuyup içeriğini kontrol edeceğim. '.repeat(12);
  const at = findRepetition(loop);
  assert.ok(at > 0 && at < 80, `ilk kopyanın sonu bekleniyordu, gelen ${at}`);
  const longBlock = 'def f(x):\n    """Açıklama satırı burada yer alıyor."""\n    return x * 2 + 1  # hesap\n\n';
  assert.ok(findRepetition('giriş\n' + longBlock.repeat(5)) > 0, 'uzun blok 4+ kez yinelenirse döngüdür');

  assert.equal(findRepetition('kısa metin'), -1);
  assert.equal(findRepetition('| a | b |\n' + '|---|---|\n' + '-'.repeat(600)), -1, 'ayırıcı çizgiler');
  assert.equal(findRepetition('data = [\n' + '    [0, 0, 0, 0, 0, 0],\n'.repeat(40)), -1, 'sıfır matrisi');
  assert.equal(findRepetition(' '.repeat(800)), -1, 'girinti');
  assert.equal(findRepetition(longBlock.repeat(2) + 'farklı bir son'), -1, 'iki kopya döngü değildir');
  const prose = Array.from({ length: 60 }, (_, i) => `Madde ${i}: bu satır öncekinden farklı bir içerik taşıyor (${i * 7}).`).join('\n');
  assert.equal(findRepetition(prose), -1, 'benzer ama farklı satırlar');
});

test('calibrateTokens: gerçek token sayısı tahmini yalnızca tedbirli yönde düzeltir', () => {
  resetTokenCalibration();
  const text = 'ş'.repeat(3200);
  const before = estimateTokens(text);
  assert.equal(before, 1004);
  const msgs: ChatMessage[] = [{ role: 'user', content: 'x'.repeat(4000) }];
  calibrateTokens(msgs, { prompt_tokens: 2000, truncated_input: false }); // gözlenen: 2 karakter/token
  assert.ok(estimateTokens(text) > before, 'yoğun tokenlı içerikte tahmin büyümeli');
  const mid = estimateTokens(text);
  calibrateTokens(msgs, { prompt_tokens: 400, truncated_input: false }); // 10 karakter/token: varsayılanın üstüne çıkamaz
  assert.ok(estimateTokens(text) >= before, 'tahmin varsayılandan iyimser olamaz');
  calibrateTokens(msgs, { prompt_tokens: 0, truncated_input: false }); // GGUF: yok say
  calibrateTokens(msgs, { prompt_tokens: 5000, truncated_input: true });
  assert.ok(estimateTokens(text) > before && mid > before);
  resetTokenCalibration();
  assert.equal(estimateTokens(text), before);
});

test('adım sınırı ayarı geçerli', async () => {
  settings.maxAgentSteps = 2;
  const h = harness(Array.from({ length: 5 }, (_, i) => ({ text: call('read_file', { path: `f${i}.py` }) })));
  await h.run();
  delete settings.maxAgentSteps;
  assert.equal(h.executed.length, 2);
  assert.match(h.notices.at(-1)!, /En fazla 2 ajan adımına/);
});
