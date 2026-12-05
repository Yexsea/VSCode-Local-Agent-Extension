/** Python backend için HTTP + SSE istemcisi. */

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
}

export interface GenStats {
  prompt_tokens: number;
  completion_tokens: number;
  seconds: number;
  time_to_first_token: number;
  tokens_per_second: number | null;
  stopped_by: string;
  truncated_input: boolean;
  prefill_seconds?: number;
  cached_tokens?: number;
  vram_used: number | null;
}

export interface LoadedModelInfo {
  id: string;
  path?: string;
  quantization: string;
  dtype: string;
  device: string;
  load_seconds: number;
  vram_after_load: number;
  native_tools?: boolean;
}

export interface LiveProgress {
  tokens: number;
  tokens_per_second: number;
  prefill_seconds: number;
  cached_tokens: number;
  prompt_tokens: number;
}

export interface Health {
  status: string;
  gpu: {
    available: boolean;
    name: string | null;
    vram_total: number;
    vram_used: number;
    ram_total?: number;
    ram_available?: number;
    torch: string;
    cuda: string | null;
  };
  vram_total: number;
  vram_used: number;
  loading: string | null;
  busy: boolean;
  loaded_model: LoadedModelInfo | null;
  models_dir: string;
  clients?: number;
}

export interface LocalModel {
  id: string;
  name: string;
  path: string;
  size: number;
  params: number | null;
  pre_quantized: boolean;
  gguf?: boolean;
  is_moe?: boolean;
  moe_label?: string | null;
  arch_label?: string | null;
  capabilities?: string[];
  note?: string | null;
  recommended_settings?: string;
  recommended_quant?: string;
  recommended_ctx?: number;
  recommended_temp?: number;
  execution_mode?: string;
  source_tag?: string | null;
  safetensors: boolean;
  vram_estimate: Record<string, number | null>;
  fit: Record<string, string>;
  incomplete: boolean;
  total_bytes: number | null;
  progress: number | null;
}

export interface RecommendedModel {
  id: string;
  name: string;
  category?: string;
  params_b: number;
  active_params_b?: number;
  moe?: boolean;
  is_moe?: boolean;
  moe_label?: string | null;
  arch_label?: string | null;
  capabilities?: string[];
  recommended_settings?: string;
  recommended_quant?: string;
  recommended_ctx?: number;
  recommended_temp?: number;
  execution_mode?: string;
  size_gb: number;
  note: string;
  gguf?: boolean;
  gated?: boolean;
  tools?: boolean;
  installed: boolean;
  vram_estimate: Record<string, number | null>;
  fit: Record<string, string>;
}

export interface HfSearchResult {
  id: string;
  downloads: number | null;
  likes: number | null;
  gated: boolean;
  tags: string[];
  compat: 'ok' | 'warn' | 'bad';
  compat_label: string;
  compat_reason: string;
  params_b: number | null;
  vram_estimate: number | null;
  fit: string;
  is_moe?: boolean;
  moe_label?: string | null;
  arch_label?: string | null;
  capabilities?: string[];
  note?: string | null;
  recommended_settings?: string;
}

export interface HfWhoami {
  has_token: boolean;
  valid: boolean;
  username: string | null;
  fullname: string | null;
  source: string;
  error: string | null;
}

export interface BenchmarkResult {
  model_id: string;
  device: string;
  quantization: string;
  tokens: number;
  seconds: number;
  ttft_ms: number;
  tokens_per_second: number;
  vram_used: number | null;
}

export interface DownloadPlan {
  repo_id?: string;
  url?: string;
  files: { path: string; size: number }[];
  total_bytes: number;
  target: string;
  already_bytes: number;
  disk_free: number;
  vram_total: number;
  params_estimate: number | null;
  vram_estimate: Record<string, number | null>;
  fit: Record<string, string>;
  gated?: boolean;
  safetensors?: boolean;
  gguf?: boolean;
}

export interface DownloadJob {
  id: string;
  label: string;
  source?: 'hf' | 'url';
  repo_id?: string | null;
  url?: string | null;
  name?: string | null;
  sha256?: string | null;
  status: 'running' | 'done' | 'error' | 'cancelled' | 'paused';
  error: string | null;
  result: string | null;
  downloaded: number;
  total: number;
  speed: number;
  eta: number | null;
  file: string;
}

export interface DownloadRequest {
  source: 'hf' | 'url';
  repo_id?: string;
  revision?: string;
  url?: string;
  name?: string;
  sha256?: string;
  allow_patterns?: string[];
}

export class BackendError extends Error {
  constructor(message: string, public status?: number) {
    super(message);
  }
}

export class BackendClient {
  constructor(public readonly baseUrl: string, private readonly token: string, private hfToken?: () => Promise<string | undefined>) {}

  private async headers(extra?: Record<string, string>): Promise<Record<string, string>> {
    const h: Record<string, string> = { 'x-yerel-token': this.token, 'content-type': 'application/json', ...extra };
    const hf = this.hfToken ? await this.hfToken() : undefined;
    if (hf) {
      h['x-hf-token'] = hf;
    }
    return h;
  }

  private async request<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
    const res = await fetch(this.baseUrl + path, {
      method,
      headers: await this.headers(),
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    if (!res.ok) {
      throw new BackendError(await errorText(res), res.status);
    }
    return (await res.json()) as T;
  }

  private async *stream(method: string, path: string, body?: unknown, signal?: AbortSignal): AsyncGenerator<any> {
    const res = await fetch(this.baseUrl + path, {
      method,
      headers: await this.headers({ accept: 'text/event-stream' }),
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    if (!res.ok || !res.body) {
      throw new BackendError(await errorText(res), res.status);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }
        buf += decoder.decode(value, { stream: true });
        let idx: number;
        while ((idx = buf.indexOf('\n\n')) !== -1) {
          const raw = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          const data = raw
            .split('\n')
            .filter((l) => l.startsWith('data:'))
            .map((l) => l.slice(5).trimStart())
            .join('\n');
          if (data) {
            yield JSON.parse(data);
          }
        }
      }
    } finally {
      reader.releaseLock();
    }
  }

  health(signal?: AbortSignal) {
    return this.request<Health>('GET', '/health', undefined, signal);
  }

  localModels(contextLen: number) {
    return this.request<LocalModel[]>('GET', `/models/local?context_len=${contextLen}`);
  }

  recommendedModels(contextLen: number) {
    return this.request<RecommendedModel[]>('GET', `/models/recommended?context_len=${contextLen}`);
  }

  async loadModel(
    req: { model_id: string; quantization: string; dtype: string; trust_remote_code: boolean; context_length?: number },
    onStatus?: (ev: { elapsed?: number; vram_used?: number; message?: string }) => void
  ): Promise<LoadedModelInfo> {
    for await (const ev of this.stream('POST', '/models/load', req)) {
      if (ev.type === 'status') {
        onStatus?.(ev);
      } else if (ev.type === 'error') {
        throw new BackendError(ev.message);
      } else if (ev.type === 'done') {
        return ev.model;
      }
    }
    throw new BackendError('Model yükleme akışı beklenmedik şekilde bitti');
  }

  unloadModel() {
    return this.request('POST', '/models/unload');
  }

  benchmarkModel(req: {
    model_id?: string;
    quantization?: string;
    dtype?: string;
    trust_remote_code?: boolean;
    context_length?: number;
    max_new_tokens?: number;
  }) {
    return this.request<BenchmarkResult>('POST', '/models/benchmark', req);
  }

  deleteModel(id: string) {
    return this.request('DELETE', `/models/local/${encodeURIComponent(id).replace(/%2F/g, '/')}`);
  }

  linkExternalModel(targetPath: string, id?: string) {
    return this.request<{ ok: boolean; entry: { id: string; name: string; path: string } }>('POST', '/models/link', {
      path: targetPath,
      id,
    });
  }

  async chat(
    req: {
      messages: ChatMessage[];
      max_new_tokens: number;
      temperature: number;
      stop?: string[];
      context_length: number;
      tools?: unknown[];
      enable_thinking?: boolean;
    },
    onToken: (t: string) => void,
    signal?: AbortSignal,
    onProgress?: (p: LiveProgress) => void
  ): Promise<GenStats | undefined> {
    for await (const ev of this.stream('POST', '/chat', req, signal)) {
      if (ev.type === 'token') {
        onToken(ev.text);
      } else if (ev.type === 'progress') {
        onProgress?.(ev);
      } else if (ev.type === 'error') {
        throw new BackendError(ev.message);
      } else if (ev.type === 'done') {
        return ev.stats;
      }
    }
    return undefined;
  }

  cancelChat() {
    return this.request('POST', '/chat/cancel');
  }

  hfSearch(q: string, quantization = '4bit', contextLen = 8192) {
    return this.request<HfSearchResult[]>(
      'GET',
      `/hf/search?q=${encodeURIComponent(q)}&quantization=${encodeURIComponent(quantization)}&context_len=${contextLen}`
    );
  }

  hfWhoami() {
    return this.request<HfWhoami>('GET', '/hf/whoami');
  }

  downloadPlan(req: DownloadRequest) {
    return this.request<DownloadPlan>('POST', '/download/plan', req);
  }

  downloadStart(req: DownloadRequest) {
    return this.request<{ id: string }>('POST', '/download', req);
  }

  downloads() {
    return this.request<DownloadJob[]>('GET', '/downloads');
  }

  async watchDownload(id: string, onUpdate: (j: DownloadJob) => void, signal?: AbortSignal): Promise<DownloadJob | undefined> {
    let last: DownloadJob | undefined;
    for await (const ev of this.stream('GET', `/download/${id}`, undefined, signal)) {
      last = ev as DownloadJob;
      onUpdate(last);
    }
    return last;
  }

  cancelDownload(id: string, pause = false) {
    return this.request('POST', `/download/${id}/cancel?pause=${pause}`);
  }

  registerSession(pid: number) {
    return this.request<{ ok: boolean; clients: number }>('POST', '/session/register', { pid });
  }

  unregisterSession(pid: number) {
    return this.request<{ ok: boolean; clients: number }>('POST', '/session/unregister', { pid });
  }

  shutdown() {
    return this.request<{ ok: boolean }>('POST', '/shutdown');
  }
}

async function errorText(res: Response): Promise<string> {
  try {
    const j: any = await res.json();
    return typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail ?? j);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}
