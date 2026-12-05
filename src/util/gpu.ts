import { execFile } from 'child_process';

export interface GpuInfo {
  name: string;
  memoryTotalMiB: number;
  driverVersion: string;
}

/** nvidia-smi ile GPU bilgisi; NVIDIA GPU yoksa undefined. */
export function detectGpu(): Promise<GpuInfo | undefined> {
  return new Promise((resolve) => {
    execFile(
      'nvidia-smi',
      ['--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
      { timeout: 10000, windowsHide: true },
      (err, stdout) => {
        if (err || !stdout.trim()) {
          return resolve(undefined);
        }
        const [name, mem, driver] = stdout.trim().split('\n')[0].split(',').map((s) => s.trim());
        resolve({ name, memoryTotalMiB: Number(mem), driverVersion: driver });
      }
    );
  });
}

/** Sürücü sürümüne göre uygun PyTorch CUDA wheel index'i. */
export function torchIndexFor(gpu: GpuInfo | undefined): { url: string; label: string } {
  if (!gpu) {
    return { url: 'https://download.pytorch.org/whl/cpu', label: 'CPU' };
  }
  const major = Number(gpu.driverVersion.split('.')[0]);
  if (major >= 570) {
    return { url: 'https://download.pytorch.org/whl/cu128', label: 'CUDA 12.8' };
  }
  if (major >= 550) {
    return { url: 'https://download.pytorch.org/whl/cu124', label: 'CUDA 12.4' };
  }
  if (major >= 530) {
    return { url: 'https://download.pytorch.org/whl/cu121', label: 'CUDA 12.1' };
  }
  return { url: 'https://download.pytorch.org/whl/cu118', label: 'CUDA 11.8' };
}

/** Sürücü sürümüne göre uygun llama-cpp-python prebuilt wheel index'i. */
export function llamaCppIndexFor(gpu: GpuInfo | undefined): string {
  if (!gpu) {
    return 'https://abetlen.github.io/llama-cpp-python/whl/cpu';
  }
  const major = Number(gpu.driverVersion.split('.')[0]);
  if (major >= 550) {
    return 'https://abetlen.github.io/llama-cpp-python/whl/cu124';
  }
  if (major >= 530) {
    return 'https://abetlen.github.io/llama-cpp-python/whl/cu121';
  }
  return 'https://abetlen.github.io/llama-cpp-python/whl/cpu';
}

export function formatBytes(n: number | null | undefined): string {
  if (!n) {
    return '0 B';
  }
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i++;
  }
  return `${n.toFixed(i >= 3 ? 1 : 0)} ${units[i]}`;
}
