// TypeScript birim testleri: test/*.test.ts dosyalarını esbuild ile paketler ('vscode' modülü sahte ile
// değiştirilir) ve Node'un yerleşik test koşucusuyla çalıştırır. Ek bağımlılık gerektirmez.
import * as esbuild from 'esbuild';
import { spawnSync } from 'node:child_process';
import { readdirSync, rmSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const outDir = join(root, 'out-test');
const tests = readdirSync(join(root, 'test')).filter((f) => f.endsWith('.test.ts'));
if (!tests.length) {
  console.error('test/ klasöründe *.test.ts bulunamadı');
  process.exit(1);
}

rmSync(outDir, { recursive: true, force: true });
await esbuild.build({
  absWorkingDir: root,
  entryPoints: tests.map((f) => join('test', f)),
  outdir: outDir,
  outExtension: { '.js': '.cjs' },
  bundle: true,
  platform: 'node',
  format: 'cjs',
  target: 'node20',
  sourcemap: 'inline',
  logLevel: 'warning',
  alias: { vscode: './test/vscode-stub.ts' },
});

const files = readdirSync(outDir).filter((f) => f.endsWith('.cjs')).map((f) => join(outDir, f));
const res = spawnSync(process.execPath, ['--enable-source-maps', '--test', ...files], { stdio: 'inherit', cwd: root });
process.exit(res.status ?? 1);
