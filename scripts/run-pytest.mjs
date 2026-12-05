// Python testlerini eklentinin kendi sanal ortamıyla (~/.yerel-ajan/venv) çalıştırır; yoksa PATH'teki python'a düşer.
// Belirli bir yorumlayıcı için: YEREL_AJAN_PYTHON=<yol> npm run test:py
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const venv = process.platform === 'win32'
  ? join(homedir(), '.yerel-ajan', 'venv', 'Scripts', 'python.exe')
  : join(homedir(), '.yerel-ajan', 'venv', 'bin', 'python');
const python = process.env.YEREL_AJAN_PYTHON || (existsSync(venv) ? venv : 'python');

console.log(`pytest: ${python}`);
const res = spawnSync(python, ['-m', 'pytest', 'tests', '-q', '-p', 'no:cacheprovider', ...process.argv.slice(2)], {
  stdio: 'inherit',
  cwd: join(root, 'python'),
});
if (res.error) {
  console.error(`Python çalıştırılamadı (${python}): ${res.error.message}`);
}
process.exit(res.status ?? 1);
