import { Mode } from '../agent/prompts';

export interface SlashCommand {
  name: string;
  description: string;
}

export const SLASH_COMMANDS: SlashCommand[] = [
  { name: 'explain', description: 'Seçili kodu / aktif dosyayı açıkla' },
  { name: 'fix', description: 'Seçili koddaki hataları bul ve düzelt' },
  { name: 'test', description: 'Seçili kod için birim testleri yaz' },
  { name: 'doc', description: 'Seçili koda dokümantasyon/yorum ekle' },
  { name: 'clear', description: 'Sohbeti temizle (yeni sohbet)' },
  { name: 'model', description: 'Model seç' },
  { name: 'indir', description: 'Model indir: /indir <hf-repo-id veya url>' },
];

export type SlashResult =
  | { kind: 'prompt'; text: string; needsSelection: boolean; mode?: Mode }
  | { kind: 'action'; action: 'clear' | 'model' | 'download'; arg?: string }
  | undefined;

/** "/komut argümanlar" biçimindeki mesajı çözer. Komut değilse undefined. */
export function parseSlash(input: string): SlashResult {
  const m = input.trim().match(/^\/(\S+)\s*([\s\S]*)$/);
  if (!m) {
    return undefined;
  }
  const [, cmd, rest] = m;
  const extra = rest.trim() ? `\n\nEk not: ${rest.trim()}` : '';
  switch (cmd.toLowerCase()) {
    case 'explain':
    case 'açıkla':
      return { kind: 'prompt', needsSelection: true, mode: 'ask', text: `Bu kodun ne yaptığını adım adım açıkla. Önemli noktaları, olası hataları ve iyileştirme önerilerini belirt.${extra}` };
    case 'fix':
    case 'düzelt':
      return {
        kind: 'prompt',
        needsSelection: true,
        mode: 'edit',
        text: `Bu koddaki hataları ve sorunları bul ve düzelt. Değişikliği dosyaya uygula ve neyi neden değiştirdiğini kısaca açıkla.${extra}`,
      };
    case 'test':
      return { kind: 'prompt', needsSelection: true, mode: 'agent', text: `Bu kod için projenin kullandığı test çatısıyla kapsamlı birim testleri yaz ve uygun bir test dosyasına kaydet.${extra}` };
    case 'doc':
      return { kind: 'prompt', needsSelection: true, mode: 'edit', text: `Bu koda dilin standartlarına uygun dokümantasyon yorumları (docstring/JSDoc vb.) ekle ve dosyaya uygula.${extra}` };
    case 'clear':
    case 'temizle':
      return { kind: 'action', action: 'clear' };
    case 'model':
      return { kind: 'action', action: 'model' };
    case 'indir':
    case 'download':
      return { kind: 'action', action: 'download', arg: rest.trim() || undefined };
    default:
      return undefined;
  }
}
