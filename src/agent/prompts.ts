import * as os from 'os';

export type Mode = 'ask' | 'edit' | 'agent';

export interface ToolSpec {
  name: string;
  description: string;
  parameters: Record<string, { type: string; description: string; required?: boolean }>;
  kind: 'read' | 'write' | 'command';
}

export const TOOL_SPECS: ToolSpec[] = [
  {
    name: 'list_dir',
    kind: 'read',
    description: 'List files and folders in a directory of the workspace.',
    parameters: { path: { type: 'string', description: 'Directory path relative to the workspace root. Use "." for the root.' } },
  },
  {
    name: 'get_symbols',
    kind: 'read',
    description: 'List classes, functions, methods, and interfaces in a file with their 1-based line numbers. Call this on large files before read_file to jump straight to relevant lines.',
    parameters: {
      path: { type: 'string', description: 'File path relative to the workspace root.', required: true },
    },
  },
  {
    name: 'read_file',
    kind: 'read',
    description: 'Read a text file. Returns numbered lines. Large files are returned in chunks; use start_line/end_line to read more.',
    parameters: {
      path: { type: 'string', description: 'File path relative to the workspace root.', required: true },
      start_line: { type: 'integer', description: '1-based first line (optional).' },
      end_line: { type: 'integer', description: '1-based last line, inclusive (optional).' },
    },
  },
  {
    name: 'search',
    kind: 'read',
    description: 'Search text in workspace files. Returns matching lines as path:line: text.',
    parameters: {
      query: { type: 'string', description: 'Text or regular expression to search for.', required: true },
      glob: { type: 'string', description: 'Optional file glob, e.g. "**/*.py".' },
      regex: { type: 'boolean', description: 'Treat query as a regular expression (default false).' },
    },
  },
  {
    name: 'write_file',
    kind: 'write',
    description: 'Create a new file or completely overwrite an existing file with the given content.',
    parameters: {
      path: { type: 'string', description: 'File path relative to the workspace root.', required: true },
      content: { type: 'string', description: 'The full file content.', required: true },
    },
  },
  {
    name: 'edit_file',
    kind: 'write',
    description: 'Replace an exact snippet in an existing file. old_str must match the file exactly (including indentation) and be unique.',
    parameters: {
      path: { type: 'string', description: 'File path relative to the workspace root.', required: true },
      old_str: { type: 'string', description: 'Exact existing text to replace.', required: true },
      new_str: { type: 'string', description: 'Replacement text.', required: true },
    },
  },
  {
    name: 'run_command',
    kind: 'command',
    description: 'Run a shell command in the workspace root and return its output (stdout+stderr, exit code).',
    parameters: { command: { type: 'string', description: 'The command line to run.', required: true } },
  },
  {
    name: 'get_diagnostics',
    kind: 'read',
    description: 'Get compiler/linter errors and warnings from the editor, for one file or the whole workspace.',
    parameters: { path: { type: 'string', description: 'Optional file path. Omit for all files.' } },
  },
];

export function toolsForMode(mode: Mode): ToolSpec[] {
  if (mode === 'ask') {
    return [];
  }
  if (mode === 'edit') {
    return TOOL_SPECS.filter((t) => t.name !== 'run_command');
  }
  return TOOL_SPECS;
}

/** Standart JSON biçiminde araç şemaları — chat şablonu araç destekliyorsa (Qwen, Llama 3.1) backend bunları prompt'a yerleştirir. */
export function toolSchemas(mode: Mode) {
  return toolsForMode(mode).map((t) => ({
    type: 'function',
    function: {
      name: t.name,
      description: t.description,
      parameters: {
        type: 'object',
        properties: Object.fromEntries(Object.entries(t.parameters).map(([k, v]) => [k, { type: v.type, description: v.description }])),
        required: Object.entries(t.parameters)
          .filter(([, v]) => v.required)
          .map(([k]) => k),
      },
    },
  }));
}

function toolSchemaText(tools: ToolSpec[]): string {
  return tools
    .map((t) => {
      const params = Object.entries(t.parameters)
        .map(([k, v]) => `    - ${k} (${v.type}${v.required ? ', required' : ''}): ${v.description}`)
        .join('\n');
      return `- ${t.name}: ${t.description}\n${params}`;
    })
    .join('\n');
}

export interface PromptContext {
  mode: Mode;
  workspaceRoot?: string;
  activeFile?: string;
  editTarget?: string;
  nativeTools?: boolean;
  projectRules?: string;
}

export function systemPrompt(ctx: PromptContext): string {
  const tools = toolsForMode(ctx.mode);
  const env = [
    `Operating system: ${os.type()} ${os.release()} (${process.platform})`,
    process.platform === 'win32' ? 'Shell for run_command: cmd.exe (use Windows commands; "python" runs Python)' : 'Shell: /bin/sh',
    ctx.workspaceRoot ? `Workspace root: ${ctx.workspaceRoot}` : 'No workspace folder is open.',
    ctx.activeFile ? `Currently open file: ${ctx.activeFile}` : '',
    `Date: ${new Date().toISOString().slice(0, 10)}`,
  ]
    .filter(Boolean)
    .join('\n');

  const rulesBlock = ctx.projectRules?.trim()
    ? `\n\n# Project Rules (.yerel-ajan.md)\n${ctx.projectRules.trim()}`
    : '';

  const base = `You are "Yerel Ajan", an expert software engineering assistant running locally inside the user's code editor.
Always answer in the same language the user writes in (usually Turkish). Be concise and precise. Use Markdown, and put code in fenced code blocks with a language tag.

# Environment
${env}${rulesBlock}`;

  if (!tools.length) {
    return `${base}

You cannot access files or run commands in this mode. Answer using the context the user provides.`;
  }

  const editRule =
    ctx.mode === 'edit'
      ? `\n- EDIT MODE: you may only modify this file: ${ctx.editTarget ?? '(no file is open, so you cannot modify files)'}. You can read other files.`
      : '';

  return `${base}

# Tools
You can use tools to inspect and change the user's workspace. To call a tool, output EXACTLY this format and then stop writing:
<tool_call>
{"name": "<tool name>", "arguments": {<arguments as JSON>}}
</tool_call>

${ctx.nativeTools ? `Available tools: ${tools.map((t) => t.name).join(', ')} (their schemas are given above).` : `Available tools:
${toolSchemaText(tools)}`}

Example (reading a file):
<tool_call>
{"name": "read_file", "arguments": {"path": "src/main.py"}}
</tool_call>

# Rules
- Call at most ONE tool per message. After the call, stop and wait: the result will come back in a <tool_response> message.
- Use the <tool_call> tags exactly as shown. Do NOT wrap tool calls in \`\`\`json code blocks.
- NEVER guess or invent the output of a command or the content of a file. To know it, call the tool and wait for the <tool_response>.
- The arguments must be valid JSON. Escape newlines inside strings as \\n and quotes as \\".
- Paths are relative to the workspace root. Never access files outside the workspace.
- Work step by step, in order. A file you were asked to create does not exist until you create it with write_file; never run or read it before that.
- For large files, use get_symbols first to find class/function line ranges, then read_file with start_line/end_line.
- Read a file before editing it. Prefer edit_file for small changes; use write_file for new files or full rewrites.
- Do not invent tool results. Do not ask the user to run commands you can run yourself.
- When the task is finished, reply WITHOUT any tool call and give a short summary of what you did.${editRule}`;
}
