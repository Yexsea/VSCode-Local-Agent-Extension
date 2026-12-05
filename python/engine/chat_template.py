"""Mesajları modelin kendi chat şablonuyla prompt'a çevirir; şablon yoksa ChatML yedeği."""
from __future__ import annotations

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _normalize(messages: list[dict], allow_system: bool, allow_tool: bool) -> list[dict]:
    """Şablonun desteklemediği rolleri (system, tool) user mesajlarına katlar, ardışık aynı rolleri birleştirir."""
    out: list[dict] = []
    pending_system = ""
    for m in messages:
        role, content = m.get("role", "user"), m.get("content") or ""
        if role == "system" and not allow_system:
            pending_system += content + "\n\n"
            continue
        if role == "tool" and not allow_tool:
            role = "user"
            content = f"<tool_response>\n{content}\n</tool_response>"
        if role == "user" and pending_system:
            content = pending_system + content
            pending_system = ""
        if out and out[-1]["role"] == role and role != "system":
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    if pending_system:
        out.insert(0, {"role": "user", "content": pending_system.strip()})
    # Bazı şablonlar (Gemma, Llama-2) user/assistant sırasının user ile başlamasını ister
    if out and out[0]["role"] == "assistant":
        out.insert(0, {"role": "user", "content": "."})
    return out


def supports_tools(tokenizer) -> bool:
    tpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tpl, dict):
        return "tool_use" in tpl or any("tools" in str(v) for v in tpl.values())
    return bool(tpl) and "tools" in tpl and "tool_call" in tpl


def build_prompt(
    tokenizer,
    messages: list[dict],
    tools: list[dict] | None = None,
    enable_thinking: bool = True,
) -> tuple[str, bool]:
    """(prompt, native_tools_used) döndürür. Şablon araçları destekliyorsa (Qwen2.5, Qwen3, Llama 3.1, Hermes)
    araç şemaları modelin eğitildiği biçimde prompt'a yerleştirilir."""
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = CHATML

    def _apply(msgs: list[dict], **extra) -> str:
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking, **extra
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra)

    if tools and supports_tools(tokenizer):
        try:
            msgs = _normalize(messages, allow_system=True, allow_tool=True)
            return _apply(msgs, tools=tools), True
        except Exception:
            pass

    attempts = [
        dict(allow_system=True, allow_tool=True),
        dict(allow_system=True, allow_tool=False),
        dict(allow_system=False, allow_tool=False),
    ]
    last_err: Exception | None = None
    for opts in attempts:
        msgs = _normalize(messages, **opts)
        try:
            return _apply(msgs), False
        except Exception as e:  # şablon bu rol kombinasyonunu reddetti, daha basitini dene
            last_err = e
    raise RuntimeError(f"Chat şablonu uygulanamadı: {last_err}")
