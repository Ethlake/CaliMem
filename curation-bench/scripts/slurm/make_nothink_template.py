#!/usr/bin/env python3
"""Patch a Qwen3-style chat template to force thinking OFF.

Qwen3.5 reasons by default (the chat template opens an unterminated ``<think>``
block on the generation prompt). When the model is used as a VLMEvalKit judge,
responses are capped at ``max_tokens=512`` and the reasoning consumes the whole
budget before the verdict is emitted, so judge extraction fails.

This rewrites the generation-prompt branch so it always emits the *closed* empty
``<think>\\n\\n</think>\\n\\n`` block (equivalent to ``enable_thinking=false`` /
the paper's Table 16 judge configuration), regardless of request kwargs.

Usage: make_nothink_template.py <src_chat_template.jinja> <out.jinja>
"""
import sys


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: make_nothink_template.py <src.jinja> <out.jinja>", file=sys.stderr)
        return 2
    src_path, out_path = sys.argv[1], sys.argv[2]
    lines = open(src_path, encoding="utf-8").read().splitlines(keepends=True)

    start = None
    for i, ln in enumerate(lines):
        if "enable_thinking is defined and enable_thinking is false" in ln:
            start = i
            break
    if start is None:
        print(
            "anchor 'enable_thinking is defined and enable_thinking is false' not found; "
            "template layout changed — inspect manually",
            file=sys.stderr,
        )
        return 1

    # Expected 5-line block: if / {{closed-think}} / else / {{open-think}} / endif
    block = lines[start:start + 5]
    if not block[0].strip().startswith("{%- if enable_thinking") or block[4].strip() != "{%- endif %}":
        print(f"unexpected block shape at line {start + 1}: {block!r}", file=sys.stderr)
        return 1

    indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
    replacement = (
        f"{indent}{{#- judge: thinking force-disabled (paper Table 16 enable_thinking=false) #}}\n"
        f"{indent}{{{{- '<think>\\n\\n</think>\\n\\n' }}}}\n"
    )
    new_lines = lines[:start] + [replacement] + lines[start + 5:]
    open(out_path, "w", encoding="utf-8").write("".join(new_lines))
    print(f"wrote no-think template: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
