#!/usr/bin/env python3
"""Render Codex trajectory JSONL files as readable Markdown.

The Slurm launcher produces two related Codex trajectory formats:

- ``_agent/logs/codex-apptainer-*.jsonl``: the readable ``codex exec --json``
  stream captured by ``tee``.
- ``_agent/home/.codex/sessions/**/rollout-*.jsonl``: Codex's internal session
  archive, which includes richer metadata and encrypted reasoning payloads.

This script autodetects both formats and emits a compact Markdown timeline.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any


EXEC_TYPES = {
    "thread.started",
    "turn.started",
    "item.started",
    "item.completed",
    "turn.completed",
}
ROLLOUT_TYPES = {"session_meta", "event_msg", "response_item", "turn_context"}

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(
        r"(?i)(OPENAI_API_KEY|TOGETHER_API_KEY|ANTHROPIC_API_KEY|API_KEY|TOKEN|SECRET|PASSWORD)"
        r"([=:]\s*)([^\s'\",}]+)"
    ),
    re.compile(
        r"(?i)(\"(?:api[_-]?key|token|secret|password)\"\s*:\s*\")([^\"]+)(\")"
    ),
]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Codex JSONL trajectory logs to readable Markdown.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Input trajectory JSONL file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output Markdown path. Writes to stdout when omitted.",
    )
    parser.add_argument(
        "--format",
        choices=("auto", "exec", "rollout"),
        default="auto",
        help="Input format. Use auto for normal launcher/session files.",
    )
    parser.add_argument(
        "--max-output-lines",
        type=int,
        default=120,
        help="Maximum lines to keep for each command/tool output block. Use 0 to disable.",
    )
    parser.add_argument(
        "--max-output-chars",
        type=int,
        default=20000,
        help="Maximum characters to keep for each command/tool output block. Use 0 to disable.",
    )
    parser.add_argument(
        "--include-context",
        action="store_true",
        help="Include rollout developer/user context and turn_context records.",
    )
    parser.add_argument(
        "--include-reasoning",
        action="store_true",
        help="Include reasoning summaries and encrypted payload byte counts. Encrypted content is not printed.",
    )
    parser.add_argument(
        "--include-token-counts",
        action="store_true",
        help="Include every rollout token_count event in the timeline.",
    )
    parser.add_argument(
        "--no-redact",
        action="store_true",
        help="Disable simple secret redaction in rendered text.",
    )
    return parser.parse_args(argv)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle, 1):
            raw = line.rstrip("\n")
            if not raw:
                continue
            try:
                record = json.loads(raw)
                if not isinstance(record, dict):
                    raise ValueError("top-level JSON value is not an object")
                record["_lineno"] = lineno
                records.append(record)
            except Exception as exc:
                records.append(
                    {
                        "type": "raw_line",
                        "_lineno": lineno,
                        "raw": raw,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    return records


def detect_format(records: list[dict[str, Any]], explicit: str) -> str:
    if explicit != "auto":
        return explicit
    types = {str(record.get("type")) for record in records}
    if types & EXEC_TYPES:
        return "exec"
    if types & ROLLOUT_TYPES:
        return "rollout"
    raise SystemExit("Could not autodetect trajectory format; pass --format exec or --format rollout.")


def redact_text(text: str, *, enabled: bool) -> str:
    if not enabled:
        return text
    redacted = text
    redacted = SECRET_PATTERNS[0].sub("[REDACTED]", redacted)
    redacted = SECRET_PATTERNS[1].sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", redacted)
    redacted = SECRET_PATTERNS[2].sub(lambda m: f"{m.group(1)}[REDACTED]{m.group(3)}", redacted)
    return redacted


def truncate_text(text: str, *, max_lines: int, max_chars: int) -> str:
    truncated = text
    if max_lines > 0:
        lines = truncated.splitlines()
        if len(lines) > max_lines:
            omitted = len(lines) - max_lines
            truncated = "\n".join(lines[:max_lines]) + f"\n... [truncated {omitted} lines]"
    if max_chars > 0 and len(truncated) > max_chars:
        omitted = len(truncated) - max_chars
        truncated = truncated[:max_chars] + f"\n... [truncated {omitted} characters]"
    return truncated


def sanitize_block(text: Any, args: argparse.Namespace) -> str:
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = json.dumps(text, indent=2, ensure_ascii=False)
    text = redact_text(text, enabled=not args.no_redact)
    return truncate_text(
        text,
        max_lines=args.max_output_lines,
        max_chars=args.max_output_chars,
    )


def escape_inline(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def fenced(text: str, lang: str = "text") -> str:
    fence = "```"
    if "```" in text:
        fence = "````"
    return f"{fence}{lang}\n{text}\n{fence}"


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text is None:
                    text = item.get("input_text") or item.get("output_text")
                if text is not None:
                    parts.append(str(text))
                else:
                    parts.append(json.dumps(item, indent=2, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, indent=2, ensure_ascii=False)


def parse_json_arg(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


class Markdown:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.step = 0

    def add(self, line: str = "") -> None:
        self.lines.append(line)

    def section(self, title: str) -> None:
        self.step += 1
        self.add("")
        self.add(f"## {self.step}. {title}")

    def table(self, rows: list[tuple[str, Any]]) -> None:
        self.add("")
        self.add("| Field | Value |")
        self.add("|---|---|")
        for key, value in rows:
            self.add(f"| {escape_inline(key)} | {escape_inline(value)} |")

    def text_block(self, text: str, args: argparse.Namespace) -> None:
        text = sanitize_block(text, args)
        if text.strip():
            self.add("")
            self.add(text)
        else:
            self.add("")
            self.add("_No text captured._")

    def code_block(self, text: Any, lang: str, args: argparse.Namespace) -> None:
        text = sanitize_block(text, args)
        if not text.strip():
            self.add("")
            self.add("_No captured output._")
            return
        self.add("")
        self.add(fenced(text, lang))

    def render(self) -> str:
        return "\n".join(self.lines).rstrip() + "\n"


def add_summary(md: Markdown, source: Path, fmt: str, records: list[dict[str, Any]]) -> None:
    type_counts = Counter(str(record.get("type")) for record in records)
    raw_count = type_counts.get("raw_line", 0)
    md.add("# Codex Trajectory")
    md.add("")
    md.add(f"- Source: `{source}`")
    md.add(f"- Detected format: `{fmt}`")
    md.add(f"- Records: `{len(records)}`")
    if raw_count:
        md.add(f"- Non-JSON raw log lines preserved: `{raw_count}`")

    if fmt == "exec":
        item_counts: Counter[str] = Counter()
        thread_id = None
        usage = None
        for record in records:
            if record.get("type") == "thread.started":
                thread_id = record.get("thread_id")
            if record.get("type") == "turn.completed":
                usage = record.get("usage")
            item = record.get("item")
            if isinstance(item, dict):
                item_counts[str(item.get("type"))] += 1
        if thread_id:
            md.add(f"- Thread: `{thread_id}`")
        if usage:
            md.add(f"- Final usage: `{json.dumps(usage, sort_keys=True)}`")
        if item_counts:
            md.add("")
            md.add("| Item Type | Count |")
            md.add("|---|---:|")
            for key, count in sorted(item_counts.items()):
                md.add(f"| `{key}` | {count} |")
    else:
        payload_counts: Counter[str] = Counter()
        event_counts: Counter[str] = Counter()
        session_id = None
        last_token_count = None
        for record in records:
            payload = record.get("payload")
            if record.get("type") == "session_meta" and isinstance(payload, dict):
                session_id = payload.get("id")
            if isinstance(payload, dict):
                payload_type = str(payload.get("type") or "<missing>")
                payload_counts[payload_type] += 1
                if record.get("type") == "event_msg":
                    event_counts[payload_type] += 1
                    if payload_type == "token_count":
                        info = payload.get("info") or {}
                        if isinstance(info, dict):
                            last_token_count = info.get("total_token_usage") or last_token_count
        if session_id:
            md.add(f"- Session: `{session_id}`")
        if last_token_count:
            md.add(f"- Final token usage: `{json.dumps(last_token_count, sort_keys=True)}`")
        if payload_counts:
            md.add("")
            md.add("| Payload Type | Count |")
            md.add("|---|---:|")
            for key, count in sorted(payload_counts.items()):
                md.add(f"| `{key}` | {count} |")
        if event_counts:
            md.add("")
            md.add("| Event Type | Count |")
            md.add("|---|---:|")
            for key, count in sorted(event_counts.items()):
                md.add(f"| `{key}` | {count} |")


def render_exec_item(md: Markdown, item: dict[str, Any], args: argparse.Namespace, *, status_label: str) -> None:
    item_type = item.get("type")
    item_id = item.get("id", "unknown")

    if item_type == "agent_message":
        md.section(f"Agent Message `{item_id}`")
        md.text_block(str(item.get("text", "")), args)
        return

    if item_type == "command_execution":
        exit_code = item.get("exit_code")
        status = item.get("status", status_label)
        title = f"Command `{item_id}`"
        if exit_code is not None:
            title += f" exit {exit_code}"
        elif status:
            title += f" {status}"
        md.section(title)
        md.add("")
        md.add(f"- Status: `{status}`")
        if exit_code is not None:
            md.add(f"- Exit code: `{exit_code}`")
        command = str(item.get("command", ""))
        md.add("")
        md.add("Command:")
        md.code_block(command, "bash", args)
        output = item.get("aggregated_output")
        if output is not None:
            md.add("")
            md.add("Output:")
            md.code_block(output, "text", args)
        return

    if item_type == "file_change":
        md.section(f"File Change `{item_id}`")
        md.add("")
        md.add(f"- Status: `{item.get('status', status_label)}`")
        changes = item.get("changes")
        if isinstance(changes, list) and changes:
            md.add("")
            for change in changes:
                if isinstance(change, dict):
                    md.add(
                        f"- `{change.get('kind', 'change')}` `{change.get('path', '<unknown>')}`"
                    )
                else:
                    md.add(f"- `{change}`")
        else:
            md.code_block(item, "json", args)
        return

    md.section(f"Item `{item_id}` `{item_type}`")
    md.code_block(json.dumps(item, indent=2, ensure_ascii=False), "json", args)


def render_exec(records: list[dict[str, Any]], source: Path, args: argparse.Namespace) -> str:
    md = Markdown()
    add_summary(md, source, "exec", records)

    completed_ids = {
        record.get("item", {}).get("id")
        for record in records
        if record.get("type") == "item.completed" and isinstance(record.get("item"), dict)
    }

    for record in records:
        record_type = record.get("type")
        if record_type == "raw_line":
            md.section(f"Raw Log Line {record.get('_lineno')}")
            md.add("")
            md.add(f"- Parse error: `{record.get('error')}`")
            md.code_block(record.get("raw", ""), "text", args)
            continue

        if record_type == "thread.started":
            md.section("Thread Started")
            md.table([("Thread ID", record.get("thread_id")), ("Line", record.get("_lineno"))])
            continue

        if record_type == "turn.started":
            md.section("Turn Started")
            md.table([("Line", record.get("_lineno"))])
            continue

        if record_type == "item.completed" and isinstance(record.get("item"), dict):
            render_exec_item(md, record["item"], args, status_label="completed")
            continue

        if record_type == "item.started" and isinstance(record.get("item"), dict):
            item = record["item"]
            if item.get("id") not in completed_ids:
                render_exec_item(md, item, args, status_label="started")
            continue

        if record_type == "turn.completed":
            md.section("Turn Completed")
            md.table([("Usage", json.dumps(record.get("usage"), sort_keys=True))])
            continue

    return md.render()


def render_tool_call(md: Markdown, payload: dict[str, Any], args: argparse.Namespace, *, custom: bool) -> None:
    name = payload.get("name", "unknown")
    call_id = payload.get("call_id")
    prefix = "Custom Tool Call" if custom else "Tool Call"
    md.section(f"{prefix} `{name}`")
    md.add("")
    md.add(f"- Call ID: `{call_id}`")

    raw_args = payload.get("input") if custom else payload.get("arguments")
    parsed = parse_json_arg(raw_args)
    if isinstance(parsed, dict):
        command = parsed.get("cmd")
        if command:
            md.add("")
            md.add("Command:")
            md.code_block(str(command), "bash", args)
            details = {key: value for key, value in parsed.items() if key != "cmd"}
            if details:
                md.add("")
                md.add("Arguments:")
                md.code_block(json.dumps(details, indent=2, ensure_ascii=False), "json", args)
        else:
            md.add("")
            md.add("Arguments:")
            md.code_block(json.dumps(parsed, indent=2, ensure_ascii=False), "json", args)
    else:
        lang = "diff" if name == "apply_patch" else "text"
        md.add("")
        md.add("Input:")
        md.code_block(parsed, lang, args)


def render_tool_output(md: Markdown, payload: dict[str, Any], args: argparse.Namespace, *, custom: bool) -> None:
    call_id = payload.get("call_id")
    prefix = "Custom Tool Output" if custom else "Tool Output"
    md.section(f"{prefix} `{call_id}`")
    output = payload.get("output")
    if output is None:
        output = payload.get("result")
    md.code_block(output, "text", args)


def render_rollout_message(
    md: Markdown,
    payload: dict[str, Any],
    args: argparse.Namespace,
    *,
    title: str,
    fenced_message: bool = False,
) -> None:
    text = payload.get("message")
    if text is None:
        text = content_to_text(payload.get("content"))
    md.section(title)
    if fenced_message:
        md.code_block(str(text or ""), "markdown", args)
    else:
        md.text_block(str(text or ""), args)


def render_reasoning(md: Markdown, payload: dict[str, Any], args: argparse.Namespace) -> None:
    md.section("Reasoning Record")
    summary = payload.get("summary") or []
    encrypted = payload.get("encrypted_content") or ""
    if summary:
        md.add("")
        md.add("Summary:")
        md.code_block(json.dumps(summary, indent=2, ensure_ascii=False), "json", args)
    else:
        md.add("")
        md.add("_No plaintext reasoning summary._")
    if encrypted:
        md.add("")
        md.add(f"- Encrypted payload characters: `{len(str(encrypted))}`")


def render_rollout(records: list[dict[str, Any]], source: Path, args: argparse.Namespace) -> str:
    md = Markdown()
    add_summary(md, source, "rollout", records)

    has_agent_events = any(
        record.get("type") == "event_msg"
        and isinstance(record.get("payload"), dict)
        and record["payload"].get("type") == "agent_message"
        for record in records
    )
    has_user_events = any(
        record.get("type") == "event_msg"
        and isinstance(record.get("payload"), dict)
        and record["payload"].get("type") == "user_message"
        for record in records
    )

    for record in records:
        record_type = record.get("type")
        payload = record.get("payload")

        if record_type == "raw_line":
            md.section(f"Raw Log Line {record.get('_lineno')}")
            md.add("")
            md.add(f"- Parse error: `{record.get('error')}`")
            md.code_block(record.get("raw", ""), "text", args)
            continue

        if record_type == "session_meta" and isinstance(payload, dict):
            md.section("Session Metadata")
            rows = [
                ("Session ID", payload.get("id")),
                ("Timestamp", payload.get("timestamp")),
                ("CWD", payload.get("cwd")),
                ("Originator", payload.get("originator")),
                ("CLI version", payload.get("cli_version")),
                ("Source", payload.get("source")),
                ("Model provider", payload.get("model_provider")),
            ]
            md.table(rows)
            if args.include_context and payload.get("base_instructions"):
                md.add("")
                md.add("Base instructions:")
                md.code_block(payload["base_instructions"], "json", args)
            continue

        if record_type == "turn_context" and isinstance(payload, dict):
            if args.include_context:
                md.section("Turn Context")
                md.code_block(json.dumps(payload, indent=2, ensure_ascii=False), "json", args)
            continue

        if record_type == "event_msg" and isinstance(payload, dict):
            event_type = payload.get("type")
            if event_type == "agent_message":
                phase = payload.get("phase")
                title = "Agent Message"
                if phase:
                    title += f" `{phase}`"
                render_rollout_message(md, payload, args, title=title)
            elif event_type == "user_message":
                render_rollout_message(
                    md,
                    payload,
                    args,
                    title="User Message",
                    fenced_message=True,
                )
            elif event_type == "task_started":
                md.section("Task Started")
                md.table(
                    [
                        ("Turn ID", payload.get("turn_id")),
                        ("Started at", payload.get("started_at")),
                        ("Context window", payload.get("model_context_window")),
                        ("Collaboration mode", payload.get("collaboration_mode_kind")),
                    ]
                )
            elif event_type == "task_complete":
                md.section("Task Complete")
                md.table(
                    [
                        ("Turn ID", payload.get("turn_id")),
                        ("Completed at", payload.get("completed_at")),
                        ("Duration ms", payload.get("duration_ms")),
                    ]
                )
                if payload.get("last_agent_message"):
                    md.add("")
                    md.add("Last agent message:")
                    md.text_block(str(payload["last_agent_message"]), args)
            elif event_type == "token_count":
                if args.include_token_counts:
                    md.section("Token Count")
                    md.code_block(json.dumps(payload.get("info"), indent=2, ensure_ascii=False), "json", args)
            elif args.include_context:
                md.section(f"Event `{event_type}`")
                md.code_block(json.dumps(payload, indent=2, ensure_ascii=False), "json", args)
            continue

        if record_type == "response_item" and isinstance(payload, dict):
            payload_type = payload.get("type")
            if payload_type == "function_call":
                render_tool_call(md, payload, args, custom=False)
            elif payload_type == "function_call_output":
                render_tool_output(md, payload, args, custom=False)
            elif payload_type == "custom_tool_call":
                render_tool_call(md, payload, args, custom=True)
            elif payload_type == "custom_tool_call_output":
                render_tool_output(md, payload, args, custom=True)
            elif payload_type == "message":
                role = payload.get("role")
                if args.include_context or (role == "assistant" and not has_agent_events) or (
                    role == "user" and not has_user_events
                ):
                    render_rollout_message(
                        md,
                        payload,
                        args,
                        title=f"Message `{role}`",
                        fenced_message=role != "assistant",
                    )
            elif payload_type == "reasoning":
                if args.include_reasoning:
                    render_reasoning(md, payload, args)
            elif args.include_context:
                md.section(f"Response Item `{payload_type}`")
                md.code_block(json.dumps(payload, indent=2, ensure_ascii=False), "json", args)
            continue

    return md.render()


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    records = load_jsonl(args.input)
    fmt = detect_format(records, args.format)
    if fmt == "exec":
        markdown = render_exec(records, args.input, args)
    else:
        markdown = render_rollout(records, args.input, args)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
