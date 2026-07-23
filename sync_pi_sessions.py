import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.entities import SpanType

SESSION_DIR = Path(os.getenv("PI_SESSION_DIR", "/pi-sessions"))
STATE_FILE = Path(os.getenv("STATE_FILE", "/state/synced.json"))
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "30"))
STABLE_SECONDS = int(os.getenv("STABLE_SECONDS", "60"))
CONTENT_LIMIT = int(os.getenv("CONTENT_LIMIT", "20000"))
SYNC_SCHEMA_VERSION = "pi-jsonl-conversation-v4"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://host.docker.internal:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "pi-coding-agent")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)


SPAN_TYPES = {
    "agent": getattr(SpanType, "AGENT", "AGENT"),
    "chain": getattr(SpanType, "CHAIN", "CHAIN"),
    "llm": getattr(SpanType, "LLM", "LLM"),
    "chat_model": getattr(SpanType, "CHAT_MODEL", getattr(SpanType, "LLM", "LLM")),
    "tool": getattr(SpanType, "TOOL", "TOOL"),
    "parser": getattr(SpanType, "PARSER", "PARSER"),
}


def truncate(value, limit=CONTENT_LIMIT):
    if value is None:
        return None
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…[truncated]"
    if isinstance(value, list):
        return [truncate(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: truncate(v, limit) for k, v in value.items()}
    return value


def compact(obj, limit=8000):
    try:
        s = json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        s = str(obj)
    return s[:limit]


def parse_timestamp(value):
    if not value:
        return None
    try:
        if isinstance(value, (int, float)):
            return float(value)
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def timestamp_of_message(item):
    ev = item.get("event", {})
    raw = ev.get("message", {})
    return parse_timestamp(raw.get("timestamp") or ev.get("timestamp"))


def duration_ms(start, end):
    if start is None or end is None:
        return None
    return max(0, round((end - start) * 1000, 3))


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_fingerprint(path):
    stat = path.stat()
    return {
        "size": stat.st_size,
        "mtime": stat.st_mtime,
    }


def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            return {}
    return {}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(STATE_FILE)


def should_sync(path, state):
    key = str(path.relative_to(SESSION_DIR))
    current = file_fingerprint(path)
    saved = state.get(key)

    if not saved:
        digest = file_hash(path)
        return True, key, current, digest

    if saved.get("schema_version") != SYNC_SCHEMA_VERSION:
        digest = file_hash(path)
        return True, key, current, digest

    if saved.get("size") == current["size"] and saved.get("mtime") == current["mtime"]:
        return False, key, current, saved.get("hash")

    digest = file_hash(path)

    if saved.get("hash") == digest:
        state[key] = {
            **saved,
            **current,
            "hash": digest,
            "last_checked_at": time.time(),
            "schema_version": SYNC_SCHEMA_VERSION,
        }
        return False, key, current, digest

    return True, key, current, digest


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                ev["_line_no"] = line_no
                yield ev
            except Exception:
                continue


def content_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return compact(content)

    parts = []
    for item in content:
        if not isinstance(item, dict):
            parts.append(str(item))
            continue
        if item.get("type") == "text" and item.get("text") is not None:
            parts.append(item["text"])
        elif item.get("type") == "thinking" and item.get("thinking"):
            parts.append(item["thinking"])
        elif item.get("type") == "toolCall":
            parts.append(f"tool_call:{item.get('name')}({compact(item.get('arguments', {}), 2000)})")
        elif item.get("text") is not None:
            parts.append(item["text"])
        else:
            parts.append(compact(item, 2000))
    return "\n".join(p for p in parts if p)


def extract_tool_calls(content):
    if not isinstance(content, list):
        return []
    calls = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "toolCall":
            calls.append({
                "id": item.get("id"),
                "type": "function",
                "function": {
                    "name": item.get("name"),
                    "arguments": item.get("arguments", {}),
                },
            })
    return calls


def normalize_message(ev):
    msg = ev.get("message", {})
    role = msg.get("role", "unknown")
    content = msg.get("content")
    text = content_text(content)

    if role == "toolResult":
        normalized = {
            "role": "tool",
            "tool_call_id": msg.get("toolCallId"),
            "name": msg.get("toolName"),
            "content": text,
            "raw_content": truncate(content),
            "is_error": bool(msg.get("isError", False)),
        }
    else:
        normalized = {"role": role, "content": text, "raw_content": truncate(content)}
        tool_calls = extract_tool_calls(content)
        if tool_calls:
            normalized["tool_calls"] = tool_calls

    normalized["pi"] = {
        "event_id": ev.get("id"),
        "parent_id": ev.get("parentId"),
        "timestamp": msg.get("timestamp") or ev.get("timestamp"),
        "line_no": ev.get("_line_no"),
    }
    return truncate(normalized)


def parse_session(path):
    session = {}
    messages = []
    events = []

    for ev in iter_jsonl(path):
        typ = ev.get("type")
        events.append(ev)
        if typ == "session":
            session = ev
        elif typ in ("message", "message_end"):
            messages.append({"event": ev, "message": normalize_message(ev)})

    return session, messages, events


def set_common_message_attributes(span, ev, msg):
    raw = ev.get("message", {})
    span.set_attribute("pi.event_type", ev.get("type"))
    span.set_attribute("pi.event_id", ev.get("id"))
    span.set_attribute("pi.parent_id", ev.get("parentId"))
    span.set_attribute("pi.line_no", ev.get("_line_no"))
    span.set_attribute("message.role", raw.get("role"))
    span.set_attribute("message.timestamp", raw.get("timestamp") or ev.get("timestamp"))

    for k in ["api", "provider", "model", "stopReason", "responseId"]:
        if raw.get(k) is not None:
            span.set_attribute(k, raw.get(k))

    if raw.get("provider") is not None:
        span.set_attribute("llm.provider", raw.get("provider"))
    if raw.get("model") is not None:
        span.set_attribute("llm.model", raw.get("model"))
    if raw.get("stopReason") is not None:
        span.set_attribute("llm.stop_reason", raw.get("stopReason"))
    if raw.get("api") is not None:
        span.set_attribute("llm.api", raw.get("api"))
    span.set_attribute("error", bool(raw.get("isError", False)))

    usage = raw.get("usage")
    if usage:
        span.set_attribute("usage", compact(usage))
        if usage.get("totalTokens") is not None:
            span.set_attribute("total_tokens", usage["totalTokens"])
            span.set_attribute("llm.token_count.total", usage["totalTokens"])
        if usage.get("inputTokens") is not None:
            span.set_attribute("llm.token_count.prompt", usage["inputTokens"])
        if usage.get("outputTokens") is not None:
            span.set_attribute("llm.token_count.completion", usage["outputTokens"])
        if usage.get("cost") is not None:
            span.set_attribute("cost", compact(usage["cost"]))
            span.set_attribute("llm.cost", compact(usage["cost"]))


def log_tool_call_span(tool_call, tool_result=None):
    fn = tool_call.get("function", {})
    name = fn.get("name") or "unknown"
    with mlflow.start_span(f"tool_call:{name}", span_type=SPAN_TYPES["tool"]) as span:
        span.set_inputs(truncate(fn.get("arguments", {})))
        if tool_result:
            span.set_outputs(truncate(tool_result.get("content")))
            span.set_attribute("tool.is_error", bool(tool_result.get("is_error")))
        span.set_attribute("tool.name", name)
        span.set_attribute("tool.call_id", tool_call.get("id"))


def log_message_span(item, tool_results_by_id, prior_messages=None, previous_item=None):
    prior_messages = prior_messages or []
    ev = item["event"]
    msg = item["message"]
    role = msg.get("role")
    raw = ev.get("message", {})

    if role == "assistant":
        span_type = SPAN_TYPES["chat_model"]
        span_name = f"llm_call:{raw.get('model') or 'unknown'}"
    elif role == "tool":
        span_type = SPAN_TYPES["tool"]
        span_name = f"tool_result:{msg.get('name') or 'unknown'}"
    else:
        span_type = SPAN_TYPES["chain"]
        span_name = f"message:{role}"

    with mlflow.start_span(span_name, span_type=span_type) as span:
        set_common_message_attributes(span, ev, msg)
        latency = duration_ms(timestamp_of_message(previous_item), timestamp_of_message(item)) if previous_item else None
        if latency is not None:
            span.set_attribute("latency_ms", latency)
            span.set_attribute("duration_ms", latency)
            if role == "assistant":
                span.set_attribute("llm.latency_ms", latency)

        if role == "assistant":
            llm_input = {"messages": prior_messages}
            llm_output = {
                "message": msg,
                "content": msg.get("content"),
                "tool_calls": msg.get("tool_calls", []),
                "stop_reason": raw.get("stopReason"),
                "usage": raw.get("usage"),
                "response_id": raw.get("responseId"),
                "model": raw.get("model"),
                "provider": raw.get("provider"),
                "api": raw.get("api"),
                "error": bool(raw.get("isError", False)),
            }
            span.set_inputs(truncate(llm_input))
            span.set_outputs(truncate(llm_output))
            span.set_attribute("llm.input_messages", compact(truncate(prior_messages), 16000))
            span.set_attribute("llm.output_message", compact(truncate(msg), 16000))
            span.set_attribute("llm.tool_calls", len(msg.get("tool_calls", [])))
        else:
            span.set_inputs(truncate({"message": msg}))
            span.set_outputs(truncate(msg.get("content")))

        if role == "tool":
            span.set_attribute("tool.name", msg.get("name"))
            span.set_attribute("tool.call_id", msg.get("tool_call_id"))
            span.set_attribute("tool.is_error", bool(raw.get("isError", False)))

        for tool_call in msg.get("tool_calls", []):
            tool_result = tool_results_by_id.get(tool_call.get("id"))
            log_tool_call_span(tool_call, tool_result)


def split_turns(message_items):
    turns = []
    current = []
    for item in message_items:
        if item["message"].get("role") == "user" and current:
            turns.append(current)
            current = []
        current.append(item)
    if current:
        turns.append(current)
    return turns


def session_group_id(session, rel):
    return session.get("id") or Path(rel).stem


def update_trace_session(session_id, tags=None):
    try:
        mlflow.update_current_trace(session_id=session_id, tags=tags or {})
    except TypeError:
        metadata = {"mlflow.trace.session": session_id}
        if tags:
            metadata.update(tags)
        try:
            mlflow.update_current_trace(metadata=metadata)
        except TypeError:
            mlflow.update_current_trace(tags={"session_id": session_id, **(tags or {})})


def log_session_event_spans(events):
    for ev in events:
        if ev.get("type") in ("message", "message_end", "session"):
            continue
        with mlflow.start_span(f"event:{ev.get('type')}", span_type=SPAN_TYPES["parser"]) as span:
            span.set_inputs(truncate(ev))
            span.set_outputs(truncate(ev))
            span.set_attribute("pi.event_type", ev.get("type"))
            span.set_attribute("pi.event_id", ev.get("id"))
            span.set_attribute("pi.parent_id", ev.get("parentId"))
            span.set_attribute("pi.line_no", ev.get("_line_no"))
            if ev.get("type") == "model_change":
                span.set_attribute("model", ev.get("modelId"))
                span.set_attribute("provider", ev.get("provider"))


def sync_file(path):
    rel = str(path.relative_to(SESSION_DIR))
    session, message_items, events = parse_session(path)
    conversation = [item["message"] for item in message_items]
    sid = session_group_id(session, rel)
    turns = split_turns(message_items)
    llm_models = sorted({item["event"].get("message", {}).get("model") for item in message_items if item["event"].get("message", {}).get("model")})
    llm_providers = sorted({item["event"].get("message", {}).get("provider") for item in message_items if item["event"].get("message", {}).get("provider")})
    tool_results_by_id = {}

    for item in message_items:
        raw = item["event"].get("message", {})
        msg = item["message"]
        if msg.get("role") == "tool" and msg.get("tool_call_id"):
            tool_results_by_id[msg["tool_call_id"]] = {
                **msg,
                "is_error": raw.get("isError", False),
            }

    seen_messages = []
    previous_item = None

    for idx, turn in enumerate(turns, 1):
        turn_messages = [item["message"] for item in turn]
        history_before_turn = list(seen_messages)
        conversation_so_far = history_before_turn + turn_messages
        user_in_turn = next((m for m in turn_messages if m.get("role") == "user"), None)
        assistant_in_turn = [m for m in turn_messages if m.get("role") == "assistant"]
        final_assistant = assistant_in_turn[-1] if assistant_in_turn else (turn_messages[-1] if turn_messages else None)
        turn_start = timestamp_of_message(turn[0]) if turn else None
        turn_end = timestamp_of_message(turn[-1]) if turn else None
        turn_latency = duration_ms(turn_start, turn_end)

        with mlflow.start_span("pi-session-turn", span_type=SPAN_TYPES["agent"]) as root:
            update_trace_session(
                sid,
                tags={
                    "pi.session_id": sid,
                    "pi.session_file": rel,
                    "pi.turn_index": str(idx),
                    "pi.cwd": session.get("cwd") or "",
                },
            )
            root.set_inputs(truncate({
                "session_id": sid,
                "turn_index": idx,
                "history": history_before_turn,
                "user_message": user_in_turn,
                "messages": conversation_so_far,
            }))
            root.set_outputs(truncate({
                "assistant_message": final_assistant,
                "turn_messages": turn_messages,
                "conversation": conversation_so_far,
            }))
            root.set_attribute("mlflow.trace.session", sid)
            root.set_attribute("pi.session_id", sid)
            root.set_attribute("pi.original_session_id", session.get("id"))
            root.set_attribute("pi.session_file", rel)
            root.set_attribute("pi.cwd", session.get("cwd"))
            root.set_attribute("pi.version", session.get("version"))
            root.set_attribute("pi.timestamp", session.get("timestamp"))
            root.set_attribute("pi.turn_index", idx)
            root.set_attribute("pi.turns_total", len(turns))
            root.set_attribute("pi.events", len(events))
            root.set_attribute("pi.messages_total", len(message_items))
            root.set_attribute("turn.messages", len(turn))
            root.set_attribute("turn.history_messages", len(history_before_turn))
            root.set_attribute("turn.conversation_messages", len(conversation_so_far))
            root.set_attribute("pi.tool_calls", sum(len(m.get("tool_calls", [])) for m in turn_messages))
            root.set_attribute("llm.models", compact(llm_models))
            root.set_attribute("llm.providers", compact(llm_providers))
            root.set_attribute("errors", sum(1 for m in turn_messages if m.get("is_error")))
            root.set_attribute("tool.errors", sum(1 for m in turn_messages if m.get("role") == "tool" and m.get("is_error")))
            if turn_latency is not None:
                root.set_attribute("latency_ms", turn_latency)
                root.set_attribute("duration_ms", turn_latency)

            with mlflow.start_span(f"turn:{idx}", span_type=SPAN_TYPES["chain"]) as turn_span:
                turn_span.set_inputs(truncate({"history": history_before_turn, "messages": turn_messages}))
                turn_span.set_outputs(truncate(final_assistant))
                turn_span.set_attribute("mlflow.trace.session", sid)
                turn_span.set_attribute("turn.index", idx)
                turn_span.set_attribute("turn.messages", len(turn))
                if turn_latency is not None:
                    turn_span.set_attribute("latency_ms", turn_latency)
                    turn_span.set_attribute("duration_ms", turn_latency)

                for item in turn:
                    log_message_span(item, tool_results_by_id, seen_messages, previous_item)
                    seen_messages.append(item["message"])
                    previous_item = item

            if idx == 1:
                log_session_event_spans(events)


def main():
    print(f"Watching {SESSION_DIR}", flush=True)
    print(f"MLflow: {MLFLOW_TRACKING_URI}", flush=True)
    print(f"Experiment: {MLFLOW_EXPERIMENT}", flush=True)

    while True:
        state = load_state()
        changed = False
        now = time.time()

        for path in SESSION_DIR.rglob("*.jsonl"):
            try:
                stat = path.stat()

                if now - stat.st_mtime < STABLE_SECONDS:
                    continue

                do_sync, key, fp, digest = should_sync(path, state)

                if not do_sync:
                    continue

                print(f"Syncing changed session: {key}", flush=True)
                sync_file(path)

                state[key] = {
                    **fp,
                    "hash": digest,
                    "last_synced_at": time.time(),
                    "status": "synced",
                    "schema_version": SYNC_SCHEMA_VERSION,
                }
                changed = True

            except Exception as e:
                print(f"Failed {path}: {e}", flush=True)
                try:
                    key = str(path.relative_to(SESSION_DIR))
                    state[key] = {
                        **file_fingerprint(path),
                        "last_error_at": time.time(),
                        "status": "failed",
                        "error": str(e),
                        "schema_version": SYNC_SCHEMA_VERSION,
                    }
                    changed = True
                except Exception:
                    pass

        if changed:
            save_state(state)

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
