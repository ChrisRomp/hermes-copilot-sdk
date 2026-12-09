"""Canonical chat transcript and conservative session admission."""
import base64
import binascii
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, auto
from hashlib import sha256
import json

from .errors import image_corrupt, image_too_large, invalid
from .redact import redact


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def arguments(value):
    try:
        value = json.loads(value) if isinstance(value, str) else value
        if not isinstance(value, dict):
            raise ValueError
        return json_text(value)
    except (ValueError, TypeError):
        raise invalid("Copilot SDK requires JSON object tool arguments") from None


def text(content, *, trim=True):
    if isinstance(content, str):
        return content.strip() if trim else content
    if isinstance(content, list) and all(isinstance(p, Mapping) and p.get("type") == "text"
                                         and isinstance(p.get("text"), str) for p in content):
        combined = "\n".join(p["text"] for p in content)
        return combined.strip() if trim else combined
    raise invalid("Copilot SDK accepts images only in user and tool messages; other messages must be text")


# Image input (docs/DESIGN.md#image-input). Canonical rows carry digests only;
# the bytes live in a request-scoped media table and are sent as inline blobs.
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_REQUEST_IMAGE_BYTES = 64 * 1024 * 1024
_IMAGE_PARTS = frozenset({"image_url", "input_image"})
_EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/webp": "webp"}


def _sniff(raw):
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def _image_url(part):
    value = part.get("image_url")
    if isinstance(value, Mapping):
        value = value.get("url")
    if not isinstance(value, str) or not value:
        raise invalid(f"Copilot SDK requires a URL in '{redact(part.get('type'), 40)}' message parts")
    return value


def _decode_data_url(url):
    header, sep, data = url[5:].partition(",")
    fields = header.split(";")
    if not sep or "base64" not in (f.strip().lower() for f in fields[1:]):
        raise image_corrupt("only base64 image data URLs are supported")
    # Drop line wrapping first so the pre-check counts only base64 characters,
    # then check the size before decoding so an oversized frame is never built.
    data = "".join(data.split())
    if len(data) // 4 * 3 > MAX_IMAGE_BYTES + 3:
        raise image_too_large(f"Image too large for Copilot SDK: over {MAX_IMAGE_BYTES // (1024 * 1024)} MiB")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise image_corrupt("invalid base64 data") from None
    if not raw:
        raise image_corrupt("empty image data")
    if len(raw) > MAX_IMAGE_BYTES:
        raise image_too_large(f"Image too large for Copilot SDK: over {MAX_IMAGE_BYTES // (1024 * 1024)} MiB")
    declared = fields[0].strip().lower()
    # Trust the bytes over the header; pass other image/* types through
    # (the runtime substitutes a note for formats the model cannot read).
    mime = _sniff(raw) or (declared if declared.startswith("image/") else None)
    if mime is None:
        raise image_corrupt("not an image")
    return mime, raw


def _parts(content, media, *, trim=True):
    """Text and image parts of a user or tool row: (joined text, image digest rows)."""
    texts, images = [], []
    for part in content:
        kind = part.get("type") if isinstance(part, Mapping) else None
        if kind == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
            continue
        if kind not in _IMAGE_PARTS:
            raise invalid(f"Copilot SDK does not support '{redact(kind, 40)}' message parts" if isinstance(kind, str)
                          else "Copilot SDK requires typed message parts")
        url = _image_url(part)
        if url[:5].lower() != "data:":
            # Never fetch: a remote or host-local reference reaches the model as text.
            texts.append(f"[Image URL: {url}]")
            continue
        if media is None:
            raise invalid("Copilot SDK received image input outside a request")
        mime, raw = _decode_data_url(url)
        digest = "sha256:" + sha256(raw).hexdigest()
        if digest not in media:
            total = sum(len(b) for _, b in media.values()) + len(raw)
            if total > MAX_REQUEST_IMAGE_BYTES:
                raise image_too_large("Image too large for Copilot SDK: images total over "
                                      f"{MAX_REQUEST_IMAGE_BYTES // (1024 * 1024)} MiB in one request")
            media[digest] = (mime, raw)
        images.append((digest, mime, len(raw)))
    joined = "\n".join(texts)
    return joined.strip() if trim else joined, tuple(images)


def blobs(images, media):
    """SDK inline blob attachments for a row's image digests."""
    out = []
    for n, (digest, _mime, _size) in enumerate(images, 1):
        if digest not in media:
            raise invalid("Copilot SDK image bytes are missing from this request")
        stored_mime, raw = media[digest]
        out.append({"type": "blob", "data": base64.b64encode(raw).decode("ascii"), "mimeType": stored_mime,
                    "displayName": f"image-{n}.{_EXTENSIONS.get(stored_mime, 'img')}"})
    return out


def binary_results(images, media):
    """binaryResultsForLlm items for a tool row's image digests (live hand-back only)."""
    return [{"type": "image", "data": blob["data"], "mimeType": blob["mimeType"], "description": blob["displayName"]}
            for blob in blobs(images, media)]


def tool_image_note(images):
    """History-import stand-in for tool-result images: SDK history can't carry them."""
    if len(images) == 1:
        (_digest, mime, size), = images
        return f"[Image from this tool result not shown: {mime}, {size} bytes]"
    return f"[{len(images)} images from this tool result not shown]"


def canonical(row, media=None):
    role = row.get("role")
    if role not in {"user", "assistant", "tool", "developer", "system"} or row.get("function_call"):
        raise invalid("Unsupported Copilot SDK message role or function_call")
    content = row.get("content")
    if (role in {"user", "tool"} and isinstance(content, list)
            and not all(isinstance(p, Mapping) and p.get("type") == "text" for p in content)):
        # Text-only rows keep their exact shape; only image rows gain "images".
        # Tool text stays untrimmed, as for string tool content.
        joined, images = _parts(content, media, trim=role != "tool")
        out = {"role": role, "content": joined, **({"images": images} if images else {})}
    else:
        out = {"role": role, "content": text("" if role == "assistant" and content is None else content,
                                               trim=role != "tool")}
    if role == "tool":
        out["tool_call_id"] = identifier(row.get("tool_call_id"))
    if role == "assistant" and row.get("tool_calls"):
        out["tool_calls"] = []
        for call in row["tool_calls"]:
            function = call.get("function") or {}
            if call.get("type", "function") != "function":
                raise invalid("Copilot SDK supports only function tools")
            out["tool_calls"].append({"id": identifier(call.get("id")), "type": "function",
                                      "function": {"name": identifier(function.get("name")),
                                                   "arguments": arguments(function.get("arguments"))}})
    return out


def identifier(value):
    if not isinstance(value, str) or not value:
        raise invalid("Copilot SDK requires a nonempty tool name and ID")
    return value


def tool_reply(content, binary=None):
    # Keep the exact Hermes outbound payload. Only explicit error fields mark
    # a failed tool; e.g. a nonzero command exit code is still a result.
    try:
        obj = json.loads(content)
    except ValueError:
        obj = None
    reply = {"result": content}
    if isinstance(obj, dict) and isinstance(obj.get("error"), str) and obj["error"]:
        reply["error"] = obj["error"]
    if binary:
        reply["binary"] = binary
    return reply


# The text Hermes v0.23.2's send path puts in place of each retired tool image
# (agent/context_compressor.py, evict_stale_outbound_tool_images).
EVICTED_IMAGE = "[screenshot removed to save context]"


def retired(known, row):
    """True when ``row`` is ``known`` after Hermes's send path retired its tool images.

    Hermes evicts older tool-result images from each request copy (persisted
    history keeps them), replacing every image part with ``EVICTED_IMAGE``. The
    SDK session already holds those images, so this isn't a history change.
    Only trailing image parts, the layout of every Hermes image tool, qualify;
    any other replacement text is a new result.
    """
    if (row.get("role") != "tool" or known.get("role") != "tool" or row.get("images") or not known.get("images")
            or row.get("tool_call_id") != known.get("tool_call_id")):
        return False
    text, content = known["content"], row["content"]
    if not content.startswith(text):
        return False
    lines = content[len(text):].split("\n")
    if text:
        if lines[0]:
            return False
        lines = lines[1:]
    return len(lines) == len(known["images"]) and all(line == EVICTED_IMAGE for line in lines)


def same_history(known, incoming):
    return len(known) == len(incoming) and all(a == b or retired(a, b) for a, b in zip(known, incoming))


class Action(Enum):
    APPEND_USER = auto()
    TOOL_RESULTS = auto()
    REBUILD = auto()


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str


def reconcile(state, config, incoming):
    if state is None:
        return Decision(Action.REBUILD, "new_session")
    if state.dirty:
        return Decision(Action.REBUILD, "dirty")
    for key in ("fingerprint", "model", "system", "tools", "effort", "parallel"):
        if getattr(state.config, key) != getattr(config, key):
            return Decision(Action.REBUILD, key + "_changed")
    size = len(state.known)
    if not same_history(state.known, incoming[:size]):
        return Decision(Action.REBUILD, "history_changed")
    tail = incoming[size:]
    if state.pending:
        if (len(tail) == len(state.pending) and all(m["role"] == "tool" for m in tail)
                and {m["tool_call_id"] for m in tail} == state.pending.keys()):
            return Decision(Action.TOOL_RESULTS, "matching_batch")
        return Decision(Action.REBUILD, "pending_batch_mismatch")
    if len(tail) == 1 and tail[0]["role"] == "user":
        return Decision(Action.APPEND_USER, "new_user")
    return Decision(Action.REBUILD, "identical_request" if not tail else "unexpected_suffix")
