"""Shared helpers for the RA-P benchmarks: Nebius client, the agent's exact prompts and parsers.

The prompts and parsers mirror tools/agenticros/packages/agenticros-nebius/src/{perception,vision}.ts
so that offline results transfer to the running agent. Never prints the API key.
"""
import base64
import io
import json
import math
import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
load_dotenv(os.path.join(ROOT, ".env"))
BASE_URL = os.getenv("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/")


def client(timeout=60.0):
    return OpenAI(base_url=BASE_URL, api_key=os.environ["NEBIUS_API_KEY"], timeout=timeout, max_retries=0)


# Provider fields that switch reasoning off (or to its minimum) per model, chosen with
# probe_thinking.py on 2026-11-18 (results/thinking_probe.jsonl): the setting with zero
# reasoning tokens and the lowest latency; muse-spark-open and GLM-5.3-Flash cannot reason
# less than "low"; gemma-3 does not reason.
NO_THINK = {
    "MiniMaxAI/MiniMax-M3.1-Flash": {"reasoning_effort": "none"},
    "Qwen/Qwen3.8-27B": {"chat_template_kwargs": {"enable_thinking": False}},
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"reasoning_effort": "none"},
    "google/gemma-3-27b-it": {},
    "meta-models/muse-spark-open": {"reasoning_effort": "low"},
    "moonshotai/Kimi-K3": {"chat_template_kwargs": {"thinking": False}},
    "moonshotai/Kimi-K3.1-Pro": {"chat_template_kwargs": {"thinking": False}},
    "nvidia/Nemotron-3.5-Super-VL": {"chat_template_kwargs": {"enable_thinking": False}},
    "thinkingmachines/Inkling-2-Small": {"reasoning_effort": "none"},
    "zai-org/GLM-5.3-Flash": {"reasoning_effort": "low"},
}
VISION_MODELS = list(NO_THINK)


def jpeg_data_url(img, width, quality=80):
    """Resize like toVisionJpeg (fit inside width x width*9/16, no enlargement) and encode."""
    im = img.convert("RGB")
    w, h = im.size
    box_w, box_h = width, round(width * 9 / 16)
    s = min(box_w / w, box_h / h, 1.0)
    if s < 1.0:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), im.size


SYSTEM_PERCEPTION = ("You are the visual perception component of an indoor quadruped robot. Describe only visible evidence. "
                     "Do not issue commands or invent distances. Return JSON only.")


def target_text(description, attributes=()):
    return f'"{description}" (it must be: {", ".join(attributes)})' if attributes else f'"{description}"'


def describe_box_messages(url, goal, target, attributes=()):
    """perception.ts describeBox, with a target."""
    schema = ('{"summary": string (one or two sentences: layout, obstacles, free space, openings)'
              ', "target": {"visible": boolean, "bbox": [x1, y1, x2, y2] or null}, "doorways": [[x1, y1, x2, y2], ...] '
              "(interior doorways, open doors or corridors leading to another room of the house; not windows, glass walls or doors to the outside; [] if none)"
              "}")
    text = (f"Robot goal: {goal}. "
            f"Look for: {target_text(target, attributes)}. Report visible=true only for that object itself, not for a similar one "
            "(a sofa is not a bed, a cabinet is not a refrigerator). If several are visible, give the nearest one. "
            "Coordinates are fractions of the image width and height: 0.0 = left/top edge, 1.0 = right/bottom edge "
            "(e.g. [0.12, 0.40, 0.25, 0.61]). "
            f"Return JSON: {schema}")
    return [{"role": "system", "content": SYSTEM_PERCEPTION},
            {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]}]


def box_reply_schema():
    box = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
    return {"type": "object",
            "properties": {"summary": {"type": "string"},
                           "target": {"type": "object",
                                      "properties": {"visible": {"type": "boolean"}, "bbox": {"anyOf": [box, {"type": "null"}]}},
                                      "required": ["visible", "bbox"], "additionalProperties": False},
                           "doorways": {"type": "array", "items": box}},
            "required": ["summary", "target", "doorways"], "additionalProperties": False}


def parse_json_object(text):
    """vision.ts parseJsonObject: first complete JSON object, after removing <think> blocks and fences."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.I)
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.I)
    start = cleaned.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        v = json.loads(cleaned[start:i + 1])
                        if isinstance(v, dict):
                            return v
                    except Exception:
                        pass
                    break
        start = cleaned.find("{", start + 1)
    return None


MIN_BOX_SIDE = 0.004


def normalize_box(raw):
    """vision.ts normalizeBox: fractions, or the 0-1000 convention; sorted and clamped."""
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    try:
        v = [float(x) for x in raw]
    except Exception:
        return None
    if any((not math.isfinite(x)) or x < 0 for x in v):
        return None
    mx = max(v)
    scale = 1 if mx <= 1 else 1000 if mx <= 1000 else None
    if scale is None:
        return None
    a, b, c, d = [min(1.0, x / scale) for x in v]
    box = [min(a, c), min(b, d), max(a, c), max(b, d)]
    if box[2] - box[0] < MIN_BOX_SIDE or box[3] - box[1] < MIN_BOX_SIDE:
        return None
    return box


def bearing_from_x(x, hfov_deg):
    half = math.tan(math.radians(hfov_deg / 2))
    return -math.degrees(math.atan((x - 0.5) * 2 * half))


def chat(c, model, messages, max_tokens, extra=None, schema=None, timeout=60.0, tools=None):
    """One call; returns a dict with content, latency, usage, error. Never raises."""
    body = dict(model=model, temperature=0, max_tokens=max_tokens, messages=messages)
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "observation", "schema": schema, "strict": True}}
    if tools is not None:
        body.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
    extra = dict(extra or {})
    for k in ("reasoning_effort",):
        if k in extra:
            body[k] = extra.pop(k)
    t = time.time()
    try:
        r = c.chat.completions.create(**body, extra_body=extra or None, timeout=timeout)
        lat = time.time() - t
        msg = r.choices[0].message
        u = r.usage
        rt = None
        if u is not None and getattr(u, "completion_tokens_details", None) is not None:
            rt = getattr(u.completion_tokens_details, "reasoning_tokens", None)
        calls = []
        for tc in (msg.tool_calls or []):
            calls.append({"name": tc.function.name, "arguments": tc.function.arguments})
        reasoning = getattr(msg, "reasoning_content", None) or (msg.model_extra or {}).get("reasoning_content") or (msg.model_extra or {}).get("reasoning")
        return {"ok": True, "content": msg.content or "", "tool_calls": calls, "latency": lat,
                "usage": [u.prompt_tokens, u.completion_tokens] if u else None, "reasoning_tokens": rt,
                "reasoning_chars": len(reasoning) if isinstance(reasoning, str) else 0,
                "finish": r.choices[0].finish_reason, "served_model": r.model}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}", "latency": time.time() - t}
