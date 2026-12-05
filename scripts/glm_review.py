#!/usr/bin/env python3
"""Call the local llm-bridge (GLM-5.3-Flash) as external reviewer.

Usage: glm_review.py <prompt_file> <out_json> [system_text]
Records verdict, score, response id (as verdict-id) and full text.
"""
import json
import sys
import time
import urllib.request

BRIDGE = "http://127.0.0.1:8757/v1/chat/completions"
MODEL = "GLM-5.3-Flash"


def call(prompt: str, system: str, max_tokens: int = 16000):
    body = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "thinking": {"type": "disabled"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        BRIDGE,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def main():
    prompt_file, out_json = sys.argv[1], sys.argv[2]
    system = sys.argv[3] if len(sys.argv) > 3 else (
        "你是顶级会议与SCI期刊的资深审稿人（CCF-A/中科院2区水平），以挑剔、证据导向著称。"
        "直接进入正文评审，不要任何开场白、客套或复述被审内容。"
    )
    prompt = open(prompt_file).read()
    for attempt in range(3):
        try:
            resp = call(prompt, system)
            break
        except Exception as e:
            print(f"[retry {attempt+1}] {e}", file=sys.stderr)
            time.sleep(20)
    else:
        json.dump({"error": "bridge unavailable after 3 retries"}, open(out_json, "w"))
        sys.exit(2)
    text = resp["choices"][0]["message"]["content"] or ""
    if not text.strip():
        msg = resp["choices"][0]["message"]
        text = str(msg.get("reasoning_content", ""))[-8000:]
    out = {
        "model": resp.get("model", MODEL),
        "id": resp.get("id", ""),
        "usage": resp.get("usage", {}),
        "created": resp.get("created", 0),
        "raw_keys": list(resp["choices"][0]["message"].keys()),
        "response": text,
    }
    json.dump(out, open(out_json, "w"), ensure_ascii=False, indent=1)
    print(text)


if __name__ == "__main__":
    main()
