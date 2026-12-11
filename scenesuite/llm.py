"""The planner model's caller: one chat completion, with a disk cache, a dollar cap and the call's latency.

Standard library only. The key is read from OPENAI_API_KEY in the environment; it is never printed or written.

    from scenesuite.llm import ask
    reply = ask([{"role": "user", "content": "..."}], cache_dir="cache", ledger="results/ledger.json", cap_dollars=12)
    reply["text"], reply["seconds"], reply["dollars"], reply["cached"]

A call whose (model, effort, messages) was answered before is read from the cache and costs nothing. Before a new
call the ledger is checked, and CapReached is raised once the dollars spent reach the cap.
"""

import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://api.openai.com/v1/chat/completions"
PRICES = {"gpt-6.2-astra": (8.0, 40.0), "gpt-6.2-sol": (2.0, 10.0)}  # dollars per million input / output tokens
_lock = threading.Lock()


class CapReached(RuntimeError):
    """The ledger's dollars reached the cap; no call was made."""


def image_part(path):
    """A PNG or JPEG file as a message content part."""
    kind = "jpeg" if str(path).lower().endswith((".jpg", ".jpeg")) else "png"
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode(Path(path).read_bytes()).decode()},
    }


def _read_ledger(ledger):
    path = Path(ledger)
    return json.loads(path.read_text()) if path.exists() else {"dollars": 0.0, "calls": 0}


def ask(
    messages, *, cache_dir, ledger, cap_dollars, model="gpt-6.2-astra", effort="xhigh", max_tokens=32000, timeout=900
):
    """{"text", "seconds", "dollars", "usage", "cached"} for one chat completion. Raises CapReached before a call that
    would start at or over the cap, and RuntimeError("HTTP <code>: <message>") when the service refuses the request."""
    key = hashlib.sha256(json.dumps([model, effort, messages], sort_keys=True).encode()).hexdigest()
    cache = Path(cache_dir) / f"{key}.json"
    if cache.exists():
        return dict(json.loads(cache.read_text()), cached=True)
    with _lock:
        if _read_ledger(ledger)["dollars"] >= cap_dollars:
            raise CapReached(f"{ledger}: cap of {cap_dollars} dollars reached")
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            **({} if effort == "default" else {"reasoning_effort": effort}),
        }
    ).encode()
    for attempt in range(6):
        request = urllib.request.Request(
            URL,
            data=body,
            headers={
                "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                "Content-Type": "application/json",
                "User-Agent": "python-client",
            },
        )
        began = time.time()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.load(response)
            break
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503) or attempt == 5:
                try:
                    detail = json.load(error).get("error", {}).get("message", "")[:200]
                except Exception:  # noqa: BLE001 - the body is only a courtesy here
                    detail = ""
                raise RuntimeError(f"HTTP {error.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 5:
                raise RuntimeError(f"network: {type(error).__name__}") from None
        time.sleep(min(60, 3 * 2**attempt))
    seconds = round(time.time() - began, 2)
    usage = result.get("usage", {})
    price_in, price_out = PRICES.get(model, PRICES["gpt-6.2-astra"])
    dollars = usage.get("prompt_tokens", 0) * price_in / 1e6 + usage.get("completion_tokens", 0) * price_out / 1e6
    reply = dict(
        text=(result["choices"][0]["message"].get("content") or "").strip(),
        seconds=seconds,
        dollars=round(dollars, 5),
        usage=dict(
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        ),
        model=model,
        effort=effort,
    )
    with _lock:
        spent = _read_ledger(ledger)
        spent["dollars"], spent["calls"] = round(spent["dollars"] + dollars, 5), spent["calls"] + 1
        Path(ledger).parent.mkdir(parents=True, exist_ok=True)
        Path(ledger).write_text(json.dumps(spent) + "\n")
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(reply) + "\n")
    return dict(reply, cached=False)


if __name__ == "__main__":
    out = ask(
        [{"role": "user", "content": "Reply with the single word: ready"}],
        cache_dir="/tmp/sim-probes-selftest-cache",
        ledger="/tmp/sim-probes-selftest-ledger.json",
        cap_dollars=0.5,
    )
    print({k: out[k] for k in ("text", "seconds", "dollars", "cached")})
