"""One paid OpenAI chat call with a shared spend ledger and a hard cap per budget line. Standard library only.

The ledger is a JSON file outside the repo: {"<budget>": dollars}. Every call adds its cost by reported token
usage; a call is refused once its budget line has reached its cap. The key is read from OPENAI_API_KEY.
"""
import fcntl
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://api.openai.com/v1/chat/completions"
LEDGER = Path.home() / "Documents" / "Halo-Competition" / "broad_v10" / "ledger.json"
USD_PER_M = {"gpt-6.2-sol": (2.0, 10.0), "gpt-6.2-astra": (8.0, 40.0)}          # input, output; cached input is a tenth of the input price


class OverCap(RuntimeError):
    """The budget line has reached its cap; nothing was sent."""


def spent(budget):
    return json.loads(LEDGER.read_text()).get(budget, 0.0) if LEDGER.exists() else 0.0


def _add(budget, dollars):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        text = f.read()
        ledger = json.loads(text) if text.strip() else {}
        ledger[budget] = round(ledger.get(budget, 0.0) + dollars, 6)
        f.seek(0)
        f.truncate()
        f.write(json.dumps(ledger, indent=1))


def chat(model, content, budget, cap, max_tokens=4000, effort=None, as_json=True):
    """(text, dollars) of one answer. Raises OverCap before sending when the budget line is at its cap, RuntimeError
    when the API keeps failing."""
    if spent(budget) >= cap:
        raise OverCap(f"{budget}: {spent(budget):.2f} of {cap} dollars spent")
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_completion_tokens": max_tokens}
    if effort:
        body["reasoning_effort"] = effort
    if as_json:
        body["response_format"] = {"type": "json_object"}
    data = json.dumps(body).encode()
    for attempt in range(8):
        request = urllib.request.Request(URL, data=data, headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                result = json.load(response)
            usage = result["usage"]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            price_in, price_out = USD_PER_M[model]
            dollars = ((usage["prompt_tokens"] - cached) * price_in + cached * price_in / 10 + usage["completion_tokens"] * price_out) / 1e6
            _add(budget, dollars)
            return (result["choices"][0]["message"].get("content") or "").strip(), dollars
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503) or attempt == 7:
                raise RuntimeError(f"OpenAI returned {error.code}: {error.read().decode()[:300]}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 7:
                raise RuntimeError(f"OpenAI unreachable: {error}") from error
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError("unreachable")
