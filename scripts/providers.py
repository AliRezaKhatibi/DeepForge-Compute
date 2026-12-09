"""Fixed-endpoint provider probes. Never print raw provider responses."""
import argparse
import json
import os
import re
import time
import uuid
from pathlib import Path

import requests
from smoke import validate

GOOGLE = "https://colaboratory.googleapis.com"
SPEC = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}


class ProviderError(Exception):
    pass


def secret(name):
    value = os.environ.get(name, "").strip()
    if not value or any(c.isspace() for c in value):
        raise ProviderError("Missing or malformed " + name)
    return value


def request(method, url, **kw):
    try:
        r = requests.request(method, url, timeout=kw.pop("timeout", 30),
                             allow_redirects=False, **kw)
        if not 200 <= r.status_code < 300:
            raise ProviderError("HTTP " + str(r.status_code))
        return r.json() if r.content else {}
    except (requests.RequestException, ValueError):
        raise ProviderError("Transport or invalid JSON response") from None


def colab_token():
    keys = ("COLAB_OAUTH_CLIENT_ID", "COLAB_OAUTH_CLIENT_SECRET", "COLAB_REFRESH_TOKEN")
    configured = [bool(os.environ.get(k, "").strip()) for k in keys]
    if any(configured):
        if not all(configured):
            raise ProviderError("Offline OAuth configuration is incomplete")
        data = dict(client_id=secret(keys[0]), client_secret=secret(keys[1]),
                    refresh_token=secret(keys[2]), grant_type="refresh_token")
        token = request("POST", "https://oauth2.googleapis.com/token", data=data).get("access_token")
        if not isinstance(token, str) or not token or any(c.isspace() for c in token):
            raise ProviderError("OAuth refresh returned invalid token")
        return token
    return secret("COLAB_ACCESS_TOKEN")


def colab_probe(token):
    headers = {"Authorization": "Bearer " + token}
    project = os.environ.get("COLAB_QUOTA_PROJECT", "").strip()
    if project:
        if not re.fullmatch(r"[a-z][a-z0-9-]{4,62}", project):
            raise ProviderError("Invalid quota project identifier")
        headers["X-Goog-User-Project"] = project
    sub = request("GET", GOOGLE + "/v1beta/subscription", headers=headers)
    specs = request("GET", GOOGLE + "/v1beta/runtimespecs", headers=headers)
    tier = sub.get("tier")
    if tier not in ("SUBSCRIPTION_TIER_FREE", "SUBSCRIPTION_TIER_PRO", "SUBSCRIPTION_TIER_PRO_PLUS"):
        raise ProviderError("Unexpected subscription tier")
    eligible = any(s.get("key") == SPEC and s.get("eligible") is True
                   for s in specs.get("runtimeSpecs", []))
    print("PASS: Colab API authenticated; T4 eligibility =", eligible, flush=True)
    return headers, tier, eligible


def kaggle_probe():
    token = secret("KAGGLE_API_TOKEN")
    if not token.startswith("KGAT_"):
        raise ProviderError("Expected raw KGAT_ access token")
    info = request("POST", "https://www.kaggle.com/api/v1/oauth2/introspect",
                   json={"token": token})
    if info.get("active") is not True or not (info.get("username") or info.get("user_id")):
        raise ProviderError("Kaggle active account token not confirmed")
    print("PASS: Kaggle authenticated; no GPU allocated", flush=True)


class MCP:
    def __init__(self, headers):
        self.headers = dict(headers, Accept="application/json, text/event-stream")
        self.counter = 0

    def rpc(self, method, params, timeout=30):
        self.counter += 1
        req_id = self.counter
        body = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        try:
            with requests.post(GOOGLE + "/mcp", headers=self.headers, json=body,
                               timeout=(15, timeout), allow_redirects=False, stream=True) as r:
                if r.status_code != 200:
                    raise ProviderError("MCP " + method + " HTTP " + str(r.status_code))
                session = r.headers.get("Mcp-Session-Id")
                if session:
                    self.headers["Mcp-Session-Id"] = session
                if "text/event-stream" not in r.headers.get("Content-Type", ""):
                    msg = r.json()
                else:
                    event = []
                    msg = None
                    for line in r.iter_lines(chunk_size=1, decode_unicode=False):
                        if line.startswith(b"data:"):
                            event.append(line[5:].strip())
                        elif not line and event:
                            item = json.loads(b"\n".join(event))
                            event = []
                            if isinstance(item, dict) and item.get("id") == req_id:
                                msg = item
                                break
                    if msg is None:
                        raise ProviderError("MCP stream ended without terminal response")
        except (requests.RequestException, ValueError, TypeError):
            raise ProviderError("MCP transport or response failure") from None
        if not isinstance(msg, dict) or msg.get("id") != req_id:
            raise ProviderError("MCP response ID mismatch")
        if "error" in msg:
            code = msg["error"].get("code")
            raise ProviderError("MCP RPC error " + str(code if isinstance(code, int) else "unknown"))
        result = msg.get("result")
        if not isinstance(result, dict):
            raise ProviderError("Missing MCP result")
        if result.get("isError"):
            # Only fixed categories are logged, never remote error text.
            raw = json.dumps(result)
            for category in ("DEADLINE_EXCEEDED", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "FAILED_PRECONDITION"):
                if category in raw:
                    raise ProviderError(category)
            raise ProviderError("MCP tool failure")
        return result

    def initialize(self):
        result = self.rpc("initialize", {"protocolVersion": "2025-03-26",
                          "capabilities": {}, "clientInfo": {"name": "deepforge-compute", "version": "0.1.0"}})
        version = result.get("protocolVersion")
        if version not in ("2025-03-26", "2025-06-18", "2025-11-25", "2024-11-05"):
            raise ProviderError("Unsupported MCP version")
        self.headers["MCP-Protocol-Version"] = version
        try:
            r = requests.post(GOOGLE + "/mcp", headers=self.headers,
                              json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                              timeout=20, allow_redirects=False)
            if r.status_code not in (200, 202, 204):
                raise ProviderError("MCP notification HTTP " + str(r.status_code))
        except requests.RequestException:
            raise ProviderError("MCP notification transport failure") from None

    def tool(self, name, args, timeout=240):
        result = self.rpc("tools/call", {"name": name, "arguments": args}, timeout)
        data = result.get("structuredContent", result.get("structured_content"))
        if not isinstance(data, dict):
            for item in result.get("content", []):
                if item.get("type") == "text":
                    try:
                        candidate = json.loads(item["text"])
                    except (ValueError, KeyError, TypeError):
                        continue
                    if isinstance(candidate, dict):
                        data = candidate
                        break
        if not isinstance(data, dict):
            raise ProviderError("Missing structured MCP output")
        return data


def gpu_smoke(token):
    headers, tier, eligible = colab_probe(token)
    if tier != "SUBSCRIPTION_TIER_FREE" or not eligible:
        raise ProviderError("Free-tier T4 not eligible; no allocation")
    info = request("GET", "https://oauth2.googleapis.com/tokeninfo", params={"access_token": token})
    if "https://www.googleapis.com/auth/colaboratory" not in info.get("scope", "").split() or int(info.get("expires_in", 0)) < 1200:
        raise ProviderError("Execution scope or remaining token lifetime insufficient")
    client = MCP(headers)
    client.initialize()
    tools = client.rpc("tools/list", {})
    if not {"create_runtime", "execute_code"} <= {t.get("name") for t in tools.get("tools", [])}:
        raise ProviderError("Required official tools not advertised; no allocation")
    print("PASS: MCP execution tools advertised", flush=True)
    rid = "deepforge-smoke-" + uuid.uuid4().hex
    name = "runtimes/" + rid
    args = {"runtimeId": rid, "requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": SPEC}}
    try:
        for attempt in range(2):
            try:
                runtime = client.tool("create_runtime", args, timeout=240)
                break
            except ProviderError as exc:
                if attempt or str(exc) not in ("DEADLINE_EXCEEDED", "UNAVAILABLE"):
                    raise
                time.sleep(10)
        if runtime.get("name") != name or runtime.get("runtimeSpec") != SPEC:
            raise ProviderError("Runtime response did not match requested T4 identity")
        print("PASS: T4 allocation", flush=True)
        nonce = uuid.uuid4().hex
        source = Path(__file__).with_name("smoke.py").read_text()
        code = ("ns={'__name__':'deepforge_smoke'}\nexec(compile(" + repr(source)
                + ", 'smoke.py', 'exec'),ns)\ne=ns['train']('cuda')\ne['nonce']=" + repr(nonce)
                + "\nprint('DEEPFORGE_RESULT:'+ns['json'].dumps(e))")
        args = {"session": name + "/sessions/smoke", "executionId": str(uuid.uuid4()), "code": code}
        result = client.tool("execute_code", args, timeout=240)
        if result.get("executionError") or result.get("outputTruncated"):
            raise ProviderError("Remote Python execution failed or output truncated")
        rows = [s.split(":", 1)[1] for s in result.get("stdout", "").splitlines() if s.startswith("DEEPFORGE_RESULT:")]
        if len(rows) != 1:
            raise ProviderError("Missing or ambiguous training evidence")
        evidence = json.loads(rows[0])
        if evidence.pop("nonce", None) != nonce or "T4" not in evidence.get("gpu", ""):
            raise ProviderError("Evidence nonce or GPU mismatch")
        validate(evidence, "cuda")
    finally:
        request("DELETE", GOOGLE + "/v1beta/" + name, headers=headers, params={"allowMissing": "true"})
        print("PASS: test runtime release request", flush=True)
    path = Path("results/colab-smoke.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2) + "\n")
    print("PASS: remote CUDA training and evidence retrieval", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["colab-auth", "kaggle-auth", "colab-gpu"])
    a = p.parse_args()
    try:
        if a.mode == "kaggle-auth":
            kaggle_probe()
        elif a.mode == "colab-auth":
            colab_probe(colab_token())
        else:
            gpu_smoke(colab_token())
    except ProviderError as e:
        raise SystemExit("Provider check failed: " + str(e)) from None
    except Exception:
        raise SystemExit("Provider response or evidence validation failed (details withheld)") from None
