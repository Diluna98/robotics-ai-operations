"""Authenticated local HTTP client for the independent research-assistant GPU agent.

This service is advisory. No operator credentials or execution endpoints are
passed to the GPU agent, which sees only a sanitized incident evidence subset.
"""
from __future__ import annotations

import json
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


class BridgeError(ValueError):
    pass


def infer_gpu_agent_bridge(payload: dict, *, url: str, model: str, token: str,
                            timeout: float = 120.0, path: str = "/v1/investigate") -> dict:
    if path not in {"/v1/investigate", "/v2/investigate", "/v3/investigate", "/v4/investigate"}:
        raise BridgeError("Unsupported bridge endpoint")
    try:
        parsed=urlparse(url)
        port=parsed.port
    except ValueError as exc:
        raise BridgeError("Invalid GPU agent bridge URL") from exc
    if (parsed.scheme != "http" or parsed.hostname not in
        {"127.0.0.1", "localhost", "host.docker.internal"}
        or parsed.username or parsed.password or parsed.path not in {"", "/"}
        or parsed.query or parsed.fragment or port is None):
        raise BridgeError("GPU agent bridge must be a configured local HTTP endpoint")
    if not isinstance(token,str) or len(token)<24 or any(c in token for c in "\r\n"):
        raise BridgeError("GPU agent bridge requires a separate strong shared token")
    if not isinstance(model,str) or len(model)>80:
        raise BridgeError("Invalid local GPU agent model")
    body=json.dumps({"model":model,"incident":payload},separators=(",",":")).encode("utf-8")
    if len(body)>8192:
        raise BridgeError("Incident evidence too large")
    request=Request(url.rstrip("/")+path,data=body,headers={
        "Content-Type":"application/json","X-Agent-Bridge-Key":token},method="POST")
    try:
        with urlopen(request,timeout=timeout) as response:
            raw=response.read(16385)
    except (HTTPError,URLError,TimeoutError,OSError) as exc:
        raise BridgeError("GPU agent bridge unavailable or rejected the request") from exc
    if len(raw)>16384:
        raise BridgeError("GPU agent response too large")
    try:
        output=json.loads(raw)
    except (ValueError,TypeError) as exc:
        raise BridgeError("GPU agent returned invalid JSON") from exc
    if not isinstance(output,dict):
        raise BridgeError("GPU agent response must be an object")
    return output
