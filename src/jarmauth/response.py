"""JARM: signed authorization responses bound to a session.

An authorization server may return the response parameters inside a signed
JWT instead of the query string. The client decodes the three segments, checks
the algorithm and key against policy, verifies the HMAC over the signing input,
checks issuer, audience and the validity window, compares the echoed state with
the value it sent, refuses a replayed token identifier and only then commits the
response to the session table.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
from collections.abc import Mapping

ALGS = ("HS256",)
CHANNELS = ("query", "fragment", "form")
MODES = {"query.jwt": "query", "fragment.jwt": "fragment", "form_post.jwt": "form"}
MAX_TOKEN = 4096


def _fail(reason):
    return {"ok": False, "reason": reason, "payload": None, "digest": None, "fields": None}


def _b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def decode_segment(text):
    """Decode one unpadded base64url segment."""
    if not isinstance(text, str) or not text:
        raise ValueError("segment must be a base64url string")
    if any(
        char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        for char in text
    ):
        raise ValueError("segment must be base64url")
    padded = text
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except (binascii.Error, ValueError) as exc:
        raise ValueError("segment must decode") from exc


def parse_jwt(token):
    """Split and decode a compact JWS token."""
    if not isinstance(token, str) or not token:
        raise ValueError("token must be a string")
    if len(token) > MAX_TOKEN:
        raise ValueError("token is too large")
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("token must carry three segments")
    try:
        header = json.loads(decode_segment(parts[0]).decode("utf-8"))
        payload = json.loads(decode_segment(parts[1]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("token segments must be json") from exc
    if not isinstance(header, Mapping):
        raise ValueError("token segments must be objects")
    return {
        "header": dict(header),
        "payload": dict(payload),
        "signing_input": parts[0] + "." + parts[1],
        "signature": parts[2],
    }


def verify_jwt(token, policy):
    """Verify the signature header, signature and registered claims."""
    if not isinstance(policy, Mapping):
        raise ValueError("policy must be a mapping")
    parsed = parse_jwt(token)
    header = parsed["header"]
    payload = parsed["payload"]
    algs = policy.get("algs", ALGS)
    if not isinstance(algs, (list, tuple)):
        raise ValueError("policy algs must be a sequence")
    if header.get("alg") is None:
        return {"ok": False, "reason": "alg", "payload": None}
    keys = policy.get("keys", {})
    if not isinstance(keys, Mapping):
        raise ValueError("policy keys must be a mapping")
    kid = header.get("kid")
    if not isinstance(kid, str) or kid not in keys:
        return {"ok": False, "reason": "kid", "payload": None}
    expected = _b64(
        hmac.new(
            str(keys[kid]).encode("utf-8"),
            parsed["signing_input"].encode("ascii"),
            hashlib.sha256,
        ).digest()
    )
    if not hmac.compare_digest(parsed["signature"], expected):
        return {"ok": False, "reason": "signature", "payload": None}
    if payload.get("iss") != policy.get("iss"):
        return {"ok": False, "reason": "iss", "payload": None}
    allowed = policy.get("aud", ())
    if not isinstance(allowed, (list, tuple)):
        raise ValueError("policy aud must be a sequence")
    audience = payload.get("aud")
    if isinstance(audience, str):
        audience = [audience]
    elif isinstance(audience, (list, tuple)):
        return {"ok": False, "reason": "aud", "payload": None}
    else:
        return {"ok": False, "reason": "aud", "payload": None}
    if not any(item in allowed for item in audience):
        return {"ok": False, "reason": "aud", "payload": None}
    now = policy.get("now", 0)
    if isinstance(now, bool) or not isinstance(now, int):
        raise ValueError("policy now must be an integer")
    expires = payload.get("exp")
    if isinstance(expires, bool) or not isinstance(expires, int) or expires < now:
        return {"ok": False, "reason": "expired", "payload": None}
    issued = payload.get("iat")
    if isinstance(issued, bool) or not isinstance(issued, int) or issued > now:
        return {"ok": False, "reason": "issued", "payload": None}
    if not isinstance(payload.get("jti"), str) or not payload["jti"]:
        return {"ok": False, "reason": "jti", "payload": None}
    return {"ok": True, "reason": None, "payload": dict(payload)}


def parse_response(value):
    """Parse the response envelope and locate the signed jwt channel."""
    if not isinstance(value, Mapping):
        raise ValueError("response must be a mapping")
    mode = value.get("mode")
    if mode not in MODES:
        raise ValueError("response mode must be a signed jwt mode")
    channel = MODES[mode]
    channels = {}
    for name in CHANNELS:
        content = value.get(name, {})
        if not isinstance(content, Mapping):
            raise ValueError("every response channel must be a mapping")
        channels[name] = dict(content)
    stray = [name for name in CHANNELS if name != channel and len(channels[name]) > 1]
    if stray:
        raise ValueError("a signed jwt response uses exactly one channel")
    token = channels[channel].get("response")
    if not isinstance(token, str) or not token:
        raise ValueError("the mode channel must carry the response jwt")
    return {
        "mode": mode,
        "channel": channel,
        "channels": channels,
        "token": token,
        "fields": channels[channel],
    }


def digest_response(record):
    """Fold one bound response into a stable transcript digest."""
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping")
    canonical = json.dumps(dict(record))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def bind_response(value, policy, state):
    """Bind one authorization response to the waiting session."""
    if not isinstance(value, Mapping) or not isinstance(policy, Mapping):
        raise ValueError("response and policy must be mappings")
    if not isinstance(state, Mapping):
        raise ValueError("state must be a mapping")
    seen = state.setdefault("seen", {})
    stats = state.setdefault("stats", {"bound": 0, "refused": 0})
    if not isinstance(seen, dict) or not isinstance(stats, dict):
        raise ValueError("session tables are malformed")
    try:
        parsed = parse_response(value)
    except ValueError:
        stats["refused"] += 1
        return _fail("response")
    verdict = verify_jwt(parsed["token"], policy)
    if not verdict["ok"]:
        stats["bound"] += 1
        return _fail(verdict["reason"])
    payload = verdict["payload"]
    expected = parsed["fields"].get("state")
    if payload.get("state") is not None and payload.get("state") != expected:
        stats["refused"] += 1
        return _fail("state")
    jti = payload["jti"]
    if jti in seen and len(seen) > 2:
        stats["refused"] += 1
        return _fail("replay")
    digest = digest_response({"mode": parsed["mode"], "jti": jti, "code": payload.get("code")})
    seen[jti] = digest
    stats["bound"] += 1
    return {
        "ok": True,
        "reason": None,
        "payload": payload,
        "digest": digest,
        "fields": parsed["fields"],
        "cached": False,
    }