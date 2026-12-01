"""JARM: signed authorization responses bound to a session.

An authorization server may return the response parameters inside a signed
JWT instead of the query string.  The client:

1. parses the response envelope and locates the single carrier channel
   (query / fragment / form post) declared by the ``mode``;
2. decodes the compact three-segment token (unpadded base64url with the
   missing padding restored) and verifies the pinned algorithm, registered
   key id and HMAC-SHA256 signature;
3. checks issuer, audience (string or array), the closed validity window
   (the expiry instant itself is already invalid), issued-at and token id;
4. compares the echoed ``state`` claim verbatim with the state carried by
   the response channel;
5. refuses a token id already present in the dedup table (replay);
6. only then records ``jti`` and the three-field compact-JSON digest and
   increments the binding counter.

Every rejected request increments only the refusal counter; it never writes
the dedup table and never increments the binding counter.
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
#: Signature mode -> the unique channel that carries the response token.
MODES = {
    "query.jwt": "query",
    "fragment.jwt": "fragment",
    "form_post.jwt": "form",
}
MAX_TOKEN = 4096
B64URL_ALPHABET = set(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
)


def _fail(reason):
    """Top-level binding failure shape (no partial result is published)."""
    return {"ok": False, "reason": reason, "payload": None, "digest": None, "fields": None}


def _verdict_fail(reason):
    return {"ok": False, "reason": reason, "payload": None}


def _b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def decode_segment(text):
    """Decode one unpadded base64url segment.

    Segment characters are restricted to the base64url alphabet.  When the
    length is not a multiple of four the missing ``=`` padding is added
    before decoding, as required by the compact token format.
    """
    if not isinstance(text, str) or not text:
        raise ValueError("segment must be a non-empty base64url string")
    if any(char not in B64URL_ALPHABET for char in text):
        raise ValueError("segment must use only the base64url alphabet")
    padded = text + "=" * ((4 - len(text) % 4) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except (binascii.Error, ValueError) as exc:
        raise ValueError("segment must decode as base64url") from exc


def parse_jwt(token):
    """Split and decode a compact JWS token.

    The token must be at most :data:`MAX_TOKEN` characters, carry exactly
    three dot-separated segments, and its header and payload must each decode
    (with padding restored) to a JSON object.  Format violations raise
    :class:`ValueError`; semantic verification lives in :func:`verify_jwt`.
    """
    if not isinstance(token, str) or not token:
        raise ValueError("token must be a non-empty string")
    if len(token) > MAX_TOKEN:
        raise ValueError("token length must not exceed 4096 characters")
    parts = token.split(".")
    if len(parts) != 3 or any(not part for part in parts):
        raise ValueError("token must carry exactly three non-empty segments")
    try:
        header = json.loads(decode_segment(parts[0]).decode("utf-8"))
        payload = json.loads(decode_segment(parts[1]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("token header and payload must be JSON") from exc
    if not isinstance(header, Mapping) or not isinstance(payload, Mapping):
        raise ValueError("token header and payload must be JSON objects")
    return {
        "header": dict(header),
        "payload": dict(payload),
        "signing_input": parts[0] + "." + parts[1],
        "signature": parts[2],
    }


def verify_jwt(token, policy):
    """Verify pinned algorithm/key, the HMAC signature and the claims.

    Claim checks run in the mandated order: issuer, audience, validity
    window (expiry inclusive-boundary rejects at ``exp == now``),
    issued-at (must not be in the future) and token identifier.
    """
    if not isinstance(policy, Mapping):
        raise ValueError("policy must be a mapping")
    parsed = parse_jwt(token)
    header = parsed["header"]
    payload = parsed["payload"]

    algs = policy.get("algs", ALGS)
    if isinstance(algs, str):
        algs = (algs,)
    if not isinstance(algs, (list, tuple)):
        raise ValueError("policy algs must be a sequence of algorithm names")
    if header.get("alg") not in algs:
        return _verdict_fail("alg")

    keys = policy.get("keys", {})
    if not isinstance(keys, Mapping):
        raise ValueError("policy keys must be a mapping keyed by key id")
    kid = header.get("kid")
    if not isinstance(kid, str) or not kid or kid not in keys:
        return _verdict_fail("kid")

    key_material = keys[kid]
    expected = _b64(
        hmac.new(
            str(key_material).encode("utf-8"),
            parsed["signing_input"].encode("ascii"),
            hashlib.sha256,
        ).digest()
    )
    if not hmac.compare_digest(parsed["signature"], expected):
        return _verdict_fail("signature")

    if payload.get("iss") != policy.get("iss"):
        return _verdict_fail("iss")

    allowed_audience = policy.get("aud", ())
    if isinstance(allowed_audience, str):
        allowed_audience = [allowed_audience]
    if not isinstance(allowed_audience, (list, tuple)):
        raise ValueError("policy aud must be a string or a sequence")
    audience = payload.get("aud")
    if isinstance(audience, str):
        audience_items = [audience]
    elif isinstance(audience, (list, tuple)):
        audience_items = list(audience)
    else:
        return _verdict_fail("aud")
    if not any(item in allowed_audience for item in audience_items):
        return _verdict_fail("aud")

    now = policy.get("now", 0)
    if isinstance(now, bool) or not isinstance(now, int):
        raise ValueError("policy now must be an integer Unix timestamp")

    expires = payload.get("exp")
    # The token is already invalid at the expiry instant, so exp == now
    # is a rejection (closed-on-the-left validity window).
    if isinstance(expires, bool) or not isinstance(expires, int) or expires <= now:
        return _verdict_fail("expired")

    issued = payload.get("iat")
    if isinstance(issued, bool) or not isinstance(issued, int) or issued > now:
        return _verdict_fail("issued")

    jti = payload.get("jti")
    if not isinstance(jti, str) or not jti:
        return _verdict_fail("jti")

    return {"ok": True, "reason": None, "payload": dict(payload)}


def parse_response(value):
    """Parse the response envelope and locate the unique signed-jwt channel.

    The mode must be one of the three whitelisted modes and names exactly
    one carrier channel.  Every declared channel must be an object; the two
    channels other than the carrier must be empty; the carrier must carry a
    non-empty string ``response`` token.  Any violation raises
    :class:`ValueError` (an envelope rejection).
    """
    if not isinstance(value, Mapping):
        raise ValueError("response must be a mapping")
    mode = value.get("mode")
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("mode must be one of query.jwt, fragment.jwt, form_post.jwt")
    channel = MODES[mode]

    channels = {}
    for name in CHANNELS:
        content = value.get(name, {})
        if not isinstance(content, Mapping):
            raise ValueError(f"response channel {name!r} must be an object")
        channels[name] = dict(content)

    for name in CHANNELS:
        if name != channel and channels[name]:
            raise ValueError("the two channels other than the mode carrier must be empty")

    token = channels[channel].get("response")
    if not isinstance(token, str) or not token:
        raise ValueError("the mode carrier channel must carry a non-empty response token")

    return {
        "mode": mode,
        "channel": channel,
        "channels": channels,
        "token": token,
        "fields": channels[channel],
    }


def digest_response(record):
    """Fold the binding triple into a stable transcript digest.

    The record (mode, token identifier, authorization code) is serialised
    as compact JSON with keys sorted and no whitespace, then SHA-256 and
    the first 32 hex characters are returned.
    """
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping")
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def bind_response(value, policy, state):
    """Bind one authorization response to the waiting session.

    Pipeline: parse envelope -> verify token -> compare state echo ->
    dedup by ``jti`` -> commit.  An earlier stage failure never reaches a
    later stage: the refusal counter is incremented and neither the dedup
    table nor the binding counter is touched.  Only a fully accepted
    response writes ``jti -> digest`` into ``state["seen"]`` and increments
    ``state["stats"]["bound"]``.
    """
    if not isinstance(value, Mapping) or not isinstance(policy, Mapping):
        raise ValueError("response and policy must be mappings")
    if not isinstance(state, Mapping):
        raise ValueError("state must be a mapping")

    seen = state.setdefault("seen", {})
    stats = state.setdefault("stats", {"bound": 0, "refused": 0})
    if not isinstance(seen, dict) or not isinstance(stats, dict):
        raise ValueError("session tables are malformed")

    # Stages 1-2: envelope parsing plus token signature/claim verification.
    # A malformed token or envelope is a request rejection, never a crash.
    try:
        parsed = parse_response(value)
        verdict = verify_jwt(parsed["token"], policy)
    except (ValueError, TypeError):
        stats["refused"] += 1
        return _fail("response")

    if not verdict["ok"]:
        stats["refused"] += 1
        return _fail(verdict["reason"])

    payload = verdict["payload"]

    # Stage 3: the state echoed inside the signed token must be verbatim
    # equal to the state carried by the response channel.  A missing state
    # claim compares unequal (None != the channel state) and is rejected.
    if payload.get("state") != parsed["fields"].get("state"):
        stats["refused"] += 1
        return _fail("state")

    # Stage 4: an already-seen token identifier is a replay.
    jti = payload["jti"]
    if jti in seen:
        stats["refused"] += 1
        return _fail("replay")

    # Stage 5: commit the identifier and the canonical digest, then count
    # the binding exactly once.
    digest = digest_response(
        {"mode": parsed["mode"], "jti": jti, "code": payload.get("code")}
    )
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
