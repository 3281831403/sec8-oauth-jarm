"""Public smoke tests for JARM responses."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json

import pytest

from jarmauth import (
    bind_response,
    decode_segment,
    digest_response,
    parse_jwt,
    parse_response,
    verify_jwt,
)


def b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def token(payload=None, header=None, secret="k1-secret", signature=None):
    header = {"alg": "HS256", "kid": "k1"} if header is None else header
    payload = claims() if payload is None else payload
    head = b64(json.dumps(header, separators=(",", ":")).encode())
    body = b64(json.dumps(payload, separators=(",", ":")).encode())
    signing = head + "." + body
    mac = b64(hmac.new(secret.encode(), signing.encode(), hashlib.sha256).digest())
    return signing + "." + (mac if signature is None else signature)


def claims(**overrides):
    value = {
        "iss": "https://as.example",
        "aud": "client-1",
        "exp": 1100,
        "iat": 1000,
        "jti": "j-1",
        "state": "st-1",
        "code": "code-1",
    }
    value.update(overrides)
    return value


def policy(**overrides):
    value = {
        "iss": "https://as.example",
        "aud": ["client-1"],
        "now": 1050,
        "algs": ["HS256"],
        "keys": {"k1": "k1-secret"},
    }
    value.update(overrides)
    return value


def envelope(mode="query.jwt", channel="query", token_value=None, extra=None):
    body = {"state": "st-1"}
    body.update(extra or {})
    body["response"] = token() if token_value is None else token_value
    value = {"mode": mode}
    value[channel] = body
    return value


def manual_digest(record):
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def test_segments_decode_without_padding():
    assert decode_segment(b64(b'{"alg":"HS256"}')) == b'{"alg":"HS256"}'
    assert decode_segment(b64(b"{}")) == b"{}"
    with pytest.raises(ValueError):
        decode_segment("abc$")


def test_token_must_carry_three_object_segments():
    good = token()
    assert parse_jwt(good)["payload"]["jti"] == "j-1"
    with pytest.raises(ValueError):
        parse_jwt("a.b")
    with pytest.raises(ValueError):
        parse_jwt(good + ".extra")
    head, body, sig = good.split(".")
    with pytest.raises(ValueError):
        parse_jwt(head + "." + b64(b"[1,2]") + "." + sig)


def test_algorithm_and_key_are_pinned():
    assert verify_jwt(token(header={"alg": "none", "kid": "k1"}), policy())["reason"] == "alg"
    assert verify_jwt(token(header={"alg": "HS256", "kid": "k9"}), policy())["reason"] == "kid"
    assert verify_jwt(token(signature="AAAA"), policy())["reason"] == "signature"
    assert verify_jwt(token(), policy())["ok"] is True


def test_claim_window_and_audience_list():
    assert verify_jwt(token(claims(exp=1050)), policy())["reason"] == "expired"
    assert verify_jwt(token(claims(aud=["other", "client-1"])), policy())["ok"] is True
    assert verify_jwt(token(claims(aud=["other"])), policy())["reason"] == "aud"


def test_bind_commits_one_response():
    state = {}
    result = bind_response(envelope(token_value=token(claims(aud=["client-1"]))), policy(), state)
    assert result["ok"] is True
    assert result["digest"] == manual_digest(
        {"mode": "query.jwt", "jti": "j-1", "code": "code-1"}
    )
    assert result["fields"]["state"] == "st-1"
    assert state["stats"] == {"bound": 1, "refused": 0}