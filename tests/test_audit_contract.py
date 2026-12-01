"""Contract tests for the JARM signed-authorization-response audit finding.

These tests are written from the four audit clauses (envelope, token,
verification, binding) with independent wire builders and an independent
digest/HMAC oracle.  They pin the exact rejection reasons, the pipeline
ordering, the per-request counters and the dedup/commit invariants.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import random

import pytest

from jarmauth import (
    bind_response,
    decode_segment,
    digest_response,
    parse_jwt,
    parse_response,
    verify_jwt,
)


# ---------------------------------------------------------------------------
# Independent wire builders (do not reuse the implementation's helpers).
# ---------------------------------------------------------------------------


def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def sign(head_seg: str, body_seg: str, secret: str) -> str:
    return b64url(
        hmac.new(secret.encode("utf-8"), f"{head_seg}.{body_seg}".encode("ascii"),
                 hashlib.sha256).digest()
    )


def make_token(
    payload=None,
    header=None,
    secret="k1-secret",
    signature=None,
    head_segment=None,
    body_segment=None,
):
    header = {"alg": "HS256", "kid": "k1"} if header is None else header
    payload = claims() if payload is None else payload
    head = head_segment or b64url(json.dumps(header, separators=(",", ":")).encode())
    body = body_segment or b64url(json.dumps(payload, separators=(",", ":")).encode())
    mac = sign(head, body, secret)
    return f"{head}.{body}.{mac if signature is None else signature}"


def claims(**overrides):
    claims = {
        "iss": "https://as.example",
        "aud": "client-1",
        "exp": 1100,
        "iat": 1000,
        "jti": "j-1",
        "state": "st-1",
        "code": "code-1",
    }
    claims.update(overrides)
    return claims


def make_policy(**overrides):
    policy = {
        "iss": "https://as.example",
        "aud": ["client-1"],
        "now": 1050,
        "algs": ["HS256"],
        "keys": {"k1": "k1-secret"},
    }
    policy.update(overrides)
    return policy


def make_envelope(mode="query.jwt", channel="query", state="st-1",
                  token_value=None, carrier_extra=None, other_channels=None):
    carrier = {}
    if state is not None:
        carrier["state"] = state
    if carrier_extra:
        carrier.update(carrier_extra)
    carrier["response"] = make_token() if token_value is None else token_value
    value = {"mode": mode}
    value[channel] = carrier
    for name, content in (other_channels or {}).items():
        value[name] = content
    return value


def oracle_digest(mode, jti, code):
    record = {"mode": mode, "jti": jti, "code": code}
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def fresh_state():
    return {}


# ---------------------------------------------------------------------------
# 二、令牌：分段解码与紧凑格式
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [b"{}", b'{"alg":"HS256"}', b"x", b"xy",
                                  b'{"a":1,"b":[true,null,"x"]}', bytes(range(256))])
def test_decode_segment_restores_padding_and_round_trips(raw):
    seg = b64url(raw)  # unpadded, whatever the length modulo four
    assert len(seg) % 4 in (0, 2, 3) or raw == b""
    assert decode_segment(seg) == raw


@pytest.mark.parametrize("bad", ["abc$", "a+b", "a/b", "a=b", "ab c", "héllo", "", "...."])
def test_decode_segment_rejects_non_base64url_alphabet_or_empty(bad):
    with pytest.raises(ValueError):
        decode_segment(bad)


def test_decode_segment_rejects_undecodable_padded_garbage():
    # Five alphabet chars -> length mod 4 == 1 -> padding cannot make valid b64.
    with pytest.raises(ValueError):
        decode_segment("ABCDA")


def test_parse_jwt_returns_segments_and_signing_input():
    token = make_token()
    parsed = parse_jwt(token)
    head, body, sig = token.split(".")
    assert parsed["header"] == {"alg": "HS256", "kid": "k1"}
    assert parsed["payload"]["jti"] == "j-1"
    assert parsed["signing_input"] == f"{head}.{body}"
    assert parsed["signature"] == sig


@pytest.mark.parametrize("bad_token", ["a.b", "a.b.c.d", make_token() + ".extra",
                                       "a..c", ".b.c", "a.b."])
def test_parse_jwt_requires_exactly_three_nonempty_segments(bad_token):
    with pytest.raises(ValueError):
        parse_jwt(bad_token)


@pytest.mark.parametrize("token_value", [None, "", 123, object()])
def test_parse_jwt_requires_string(token_value):
    with pytest.raises(ValueError):
        parse_jwt(token_value)


@pytest.mark.parametrize("segment_json", ["[1,2]", "[]", '[["a","b"]]', '"str"', "42", "null", "true"])
def test_parse_jwt_requires_both_segments_to_be_json_objects(segment_json):
    head = b64url(b'{"alg":"HS256"}')
    body = b64url(segment_json.encode())
    with pytest.raises(ValueError):
        parse_jwt(f"{head}.{body}.c2ln")


def test_parse_jwt_rejects_bad_alphabet_in_header_or_payload():
    good = make_token()
    head, body, sig = good.split(".")
    with pytest.raises(ValueError):
        parse_jwt(head.replace("A", "$", 1) if "A" in head else "$" + head[1:])
    with pytest.raises(ValueError):
        parse_jwt(f"{head}.{body[:-1]}!.{sig}")


def test_parse_jwt_length_boundary_4096_inclusive():
    head = b64url(b'{"alg":"HS256"}')          # 20 chars
    sig = b64url(b"sig")                       # 4 chars
    # Body JSON must be exactly 3052 bytes -> unpadded segment 4070 chars
    # (3052 == 3*1017 + 1 -> 4*(1017) + 2 = 4070). Total = 20+1+4070+1+4 = 4096.
    body_raw = b'{"pad":"' + b"x" * 3042 + b'"}'
    assert len(body_raw) == 3052
    body = b64url(body_raw)
    assert len(body) == 4070
    token_4096 = f"{head}.{body}.{sig}"
    assert len(token_4096) == 4096
    parsed = parse_jwt(token_4096)  # must not raise
    assert parsed["payload"]["pad"] == "x" * 3042
    with pytest.raises(ValueError):
        parse_jwt(token_4096 + "x")  # 4097 -> too large


# ---------------------------------------------------------------------------
# 三、校验：算法、密钥环、签名、声明顺序与窗口
# ---------------------------------------------------------------------------


def test_verify_accepts_valid_token_with_tuple_algs():
    assert verify_jwt(make_token(), make_policy())["ok"] is True
    assert verify_jwt(make_token(), make_policy(algs=("HS256",)))["ok"] is True
    assert verify_jwt(make_token(), make_policy(algs=["HS256", "HS512"]))["ok"] is True
    assert verify_jwt(make_token(header={"alg": "HS512", "kid": "k1"}),
                      make_policy(algs=["HS256", "HS512"]))["ok"] is True


@pytest.mark.parametrize("alg", ["none", "None", "NONE", "RS256", "hs256", "HS256?", ""])
def test_verify_algorithm_must_be_in_allowlist(alg):
    header = {"alg": alg, "kid": "k1"}
    out = verify_jwt(make_token(header=header), make_policy())
    assert out["ok"] is False
    assert out["reason"] == "alg"


def test_verify_missing_alg_is_alg_rejection():
    out = verify_jwt(make_token(header={"kid": "k1"}), make_policy())
    assert out["reason"] == "alg"


def test_verify_kid_must_be_registered():
    assert verify_jwt(make_token(header={"alg": "HS256", "kid": "k9"}),
                      make_policy())["reason"] == "kid"
    assert verify_jwt(make_token(header={"alg": "HS256"}), make_policy())["reason"] == "kid"
    assert verify_jwt(make_token(header={"alg": "HS256", "kid": 7}),
                      make_policy())["reason"] == "kid"
    assert verify_jwt(make_token(header={"alg": "HS256", "kid": ""}),
                      make_policy())["reason"] == "kid"


def test_verify_signature_is_hmac_sha256_over_head_dot_body_verbatim():
    good = make_token()
    assert verify_jwt(good, make_policy())["ok"] is True
    # Wrong signature segment.
    assert verify_jwt(make_token(signature="AAAA"), make_policy())["reason"] == "signature"
    # Wrong key in the key ring.
    assert verify_jwt(good, make_policy(keys={"k1": "wrong-secret"}))["reason"] == "signature"
    head, body, sig = good.split(".")
    # Swap in a different but still valid JSON payload while keeping the old
    # signature: the signing input no longer matches -> signature rejection.
    other_body = make_token(payload=claims(jti="j-other", code="code-other")).split(".")[1]
    assert verify_jwt(f"{head}.{other_body}.{sig}", make_policy())["reason"] == "signature"
    # Flip one signature character -> verbatim comparison fails.
    bad_sig = sig[:-1] + ("A" if sig[-1] != "A" else "B")
    assert verify_jwt(f"{head}.{body}.{bad_sig}", make_policy())["reason"] == "signature"
    # A payload-segment edit that destroys the JSON structure is a token-format
    # error at the parse layer (ValueError), not a signature verdict.
    corrupt_body = body[:-2] + "AA"
    with pytest.raises(ValueError):
        verify_jwt(f"{head}.{corrupt_body}.{sig}", make_policy())


def test_bind_json_corrupt_token_is_a_counted_response_refusal():
    good = make_token()
    head, body, sig = good.split(".")
    corrupt = f"{head}.{body[:-2] + 'AA'}.{sig}"
    state = fresh_state()
    out = bind_response(make_envelope(token_value=corrupt), make_policy(), state)
    assert out["ok"] is False
    assert out["reason"] == "response"
    assert state["stats"] == {"bound": 0, "refused": 1}
    assert state["seen"] == {}


def test_verify_issuer_checked_first():
    out = verify_jwt(make_token(claims(iss="https://evil.example", aud=["nope"],
                                        exp=1050, iat=1051, jti="")),
                      make_policy())
    assert out["reason"] == "iss"


def test_verify_audience_string_or_array_any_match():
    assert verify_jwt(make_token(claims(aud="client-1")), make_policy())["ok"] is True
    assert verify_jwt(make_token(claims(aud=["other", "client-1"])),
                      make_policy())["ok"] is True
    assert verify_jwt(make_token(claims(aud=["client-1", "other"])),
                      make_policy())["ok"] is True
    assert verify_jwt(make_token(claims(aud=["only-other"])),
                      make_policy())["reason"] == "aud"
    assert verify_jwt(make_token(claims(aud=[])), make_policy())["reason"] == "aud"
    assert verify_jwt(make_token(claims(aud=None)), make_policy())["reason"] == "aud"
    assert verify_jwt(make_token(claims(aud=42)), make_policy())["reason"] == "aud"
    # Policy audience may itself be a plain string.
    assert verify_jwt(make_token(claims(aud="client-1")),
                      make_policy(aud="client-1"))["ok"] is True


def test_verify_expiry_boundary_is_closed_invalid_at_exp_instant():
    # exp == now -> already expired (the audit's closed boundary).
    assert verify_jwt(make_token(claims(exp=1050)), make_policy(now=1050))["reason"] == "expired"
    assert verify_jwt(make_token(claims(exp=1049)), make_policy(now=1050))["reason"] == "expired"
    assert verify_jwt(make_token(claims(exp=1051)), make_policy(now=1050))["ok"] is True
    for bad_exp in (None, "1100", True, False):
        assert verify_jwt(make_token(claims(exp=bad_exp)), make_policy())["reason"] == "expired"


def test_verify_issued_at_must_not_be_in_the_future():
    assert verify_jwt(make_token(claims(iat=1050)), make_policy(now=1050))["ok"] is True
    assert verify_jwt(make_token(claims(iat=1051)), make_policy(now=1050))["reason"] == "issued"
    assert verify_jwt(make_token(claims(iat=999)), make_policy(now=1050))["ok"] is True
    for bad_iat in (None, "1000", True):
        assert verify_jwt(make_token(claims(iat=bad_iat)), make_policy())["reason"] == "issued"


def test_verify_jti_must_be_nonempty_string():
    assert verify_jwt(make_token(claims(jti="j-1")), make_policy())["ok"] is True
    for bad_jti in ("", None, 123, False):
        assert verify_jwt(make_token(claims(jti=bad_jti)), make_policy())["reason"] == "jti"


def test_verify_claim_check_order_iss_aud_exp_iat_jti():
    # Audience fails before the (also boundary-bad) expiry.
    out = verify_jwt(make_token(claims(aud=["nope"], exp=1050)), make_policy(now=1050))
    assert out["reason"] == "aud"
    # Expiry fails before future iat and empty jti.
    out = verify_jwt(make_token(claims(exp=1050, iat=1051, jti="")), make_policy(now=1050))
    assert out["reason"] == "expired"
    # Future iat fails before empty jti.
    out = verify_jwt(make_token(claims(iat=1051, jti="")), make_policy(now=1050))
    assert out["reason"] == "issued"
    # Header checks precede claim checks.
    out = verify_jwt(
        make_token(payload=claims(exp=1050), header={"alg": "none", "kid": "k9"}),
        make_policy(now=1050),
    )
    assert out["reason"] == "alg"


# ---------------------------------------------------------------------------
# 一、信封：三种模式与唯一承载通道
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode,channel", [
    ("query.jwt", "query"),
    ("fragment.jwt", "fragment"),
    ("form_post.jwt", "form"),
])
def test_parse_response_maps_each_mode_to_its_unique_channel(mode, channel):
    token = make_token()
    value = make_envelope(mode=mode, channel=channel, token_value=token)
    parsed = parse_response(value)
    assert parsed["mode"] == mode
    assert parsed["channel"] == channel
    assert parsed["token"] == token
    assert parsed["fields"]["response"] == token
    assert set(parsed["channels"]) == {"query", "fragment", "form"}


@pytest.mark.parametrize("bad_mode", ["query", "query.jwt ", "QUERY.JWT", "fragment",
                                       "form", "form_post", "jwt", None, 123, ["query.jwt"]])
def test_parse_response_rejects_mode_outside_whitelist(bad_mode):
    with pytest.raises(ValueError):
        parse_response({"mode": bad_mode, "query": {"response": make_token()}})


@pytest.mark.parametrize("bad_channel", [[1, 2], "query-string", 123, None, 4.5])
def test_parse_response_rejects_non_object_channel(bad_channel):
    with pytest.raises(ValueError):
        parse_response({"mode": "query.jwt", "query": bad_channel})
    # A non-carrier channel that is not an object is rejected too.
    with pytest.raises(ValueError):
        parse_response({"mode": "query.jwt", "query": {"response": make_token()},
                        "fragment": bad_channel})


def test_parse_response_carrier_must_have_nonempty_token():
    base = {"mode": "query.jwt"}
    with pytest.raises(ValueError):
        parse_response({**base, "query": {"state": "st-1"}})
    with pytest.raises(ValueError):
        parse_response({**base, "query": {"response": ""}})
    with pytest.raises(ValueError):
        parse_response({**base, "query": {"response": None}})
    with pytest.raises(ValueError):
        parse_response({**base, "query": {"response": 123}})
    with pytest.raises(ValueError):
        parse_response({**base})  # channel absent -> defaults to empty object


@pytest.mark.parametrize("intruder", [
    {"fragment": {"state": "st-1"}},
    {"form": {"state": "st-1"}},
    {"fragment": {"response": make_token()}},
    {"form": {"anything": 1}},
    {"fragment": {}, "form": {"x": 1}},
])
def test_parse_response_other_two_channels_must_be_empty(intruder):
    value = make_envelope(mode="query.jwt", channel="query", other_channels=intruder)
    with pytest.raises(ValueError):
        parse_response(value)


def test_parse_response_empty_other_channels_are_allowed():
    value = make_envelope(other_channels={"fragment": {}, "form": {}})
    parsed = parse_response(value)
    assert parsed["channel"] == "query"


def test_parse_response_rejects_non_mapping_top_level():
    for bad in (None, [("mode", "query.jwt")], "envelope", 42):
        with pytest.raises(ValueError):
            parse_response(bad)


# ---------------------------------------------------------------------------
# 四、摘要
# ---------------------------------------------------------------------------


def test_digest_response_matches_independent_oracle_and_is_32_hex():
    record = {"mode": "query.jwt", "jti": "j-1", "code": "code-1"}
    got = digest_response(record)
    assert got == oracle_digest("query.jwt", "j-1", "code-1")
    assert len(got) == 32
    int(got, 16)  # lowercase hex
    assert got == "36a2b524f4cfaf21542e0c078a08c05c"  # pinned vector


def test_digest_response_is_order_independent_and_compact():
    a = digest_response({"mode": "query.jwt", "jti": "j-1", "code": "code-1"})
    b = digest_response({"code": "code-1", "jti": "j-1", "mode": "query.jwt"})
    assert a == b
    # The compact sorted canonical form has no spaces and sorts code first.
    canonical = json.dumps({"mode": "query.jwt", "jti": "j-1", "code": "code-1"},
                           sort_keys=True, separators=(",", ":"))
    assert canonical == '{"code":"code-1","jti":"j-1","mode":"query.jwt"}'


@pytest.mark.parametrize("mode", ["query.jwt", "fragment.jwt", "form_post.jwt"])
def test_digest_response_covers_all_three_fields(mode):
    assert digest_response({"mode": mode, "jti": "j-9", "code": "c-9"}) == \
        oracle_digest(mode, "j-9", "c-9")


def test_digest_changes_with_each_triple_component():
    base = {"mode": "query.jwt", "jti": "j-1", "code": "code-1"}
    assert digest_response({**base, "code": "code-2"}) != digest_response(base)
    assert digest_response({**base, "jti": "j-2"}) != digest_response(base)
    assert digest_response({**base, "mode": "fragment.jwt"}) != digest_response(base)


# ---------------------------------------------------------------------------
# 四、绑定流水线：回显、查重、计数、提交
# ---------------------------------------------------------------------------


def test_bind_success_commits_id_and_digest_and_counts_one_binding():
    state = fresh_state()
    envelope = make_envelope()
    result = bind_response(envelope, make_policy(), state)
    assert result["ok"] is True
    assert result["reason"] is None
    assert result["digest"] == oracle_digest("query.jwt", "j-1", "code-1")
    assert result["fields"]["state"] == "st-1"
    assert result["payload"]["jti"] == "j-1"
    assert state["stats"] == {"bound": 1, "refused": 0}
    assert state["seen"] == {"j-1": result["digest"]}


@pytest.mark.parametrize("mode,channel", [
    ("query.jwt", "query"),
    ("fragment.jwt", "fragment"),
    ("form_post.jwt", "form"),
])
def test_bind_success_for_each_mode_uses_mode_in_digest(mode, channel):
    state = fresh_state()
    result = bind_response(make_envelope(mode=mode, channel=channel),
                           make_policy(), state)
    assert result["ok"] is True
    assert result["digest"] == oracle_digest(mode, "j-1", "code-1")
    assert state["seen"] == {"j-1": result["digest"]}
    assert state["stats"] == {"bound": 1, "refused": 0}


def test_bind_state_echo_must_match_verbatim():
    # Matching echo accepts.
    assert bind_response(make_envelope(state="st-1"), make_policy(), fresh_state())["ok"]

    # Payload missing the state claim -> mismatch.
    state = fresh_state()
    payload = claims()
    del payload["state"]
    env = make_envelope(token_value=make_token(payload=payload))
    out = bind_response(env, make_policy(), state)
    assert out["ok"] is False and out["reason"] == "state"
    assert state["stats"] == {"bound": 0, "refused": 1}
    assert state["seen"] == {}

    # Payload carrying an explicit null state also mismatches the channel state.
    state = fresh_state()
    env = make_envelope(token_value=make_token(claims(state=None)))
    assert bind_response(env, make_policy(), state)["reason"] == "state"

    # Outer channel state differs from the signed claim.
    state = fresh_state()
    out = bind_response(make_envelope(state="st-OTHER"), make_policy(), state)
    assert out["reason"] == "state"
    assert state["stats"] == {"bound": 0, "refused": 1}
    assert state["seen"] == {}

    # Verbatim means whitespace/case sensitive.
    state = fresh_state()
    out = bind_response(make_envelope(state="st-1 "), make_policy(), state)
    assert out["reason"] == "state"

    # Outer channel missing state entirely while the token carries one.
    state = fresh_state()
    out = bind_response(make_envelope(state=None), make_policy(), state)
    assert out["reason"] == "state"
    assert state["seen"] == {}


def test_bind_replay_is_detected_from_first_duplicate_and_not_rewritten():
    state = fresh_state()
    envelope = make_envelope()
    first = bind_response(envelope, make_policy(), state)
    assert first["ok"] is True
    digest_first = first["digest"]
    second = bind_response(envelope, make_policy(), state)
    assert second["ok"] is False
    assert second["reason"] == "replay"
    assert second["digest"] is None
    # Counters: one binding, one refusal; dedup table untouched.
    assert state["stats"] == {"bound": 1, "refused": 1}
    assert state["seen"] == {"j-1": digest_first}


def test_bind_replay_detection_does_not_depend_on_table_size():
    # The defective condition only checked replays once >2 ids existed.
    state = fresh_state()
    for jti in ("j-a", "j-b", "j-c"):
        env = make_envelope(token_value=make_token(claims(jti=jti, code=f"code-{jti}")))
        assert bind_response(env, make_policy(), state)["ok"] is True
    assert len(state["seen"]) == 3
    # Repeat the very first identifier -> replay even though... (table size 3)
    env = make_envelope(token_value=make_token(claims(jti="j-a", code="code-j-a")))
    out = bind_response(env, make_policy(), state)
    assert out["reason"] == "replay"
    assert state["stats"] == {"bound": 3, "refused": 1}
    # A single prior entry is enough too.
    state2 = fresh_state()
    env = make_envelope(token_value=make_token(claims(jti="j-only")))
    assert bind_response(env, make_policy(), state2)["ok"] is True
    again = bind_response(make_envelope(
        token_value=make_token(claims(jti="j-only"))), make_policy(), state2)
    assert again["reason"] == "replay"


def test_bind_failed_request_never_writes_dedup_or_binding():
    state = fresh_state()
    # Bad signature with jti j-1 must not occupy the dedup table.
    bad = make_envelope(token_value=make_token(signature="AAAA"))
    out = bind_response(bad, make_policy(), state)
    assert out["ok"] is False and out["reason"] == "signature"
    assert state["stats"] == {"bound": 0, "refused": 1}
    assert state["seen"] == {}
    # The same identifier with a valid token now binds successfully.
    good = make_envelope()
    out = bind_response(good, make_policy(), state)
    assert out["ok"] is True
    assert state["stats"] == {"bound": 1, "refused": 1}
    assert state["seen"] == {"j-1": out["digest"]}


@pytest.mark.parametrize("mutate,expected_reason", [
    (lambda e: e.update(mode="nope.jwt"), "response"),
    (lambda e: e.update(query=[1]), "response"),
    (lambda e: e["query"].pop("response"), "response"),
    (lambda e: e.update(fragment={"x": 1}), "response"),
    (lambda e: e["query"].__setitem__("response", "a.b"), "response"),
    (lambda e: e["query"].__setitem__("response", "x.y.z"), "response"),
    (lambda e: e["query"].__setitem__("response", make_token(header={"alg": "none", "kid": "k1"})), "alg"),
    (lambda e: e["query"].__setitem__("response", make_token(header={"alg": "HS256", "kid": "k9"})), "kid"),
    (lambda e: e["query"].__setitem__("response", make_token(signature="BBBB")), "signature"),
    (lambda e: e["query"].__setitem__("response", make_token(claims(iss="https://x"))), "iss"),
    (lambda e: e["query"].__setitem__("response", make_token(claims(aud=["nope"]))), "aud"),
    (lambda e: e["query"].__setitem__("response", make_token(claims(exp=1050))), "expired"),
    (lambda e: e["query"].__setitem__("response", make_token(claims(iat=1051))), "issued"),
    (lambda e: e["query"].__setitem__("response", make_token(claims(jti=""))), "jti"),
    (lambda e: e["query"].__setitem__("state", "st-DIFFERENT"), "state"),
])
def test_bind_each_failure_class_counts_refusal_and_publishes_nothing(mutate, expected_reason):
    state = fresh_state()
    envelope = make_envelope()
    mutate(envelope)
    out = bind_response(envelope, make_policy(), state)
    assert out["ok"] is False
    assert out["reason"] == expected_reason
    assert out["digest"] is None and out["payload"] is None and out["fields"] is None
    assert state["stats"] == {"bound": 0, "refused": 1}
    assert state["seen"] == {}


def test_bind_replay_counter_accounting_in_mixed_sequence():
    state = fresh_state()
    # 1. good j1
    e1 = make_envelope(token_value=make_token(claims(jti="j1", code="c1")))
    assert bind_response(e1, make_policy(), state)["ok"]
    # 2. bad signature (j1 id inside, but verification fails first)
    e_bad = make_envelope(token_value=make_token(claims(jti="j2", code="c2"), signature="CCCC"))
    assert bind_response(e_bad, make_policy(), state)["reason"] == "signature"
    # 3. good j2
    e2 = make_envelope(token_value=make_token(claims(jti="j2", code="c2")))
    assert bind_response(e2, make_policy(), state)["ok"]
    # 4. replay j1
    assert bind_response(e1, make_policy(), state)["reason"] == "replay"
    # 5. state mismatch on a fresh id
    e_state = make_envelope(state="wrong",
                            token_value=make_token(claims(jti="j3", code="c3")))
    assert bind_response(e_state, make_policy(), state)["reason"] == "state"

    assert state["stats"] == {"bound": 2, "refused": 3}
    assert set(state["seen"]) == {"j1", "j2"}
    assert state["seen"]["j1"] == oracle_digest("query.jwt", "j1", "c1")
    assert state["seen"]["j2"] == oracle_digest("query.jwt", "j2", "c2")


def test_bind_honours_preexisting_session_tables():
    state = {"seen": {"old-j": "old-digest"}, "stats": {"bound": 5, "refused": 2}}
    out = bind_response(make_envelope(), make_policy(), state)
    assert out["ok"] is True
    assert state["stats"] == {"bound": 6, "refused": 2}
    assert state["seen"] == {"old-j": "old-digest", "j-1": out["digest"]}

    bad = bind_response(make_envelope(token_value=make_token(signature="DDDD")),
                        make_policy(), state)
    assert bad["reason"] == "signature"
    assert state["stats"] == {"bound": 6, "refused": 3}
    assert state["seen"] == {"old-j": "old-digest", "j-1": out["digest"]}


def test_bind_single_call_increments_refusal_exactly_once():
    state = fresh_state()
    # Envelope that fails at the very first stage for several reasons at once.
    out = bind_response({"mode": "bogus", "query": "not-an-object"}, make_policy(), state)
    assert out["ok"] is False
    assert state["stats"]["refused"] == 1
    assert state["stats"]["bound"] == 0


# ---------------------------------------------------------------------------
# Robustness: untrusted/mutated input must never escape as an exception.
# ---------------------------------------------------------------------------


def test_bind_fuzz_mappings_never_raises_and_invariants_hold():
    rng = random.Random(20261202)
    valid = make_envelope()
    garbage_tokens = ["", "a.b", "a.b.c", "x" * 5000, "a." + "y" * 5000 + ".c",
                       "!!!.@@@.###", None, 123, "ä.b.c"]
    for i in range(300):
        env = json.loads(json.dumps(valid, default=str)) if rng.random() < 0.5 else dict(valid)
        kind = rng.randrange(6)
        if kind == 0:
            env["mode"] = rng.choice(["query.jwt", "fragment.jwt", "form_post.jwt", "bad", 7])
        elif kind == 1:
            ch = rng.choice(["query", "fragment", "form"])
            env[ch] = rng.choice([{}, {"response": rng.choice(garbage_tokens)},
                                  {"response": make_token()}, [1], "x", None])
        elif kind == 2:
            env[rng.choice(["query", "fragment", "form"])] = {
                "response": rng.choice(garbage_tokens + [make_token()])}
        elif kind == 3:
            env[rng.choice(["fragment", "form"])] = {"noise": rng.randrange(10)}
        elif kind == 4:
            env = {k: (v if rng.random() < 0.7 else rng.choice([None, 1, "x", []]))
                   for k, v in env.items()}
        else:
            tok = make_token()
            chars = list(tok)
            for _ in range(rng.randint(1, 5)):
                pos = rng.randrange(len(chars))
                chars[pos] = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.$")
            env["query"]["response"] = "".join(chars)

        state = fresh_state()
        try:
            out = bind_response(env, make_policy(), state)
        except Exception as exc:  # pragma: no cover - failure report
            raise AssertionError(f"bind raised {type(exc).__name__}: {exc} for env={env!r}")
        assert isinstance(out, dict) and "ok" in out
        assert state["stats"]["bound"] + state["stats"]["refused"] >= 1
        if out["ok"]:
            assert state["stats"]["bound"] == 1
            assert len(state["seen"]) == 1
        else:
            assert state["stats"]["bound"] == 0
            assert state["seen"] == {}
