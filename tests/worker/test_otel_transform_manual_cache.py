"""Cache counts reported in traceroot.llm.usage next to instrumentation token counts.

A span can carry its input/output counts as attributes (llm.token_count.prompt,
gen_ai.usage.input_tokens, ...) and its cache counts only in the manual usage JSON.
The attribute counts own input and output. The JSON's cache counts are used only when
the span has no cache attributes and declares, in traceroot.llm.usage.input_is_net,
whether its input count includes cache: the two need different math, and the counts
alone cannot tell them apart. Anything else keeps the attribute counts and records why
the JSON was not used.

Each test runs raw OTLP through the real transform, buckets and pricing (synthetic
rates; get_model_price is patched, so no database), and where a cost is stored, checks
that the read side's per-category breakdown sums to it.
"""

import json
import logging
from unittest.mock import patch

import pytest

from tests.fixtures.otel_payloads import make_attr, make_otel_payload, make_span
from worker.otel_transform import transform_otel_to_clickhouse

MODEL = "synthetic-cache-model"
# $/token: input $3/M, output $15/M, cache read $0.30/M, write $3.75/M, 1-hour write $6/M.
PRICES = {
    "input": 0.000003,
    "output": 0.000015,
    "cacheRead": 0.0000003,
    "cacheWrite": 0.00000375,
    "cacheWrite1h": 0.000006,
}
NET = "traceroot.llm.usage.input_is_net"
IGNORED = "traceroot.ignored_usage"


def _span(attrs: dict, usage=None, span_id="bb" * 8, name="llm"):
    attributes = [make_attr("llm.model_name", MODEL), make_attr("openinference.span.kind", "LLM")]
    attributes += [make_attr(k, v) for k, v in attrs.items()]
    if usage is not None:
        raw = usage if isinstance(usage, str) else json.dumps(usage)
        attributes.append(make_attr("traceroot.llm.usage", raw))
    return make_span("aa" * 16, span_id, name=name, attributes=attributes)


def _ingest(*spans, scope="acme.tracer"):
    payload = make_otel_payload(list(spans), scope_name=scope)
    with patch("worker.tokens.pricing.get_model_price", return_value=PRICES):
        _, records = transform_otel_to_clickhouse(payload, "proj-1")
    return records


def _one(attrs, usage=None, **kw):
    (record,) = _ingest(_span(attrs, usage), **kw)
    return record


def _stored(record):
    details = record.get("usage_details", {})
    return {
        "input": record.get("input_tokens"),
        "output": record.get("output_tokens"),
        "total": record.get("total_tokens"),
        "read": details.get("cache_read_tokens"),
        "write": details.get("cache_write_tokens"),
        "write_1h": details.get("cache_write_1h_tokens", 0),
        "cost": None if record.get("cost") is None else round(record["cost"], 9),
    }


def _ignored(record):
    metadata = json.loads(record.get("metadata") or "{}")
    return metadata.get(IGNORED) if isinstance(metadata, dict) else None


def _read_side_matches(record):
    from rest.services.trace_reader import span_cost_details

    with patch("rest.services.trace_reader.get_model_price", return_value=PRICES):
        details = span_cost_details(
            MODEL,
            record["input_tokens"],
            record["output_tokens"],
            record["usage_details"],
            record["cost"],
        )
    return bool(details) and sum(details.values()) == pytest.approx(record["cost"])


ATTRS = {"llm.token_count.prompt": 1000, "llm.token_count.completion": 50}
GROSS = {**ATTRS, NET: False}
NET_ATTRS = {**ATTRS, NET: True}
# What the attribute counts alone price at: 1000 uncached input + 50 output.
UNCHANGED = {
    "input": 1000,
    "output": 50,
    "total": 1050,
    "read": 0,
    "write": 0,
    "write_1h": 0,
    "cost": 0.00375,
}


# ── cache counts only in the JSON, with the input declared ─────────────────────


def test_declared_gross_input_takes_json_cache():
    record = _one(GROSS, {"cache_read_tokens": 900})
    assert _stored(record) == {
        "input": 1000,
        "output": 50,
        "total": 1050,
        "read": 900,
        "write": 0,
        "write_1h": 0,
        "cost": 0.00132,  # 100 uncached, 900 read, 50 output
    }
    assert _ignored(record) is None
    assert _read_side_matches(record)


def test_json_cache_prices_like_the_same_cache_attributes():
    from_json = _one(GROSS, {"cache_read_tokens": 900, "cache_write_tokens": 50})
    attrs = {
        **ATTRS,
        "llm.token_count.prompt_details.cache_read": 900,
        "llm.token_count.prompt_details.cache_write": 50,
    }
    from_attributes = _one(attrs)
    declared_attributes = _one({**attrs, NET: False})
    for record in (from_attributes, declared_attributes):
        assert _stored(record) == _stored(from_json)
        assert record["usage_details"] == from_json["usage_details"]


@pytest.mark.parametrize(
    ("cache", "expected"),
    [
        # Net input: the cache is on top of it, so nothing is subtracted.
        ({"cache_read_tokens": 300}, (1300, 300, 0.00384)),
        # Net input with more cache than input is valid, not a reason to reject.
        ({"cache_read_tokens": 1600}, (2600, 1600, 0.00423)),
    ],
)
def test_declared_net_input_adds_json_cache(cache, expected):
    gross, read, cost = expected
    record = _one(NET_ATTRS, cache)
    stored = _stored(record)
    assert (stored["input"], stored["read"], stored["cost"]) == (gross, read, cost)
    assert stored["total"] == gross + 50
    assert _read_side_matches(record)


def test_equal_input_and_cache_follow_the_declaration_not_the_counts():
    gross = _stored(_one(GROSS, {"cache_read_tokens": 1000}))
    net = _stored(_one(NET_ATTRS, {"cache_read_tokens": 1000}))
    assert (gross["input"], gross["cost"]) == (1000, 0.00105)  # all 1000 were cache reads
    assert (net["input"], net["cost"]) == (2000, 0.00405)  # 1000 uncached + 1000 read


def test_json_write_and_one_hour_portion_are_one_group():
    usage = {"cache_read_tokens": 300, "cache_write_tokens": 200, "cache_write_1h_tokens": 100}
    record = _one(GROSS, usage)
    # 500 uncached, 300 read, 100 default write, 100 one-hour write, 50 output.
    assert _stored(record) == {
        "input": 1000,
        "output": 50,
        "total": 1050,
        "read": 300,
        "write": 200,
        "write_1h": 100,
        "cost": 0.003315,
    }
    assert _read_side_matches(record)


@pytest.mark.parametrize("flag", ["true", "TRUE", " true "])
def test_string_declaration_is_read(flag):
    stored = _stored(_one({**ATTRS, NET: flag}, {"cache_read_tokens": 300}))
    assert (stored["input"], stored["cost"]) == (1300, 0.00384)


def test_matching_json_totals_do_not_block_the_cache():
    usage = {"input_tokens": 1000, "output_tokens": 50, "cache_read_tokens": 900}
    assert _stored(_one(GROSS, usage))["cost"] == 0.00132


def test_gen_ai_input_counts_work_the_same_way():
    attrs = {"gen_ai.usage.input_tokens": 1000, "gen_ai.usage.output_tokens": 50, NET: False}
    assert _stored(_one(attrs, {"cache_read_tokens": 900}))["cost"] == 0.00132


# ── without a declaration nothing is guessed ───────────────────────────────────


@pytest.mark.parametrize("read", [300, 1000, 1600])
def test_undeclared_input_keeps_attribute_counts(read):
    record = _one(ATTRS, {"cache_read_tokens": read})
    assert _stored(record) == UNCHANGED
    assert _ignored(record) == {
        "fields": ["cache_read_tokens"],
        "reason": "input_convention_unknown",
    }


@pytest.mark.parametrize("flag", ["yes", 1, "1"])
def test_unreadable_declaration_is_not_a_declaration(flag):
    record = _one({**ATTRS, NET: flag}, {"cache_read_tokens": 300})
    assert _stored(record) == UNCHANGED
    assert _ignored(record)["reason"] == "input_convention_unknown"


def test_flag_inside_the_json_does_not_describe_attribute_input():
    record = _one(ATTRS, {"cache_read_tokens": 300, "input_is_net": True})
    assert _stored(record) == UNCHANGED
    assert _ignored(record)["reason"] == "input_convention_unknown"


def test_declared_gross_input_smaller_than_its_cache_is_rejected():
    record = _one(GROSS, {"cache_read_tokens": 900, "cache_write_tokens": 200})
    assert _stored(record) == UNCHANGED
    assert _ignored(record) == {
        "fields": ["cache_read_tokens", "cache_write_tokens"],
        "reason": "cache_exceeds_gross_input",
    }


@pytest.mark.parametrize(
    ("attrs", "usage", "expected_cost"),
    [
        # JSON describes a different measurement than the attribute counts.
        (GROSS, {"input_tokens": 2000, "output_tokens": 99, "cache_read_tokens": 900}, 0.00375),
        # The attribute counts say the call consumed nothing; stale JSON must not add cache.
        (
            {"llm.token_count.prompt": 0, "llm.token_count.completion": 0, NET: False},
            {"input_tokens": 1000, "output_tokens": 50, "cache_read_tokens": 900},
            0.0,
        ),
    ],
    ids=["different-totals", "zero-call"],
)
def test_conflicting_json_totals_block_the_cache(attrs, usage, expected_cost):
    record = _one(attrs, usage)
    assert record["usage_details"]["cache_read_tokens"] == 0
    assert record["cost"] == pytest.approx(expected_cost)
    assert _ignored(record)["reason"] == "usage_totals_conflict"
    assert "cache_read_tokens" in _ignored(record)["fields"]


@pytest.mark.parametrize(
    "usage",
    [
        {"cache_write_tokens": 200, "cache_write_1h_tokens": 300},
        {"cache_read_tokens": 100, "cache_write_1h_tokens": 50},
    ],
    ids=["1h-above-write", "1h-without-write"],
)
def test_one_hour_portion_larger_than_writes_rejects_the_group(usage):
    record = _one(GROSS, usage)
    assert _stored(record) == UNCHANGED
    assert _ignored(record)["reason"] == "invalid_cache_group"


# ── cache attributes stay authoritative ───────────────────────────────────────


@pytest.mark.parametrize("attrs", [GROSS, ATTRS], ids=["declared", "undeclared"])
def test_attribute_zero_cache_beats_json_cache(attrs):
    attrs = {**attrs, "llm.token_count.prompt_details.cache_read": 0}
    record = _one(attrs, {"cache_read_tokens": 900})
    assert _stored(record) == UNCHANGED
    # A cache that shows as 0 next to a JSON count must say why the JSON was not used.
    assert _ignored(record) == {
        "fields": ["cache_read_tokens"],
        "reason": "instrumentation_cache_present",
    }


def test_duplicate_cache_is_not_counted_twice():
    attrs = {**GROSS, "llm.token_count.prompt_details.cache_read": 900}
    record = _one(attrs, {"cache_read_tokens": 900})
    assert _stored(record)["read"] == 900
    assert _stored(record)["cost"] == 0.00132
    assert _ignored(record) is None  # same count in both places: nothing was lost


def test_partial_cache_attributes_are_not_filled_from_json():
    attrs = {**GROSS, "llm.token_count.prompt_details.cache_read": 300}
    usage = {"cache_write_tokens": 200, "cache_write_1h_tokens": 100}
    record = _one(attrs, usage)
    stored = _stored(record)
    assert (stored["read"], stored["write"], stored["write_1h"]) == (300, 0, 0)
    assert stored["cost"] == 0.00294  # 700 uncached, 300 read, 50 output
    assert _ignored(record) == {
        "fields": ["cache_write_1h_tokens", "cache_write_tokens"],
        "reason": "instrumentation_cache_present",
    }


# ── no input basis ─────────────────────────────────────────────────────────────


def test_output_only_attributes_do_not_price_json_cache():
    attrs = {"llm.token_count.completion": 50, NET: False}
    record = _one(attrs, {"input_tokens": 1000, "cache_read_tokens": 900})
    assert record["input_tokens"] == 0
    assert record["usage_details"]["cache_read_tokens"] == 0
    assert record["cost"] == pytest.approx(0.00075)
    assert _ignored(record) == {
        "fields": ["cache_read_tokens", "input_tokens"],
        "reason": "no_input_count",
    }


def test_cache_only_json_without_any_counts_is_explained():
    record = _one({}, {"cache_read_tokens": 900, "reasoning_tokens": 10})
    assert _ignored(record) == {
        "fields": ["cache_read_tokens", "reasoning_tokens"],
        "reason": "no_input_count",
    }


@pytest.mark.parametrize(
    ("attrs", "reason"),
    [(ATTRS, "instrumentation_counts_used"), ({}, "no_input_count")],
    ids=["instrumented", "no-counts"],
)
def test_reasoning_alone_is_explained(attrs, reason):
    record = _one(attrs, {"reasoning_tokens": 10})
    assert _ignored(record) == {"fields": ["reasoning_tokens"], "reason": reason}


def test_reasoning_next_to_adopted_cache_is_explained():
    record = _one(GROSS, {"cache_read_tokens": 900, "reasoning_tokens": 10})
    assert _stored(record)["read"] == 900
    assert _ignored(record) == {
        "fields": ["reasoning_tokens"],
        "reason": "instrumentation_counts_used",
    }


# ── the SDKs' own shapes stay as they are ──────────────────────────────────────


def test_typescript_sdk_shape_is_unchanged_and_quiet(caplog):
    # applyUsage writes gross prompt + cache attributes and keeps the camelCase blob.
    attrs = {
        "llm.token_count.prompt": 1400,
        "llm.token_count.completion": 50,
        "llm.token_count.prompt_details.cache_read": 300,
        "llm.token_count.prompt_details.cache_write": 100,
    }
    blob = {"input": 1000, "output": 50, "cacheRead": 300, "cacheWrite": 100}
    with caplog.at_level(logging.WARNING, logger="worker.otel_transform"):
        record = _one(attrs, blob, scope="@traceroot-ai/traceroot")
    assert _stored(record)["cost"] == 0.004215
    assert _ignored(record) is None
    assert not [r for r in caplog.records if r.name == "worker.otel_transform"]


def test_typescript_extra_snake_case_cache_is_not_assumed_in_the_prompt():
    blob = {"input": 1000, "output": 50, "cache_read_tokens": 300}
    record = _one(ATTRS, blob, scope="@traceroot-ai/traceroot")
    assert _stored(record) == UNCHANGED
    assert _ignored(record)["reason"] == "input_convention_unknown"


def test_manual_only_usage_is_unchanged():
    record = _one({}, {"input_tokens": 1000, "output_tokens": 50, "cache_read_tokens": 900})
    assert _stored(record)["cost"] == 0.00132
    assert _ignored(record) is None


# ── a declaration applies to whichever input is used ───────────────────────────


@pytest.mark.parametrize(
    ("read", "expected"),
    [(300, (1300, 0.00384)), (1600, (2600, 0.00423))],
)
def test_declared_net_input_with_cache_attributes(read, expected):
    attrs = {**NET_ATTRS, "llm.token_count.prompt_details.cache_read": read}
    record = _one(attrs)
    assert (record["input_tokens"], round(record["cost"], 9)) == expected
    assert _read_side_matches(record)


def test_declared_net_manual_only_usage():
    record = _one(
        {NET: True}, {"input_tokens": 1000, "output_tokens": 50, "cache_read_tokens": 300}
    )
    assert (record["input_tokens"], round(record["cost"], 9)) == (1300, 0.00384)


def test_declaration_is_not_metadata():
    record = _one(GROSS, {"cache_read_tokens": 900})
    assert NET not in json.loads(record.get("metadata") or "{}")


# ── existing gates hold ────────────────────────────────────────────────────────


@pytest.mark.parametrize("attrs", [GROSS, ATTRS], ids=["declared", "undeclared"])
def test_aggregate_wrapper_takes_no_json_cache(attrs):
    record = _one({**attrs, "gen_ai.operation.name": "invoke_agent"}, {"cache_read_tokens": 900})
    assert "usage_details" not in record
    assert _ignored(record) is None  # a wrapper's usage is not read, so nothing is "ignored"


def test_no_model_means_no_usage():
    span = make_span(
        "aa" * 16,
        "bb" * 8,
        attributes=[
            *[make_attr(k, v) for k, v in GROSS.items()],
            make_attr("traceroot.llm.usage", json.dumps({"cache_read_tokens": 900})),
        ],
    )
    (record,) = _ingest(span)
    assert "usage_details" not in record
    assert _ignored(record) is None


def test_reported_cost_still_wins():
    record = _one({**GROSS, "llm.cost.total": 0.5}, {"cache_read_tokens": 900})
    assert record["cost"] == pytest.approx(0.5)
    assert record["usage_details"]["cache_read_tokens"] == 900


@pytest.mark.parametrize(
    "usage",
    [
        "not json {",
        "[1, 2]",
        {"cache_read_tokens": True},
        {"cache_read_tokens": "NaN"},
        {"cache_read_tokens": 10**12},
    ],
    ids=["malformed", "not-object", "bool", "nan", "oversized"],
)
def test_unusable_json_keeps_attribute_counts(usage):
    record = _one(GROSS, usage)
    assert _stored(record) == UNCHANGED


def test_negative_json_cache_clamps_to_zero():
    # Same as the manual-only parser: a negative count is read as zero.
    record = _one(GROSS, {"cache_read_tokens": -5})
    assert _stored(record) == UNCHANGED


def test_one_bad_span_does_not_spoil_the_batch():
    records = _ingest(
        _span(GROSS, {"cache_read_tokens": 900}, span_id="b1" * 8, name="good"),
        _span(ATTRS, {"cache_read_tokens": 900}, span_id="b2" * 8, name="undeclared"),
        _span(GROSS, "[" * 50_000 + "]" * 50_000, span_id="b3" * 8, name="deep"),
        _span({**ATTRS, NET: {"x": 1}}, {"cache_read_tokens": 1}, span_id="b4" * 8, name="odd"),
    )
    by_name = {r["name"]: r for r in records}
    assert _stored(by_name["good"])["cost"] == 0.00132
    assert _stored(by_name["undeclared"]) == UNCHANGED
    assert _stored(by_name["deep"]) == UNCHANGED
    assert _stored(by_name["odd"]) == UNCHANGED


# ── where the explanation goes ─────────────────────────────────────────────────


def test_explanation_is_merged_into_explicit_metadata():
    attrs = {**ATTRS, "traceroot.span.metadata": json.dumps({"team": "search"})}
    metadata = json.loads(_one(attrs, {"cache_read_tokens": 900})["metadata"])
    assert metadata["team"] == "search"
    assert metadata[IGNORED]["reason"] == "input_convention_unknown"


def test_free_text_metadata_is_kept_and_the_reason_is_logged(caplog):
    attrs = {**ATTRS, "traceroot.span.metadata": "free text"}
    with caplog.at_level(logging.WARNING, logger="worker.otel_transform"):
        record = _one(attrs, {"cache_read_tokens": 900})
    assert record["metadata"] == "free text"
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "cache_read_tokens" in logged
    assert "input_convention_unknown" in logged
    assert "bbbbbbbbbbbbbbbb" in logged  # names the span, so the record can be found


def test_explanation_does_not_echo_values():
    record = _one(ATTRS, {"cache_read_tokens": 123456, "unknown_key": "secret"})
    assert _ignored(record)["fields"] == ["cache_read_tokens"]
    assert "123456" not in json.dumps(_ignored(record))
    assert "secret" not in record.get("metadata", "")
