"""Gate attribution: which gate actually blocked entry, per session."""

from backend.agents.committee import build_gate_attribution
from backend.agents.schemas import ChiefDecisionSchema

TECH = {"HYPEUSDT": {"bias": "NEUTRAL", "tech_score": 50}}
DERIV = {"HYPEUSDT": {"flow_bias": "NEUTRAL"}}
LEVELS = {"HYPEUSDT": {"squeeze_on": True, "squeeze_release": False}}


def _attr(decision, news=None, challenger=None, degraded=None, veto=False):
    return build_gate_attribution(
        decision,
        TECH,
        DERIV,
        news or {"macro_regime": "NORMAL"},
        challenger or {"overall_risk_level": "MEDIUM"},
        degraded or [],
        veto,
        precise_levels=LEVELS,
        min_rr_ratio=1.8,
    )


def test_news_high_risk_is_primary_blocker():
    a = _attr({"action": "HOLD", "confidence": 0}, news={"macro_regime": "HIGH_RISK"})
    assert a["primary_blocker"] == "NEWS_HIGH_RISK_VETO"
    assert a["hard_veto_present"] is True


def test_challenger_extreme_is_primary_blocker():
    a = _attr({"action": "HOLD"}, challenger={"overall_risk_level": "EXTREME"})
    assert a["primary_blocker"] == "CHALLENGER_EXTREME_VETO"
    assert a["hard_veto_present"] is True


def test_degraded_fail_closed_outranks_news():
    a = _attr(
        {"action": "HOLD"},
        news={"macro_regime": "HIGH_RISK"},
        degraded=["technical_vision"],
        veto=True,
    )
    assert a["primary_blocker"] == "DEGRADED_FAIL_CLOSED"
    assert a["degraded_roles"] == ["technical_vision"]


def test_discretionary_hold_uses_chief_reason_code():
    a = _attr({"action": "HOLD", "hold_reason_code": "SQUEEZE_UNRESOLVED", "confidence": 45})
    assert a["primary_blocker"] == "CHIEF_SQUEEZE_UNRESOLVED"
    assert a["hard_veto_present"] is False
    assert a["squeeze_unresolved_symbols"] == ["HYPEUSDT"]
    assert a["chief_confidence"] == 45
    assert a["max_tech_score"] == 50


def test_hold_without_reason_code_is_discretionary():
    a = _attr({"action": "HOLD"})
    assert a["primary_blocker"] == "CHIEF_DISCRETIONARY_HOLD"
    assert a["hard_veto_present"] is False


def test_open_attempt_has_no_blocker():
    a = _attr({"action": "OPEN_LONG", "confidence": 72})
    assert a["primary_blocker"] == "NONE_ENTRY_ATTEMPTED"


def test_schema_normalizes_hold_reason_code():
    assert ChiefDecisionSchema(hold_reason_code="rr_insufficient").hold_reason_code == "RR_INSUFFICIENT"
    assert ChiefDecisionSchema(hold_reason_code="made_up").hold_reason_code == ""
    assert ChiefDecisionSchema().hold_reason_code == ""


def test_empty_llm_output_is_parse_error_not_blank_report():
    from backend.agents.llm_client import extract_json_object

    for blank in ("", "   ", None):
        out = extract_json_object(blank)
        assert out["parse_error"] is True
        assert out["empty_output"] is True


def test_valid_json_still_parses():
    from backend.agents.llm_client import extract_json_object

    out = extract_json_object('{"overall_risk_level": "HIGH", "top_threats": ["x"]}')
    assert out["overall_risk_level"] == "HIGH"
    assert "parse_error" not in out
