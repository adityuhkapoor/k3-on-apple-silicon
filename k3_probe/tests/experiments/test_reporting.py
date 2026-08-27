import json

from k3_probe.experiments.reporting import markdown_table, promotion_decision, write_json


def valid():
    return {
        "name": "metal", "correctness": [{"passed": True, "exact": True}],
        "fallback_used": False, "timing": {"median_ms": 8, "p90_ms": 9, "memory_bytes": 1024},
        "reference_timing": {"median_ms": 10, "p90_ms": 10},
        "second_clean_session": True,
        "clean_sessions": {"count": 2, "independent": True, "attested": True},
    }


def test_promotion_rules_and_table():
    result = valid()
    assert promotion_decision(result) == "Promote"
    result["second_clean_session"] = False
    result["clean_sessions"] = {"count": 1, "independent": True, "attested": True}
    assert promotion_decision(result) == "Validate"
    result["fallback_used"] = True
    assert promotion_decision(result) == "Reject"
    result["decision"] = "Reject"
    assert "| metal | Yes |" in markdown_table([result])


def test_write_json(tmp_path):
    path = tmp_path / "nested" / "result.json"
    write_json(path, {"ok": True})
    assert json.loads(path.read_text()) == {"ok": True}


def test_table_marks_unavailable_memory_explicitly():
    result = valid()
    result["timing"]["memory_bytes"] = None
    result["decision"] = "Validate"
    assert "| — | Validate |" in markdown_table([result])


def test_nonfinite_timing_cannot_promote():
    result = valid()
    result["timing"]["median_ms"] = float("nan")
    assert promotion_decision(result) == "Reject"
    result = valid()
    result["reference_timing"]["p90_ms"] = float("inf")
    assert promotion_decision(result) == "Reject"
