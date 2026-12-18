"""Security and correctness regression tests for dashboard HTML/JS generation."""

from __future__ import annotations

import json
import re

from pdf_consensus_evaluator.dashboard_generator import (
    _build_html_template,
    _render_judge_matrix_table_html,
    _safe_json_for_script,
)


def test_safe_json_for_script_escapes_script_and_html_comment_breakouts():
    payload = {
        "xss": "</script><img src=x onerror=alert(1)> <!-- comment -->",
        "amp": "a&b",
        "separators": "line1\u2028line2\u2029",
    }
    encoded = _safe_json_for_script(payload)
    assert "</script>" not in encoded
    assert "<!--" not in encoded
    assert "<" not in encoded
    assert ">" not in encoded
    assert "&" not in encoded
    assert "\u2028" not in encoded
    assert "\u2029" not in encoded
    # Still valid JSON that round-trips identically
    assert json.loads(encoded) == payload


def test_single_pass_template_prevents_placeholder_injection_xss():
    """A document_type containing '__BUNDLE_JSON__' must NOT expand raw bundle JSON into HTML body."""
    xss_payload = "<img src=x onerror=alert(1)>"
    report = {
        "document_type": "Report __BUNDLE_JSON__",
        "rubric_version": "1.0",
        "timestamp": "2026-01-01T00:00:00Z",
        "total_fields": 1,
        "accepted_field_count": 1,
        "contested_field_count": 0,
        "rejected_field_count": 0,
        "quorum_metadata": {"requested_judges": 1, "successful_judges": 1},
        "candidate_extraction": {"evil_field": xss_payload},
        "accepted_payload": {"evil_field": xss_payload},
        "consensus_breakdown": {
            "evil_field": {
                "agreement_count": 1,
                "total_judges": 1,
                "agreement_ratio": "1/1 (100%)",
                "status": "UNANIMOUS_PASS",
                "confidence_band": "Unanimous Pass (1/1)",
                "routing_action": "Auto-Accept",
            }
        },
        "exceptions": [],
        "audit_trail": [],
        "judge_reports": [],
    }
    html_out = _build_html_template(
        report=report,
        doc_b64="",
        mime_type="application/pdf",
        doc_filename="test.pdf",
        doc_path_hint="test.pdf",
        rubric={},
        system_theme="light",
        available_models=["gemini-3.8-flash"],
    )
    assert xss_payload not in html_out
    assert "<title>Report __BUNDLE_JSON__ -- Multi-Agent PDF Extraction & Consensus Evaluator</title>" in html_out


def test_dashboard_escapes_bbox_and_sanitizes_svg_or_malicious_mime_type():
    report = {
        "document_type": "ScanDoc",
        "consensus_breakdown": {},
        "judge_reports": [],
    }
    rubric = {
        "extraction_criteria": [
            {
                "field_name": "comb_id",
                "bounding_box": ['<img src=x onerror=alert(1)>', 0.1, 0.2, 0.3],
                "syntactic_rules": {"type": "string", "required": True},
                "semantic_grounding_rules": {"source_section": "HEADER"},
            }
        ]
    }
    html_svg = _build_html_template(
        report=report,
        doc_b64="PHN2ZyBvbmxvYWQ9YWxlcnQoMSk+PC9zdmc+",
        mime_type="image/svg+xml",
        doc_filename="evil.svg",
        doc_path_hint="evil.svg",
        rubric=rubric,
        system_theme="light",
        available_models=["gemini-3.8-flash"],
    )
    assert "<img src=x onerror=alert(1)>" not in html_svg
    assert "data:image/svg+xml" not in html_svg
    assert "bbox.map(escHtml).join" in html_svg

    html_attr_break = _build_html_template(
        report=report,
        doc_b64="AAAA",
        mime_type='image/png" onload="alert(1)',
        doc_filename="x.png",
        doc_path_hint="x.png",
        rubric={},
        system_theme="light",
        available_models=["gemini-3.8-flash"],
    )
    assert 'onload="alert(1)' not in html_attr_break


def test_omitted_judge_evaluation_is_not_fabricated_as_pass():
    """If judge_1 omits f1 while judges 2..5 pass f1, judge_1 must render FAIL/MISSING_VALUE, not PASS."""
    report = {
        "consensus_breakdown": {
            "f1": {
                "agreement_count": 4,
                "total_judges": 5,
                "agreement_ratio": "4/5 (80%)",
                "status": "MAJORITY_PASS",
            }
        },
        "judge_reports": [
            {
                "judge_id": "judge_1",
                "error": None,
                "evaluations": [
                    {
                        "field_name": "other_field",
                        "syntactic_check": "PASS",
                        "grounding_check": "PASS",
                        "verdict": "PASS",
                        "failure_mode": "NONE",
                        "justification": "ok",
                    }
                ],
            },
            *[
                {
                    "judge_id": f"judge_{i}",
                    "error": None,
                    "evaluations": [
                        {
                            "field_name": "f1",
                            "syntactic_check": "PASS",
                            "grounding_check": "PASS",
                            "verdict": "PASS",
                            "failure_mode": "NONE",
                            "justification": "Verified f1.",
                        }
                    ],
                }
                for i in range(2, 6)
            ],
        ],
    }

    table_html = _render_judge_matrix_table_html(report, requested_judges=5)
    j1_cell = re.search(
        r'data-field="f1" data-judge="1">.*?</td>',
        table_html,
    )
    assert j1_cell is not None
    assert "FAIL" in j1_cell.group(0)
    assert "MISSING_VALUE" in j1_cell.group(0)
    assert ">PASS<" not in j1_cell.group(0)

    # Judge 2 should still render PASS
    j2_cell = re.search(r'data-field="f1" data-judge="2">.*?</td>', table_html)
    assert j2_cell is not None
    assert ">PASS<" in j2_cell.group(0)


def test_dashboard_js_guards_zero_quorum_state_replacement_url_origin_and_shell_quoting():
    report = {
        "document_type": "ZeroQuorumDoc",
        "quorum_metadata": {"requested_judges": 5, "successful_judges": 0},
        "consensus_breakdown": {
            "f1": {
                "agreement_count": 0,
                "total_judges": 0,
                "agreement_ratio": "0/0 (0%)",
                "status": "REJECTED",
            }
        },
        "judge_reports": [],
    }
    html_out = _build_html_template(
        report=report,
        doc_b64="",
        mime_type="application/pdf",
        doc_filename="intake; touch pwn.pdf",
        doc_path_hint="intake; touch pwn.pdf",
        rubric={},
        system_theme="light",
        available_models=["gemini-3.8-flash"],
    )

    # 1. No falsy `total_judges || 5` turning 0/0 into 0/5
    assert "c.total_judges || 5" not in html_out
    assert "c.total_judges ?? 0" in html_out

    # 2. Same-origin validation for ?report= and ?sse=
    assert "resolveSafeSameOriginUrl" in html_out
    assert "parsed.origin !== window.location.origin" in html_out

    # 3. updateDashboardState replaces STATE.report by default instead of shallow-merging stale keys
    assert "STATE.report = patch.mergeReport ? { ...STATE.report, ...patch.report } : { ...patch.report };" in html_out

    # 4. Command builder quotes arguments via shellQuote
    assert "function shellQuote(" in html_out
    assert "${shellQuote(docArg)}" in html_out
    assert "${shellQuote(extModel)}" in html_out
    assert "${shellQuote(jdgModel)}" in html_out

    # 5. Missing judge reports render N/A instead of fabricated PASS
    assert "NO_REPORT" in html_out
    assert "j <= Number(c.agreement_count" not in html_out


def test_dashboard_escapes_thinking_budget_and_shipped_html_has_security_guards():
    from pathlib import Path

    xss_budget = '"><script>alert(1)</script>'
    html_out = _build_html_template(
        report={
            "document_type": "BudgetTest",
            "thinking_budget": xss_budget,
            "consensus_breakdown": {},
            "judge_reports": [],
        },
        doc_b64="",
        mime_type="application/pdf",
        doc_filename="test.pdf",
        doc_path_hint="test.pdf",
        rubric={},
        system_theme="light",
        available_models=["gemini-3.8-flash"],
    )
    assert xss_budget not in html_out
    assert "&quot;&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in html_out

    shipped = (Path(__file__).resolve().parent.parent / "dashboard.html").read_text(
        encoding="utf-8"
    )
    assert "resolveSafeSameOriginUrl" in shipped
    assert "SAFE_IMAGE_MIMES" in shipped
    assert "shellQuote" in shipped
    assert "bbox.map(escHtml).join" in shipped
    assert "fetch(reportUrl)" not in shipped
    assert "new EventSource(sseUrl)" not in shipped
    assert 'bbox.join(", ")' not in shipped
    assert "j <= Number(c.agreement_count" not in shipped


def test_dashboard_detect_host_theme_handles_missing_home_and_renders_a11y_and_guards(monkeypatch):
    from pathlib import Path
    from pdf_consensus_evaluator.dashboard_generator import _detect_host_system_theme

    monkeypatch.delenv("SYSTEM_THEME", raising=False)
    monkeypatch.delenv("GTK_THEME", raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: (_ for _ in ()).throw(RuntimeError("no home"))))
    assert _detect_host_system_theme() == "light"

    # Partial report with None counts must not crash template rendering
    html_out = _build_html_template(
        report={
            "document_type": "PartialDoc",
            "total_fields": None,
            "accepted_field_count": None,
            "contested_field_count": None,
            "rejected_field_count": None,
            "quorum_metadata": {"requested_judges": None, "successful_judges": None},
            "audit_trail": [{"field_name": "f1", "agreement_count": None, "total_judges": None}],
            "consensus_breakdown": {},
            "judge_reports": [],
        },
        doc_b64="",
        mime_type="application/pdf",
        doc_filename="test.pdf",
        doc_path_hint="test.pdf",
        rubric={},
        system_theme="light",
        available_models=["gemini-3.8-flash"],
    )
    assert 'aria-controls="tab-pdf-rubric"' in html_out
    assert 'aria-labelledby="nav-tab-1"' in html_out
    assert 'id="consensus-quorum-label"' in html_out
    assert "updateNodeMapHover()" in html_out
    assert "fallbackCopyText(" in html_out
    assert "isPlainObject(" in html_out
    assert "STATE.pdf.loadSeq" in html_out

