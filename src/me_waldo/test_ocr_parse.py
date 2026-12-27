"""Unit tests for ocr_labels.parse_ocr_response() on Waldo, ME glm-ocr outputs.

Tests passing behaviors today and documents known bugs in the read-only
ocr_labels.py with strict xfail markers so regressions and unfixed bugs
are both clearly visible.
"""
from __future__ import annotations
import os
import sys
import pytest

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from ocr_labels import parse_ocr_response


# ---------------------------------------------------------------------------
# Passing cases: normal, decimal, rotated, tight, circled, JSON-fenced
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,exp_lot,exp_acres", [
    ("53\n39 AC", "53", 39.0),
    ("42\n7.39 AC", "42", 7.39),
    ("53\n39 AC.", "53", 39.0),
    ("34.2\n134.1AC", "34.2", 134.1),
    ("36.3\n8.49AC", "36.3", 8.49),
    ("3AC 22.10", "22.10", 3.0),
    ("22.10\n3 AC", "22.10", 3.0),
    ("4\n1.85AC", "4", 1.85),
    ("95.1\n2.04AC", "95.1", 2.04),
    ("95.1\n2.04AC\n95.2", "95.1", 2.04),
    ("22-11\n2.17AC", "22-11", 2.17),
    ("22-11\n2.17AC\n22.2", "22-11", 2.17),
    ("23.6 A\n4.2 AC", "23.6", 4.2),
    ("36.3 ①\n8.49AC", "36.3", 8.49),
    ("SHOREY CEMETERY", None, None),
    ("IN CONTENTION", None, None),
    ("", None, None),
    ("   \n  ", None, None),
    (None, None, None),
    ('{"lot": "53", "acres": 39, "raw": "53\\n39 AC"}', "53", 39.0),
    ('```json\n{\n    "lot": "22.10",\n    "acres": 3.0,\n    "raw": "3AC 22.10"\n}\n```', "22.10", 3.0),
    ('{"lot": "42", "acres": "7.39", "raw": "42\\n7.39 AC"}', "42", 7.39),
    ('{"lot": "95.1", "acres": null, "raw": "95.1"}', "95.1", None),
    ("2.04AC", None, 2.04),
    ("59.1\n275'\n2 AC.\n315'", "59.1", 2.0),
    ("ROUTE 137\n94.1\n6 AC", "94.1", 6.0),
    ("50' R/W\n26\n40 AC", "26", 40.0),
    ("KENDALL\nROAD\n22\n10.56 AC", "22", 10.56),
])
def test_parse_known_working(raw, exp_lot, exp_acres):
    lot, acres, _ = parse_ocr_response(raw)
    assert lot == exp_lot
    if exp_acres is None:
        assert acres is None
    else:
        assert acres == pytest.approx(exp_acres)


# ---------------------------------------------------------------------------
# Previously broken cases fixed in ocr_labels.py v2
# ---------------------------------------------------------------------------

def test_no_parcel_56_plain_text():
    lot, acres, _ = parse_ocr_response("NO PARCEL 56")
    assert lot is None and acres is None


def test_json_null_fallthrough_no_parcel():
    lot, acres, _ = parse_ocr_response('{"lot": null, "acres": null, "raw": "NO PARCEL 56"}')
    assert lot is None and acres is None


def test_json_acres_string_with_units():
    lot, acres, _ = parse_ocr_response('{"lot": "53", "acres": "39 AC"}')
    assert (lot, acres) == ("53", 39.0)


@pytest.mark.xfail(strict=True, reason="Unquoted JSON float 22.10 loses trailing zero via json.loads -> '22.1'")
def test_bug_json_unquoted_lot_trailing_zero():
    lot, acres, _ = parse_ocr_response('{"lot": 22.10, "acres": 3.0}')
    assert (lot, acres) == ("22.10", 3.0)


def test_hyphenated_lot_fallback():
    lot, acres, _ = parse_ocr_response("42-1 (dev) 2 AC")
    assert (lot, acres) == ("42-1", 2.0)


def test_dotted_lot_matching_acres_integer_kept():
    lot, acres, _ = parse_ocr_response("39.1 note\n39 AC")
    assert (lot, acres) == ("39.1", 39.0)


def test_route_number_filtered():
    lot, acres, _ = parse_ocr_response("ROUTE 137\n94.1 (A)\n6 AC")
    assert (lot, acres) == ("94.1", 6.0)


def test_rw_dimension_filtered():
    lot, acres, _ = parse_ocr_response("50' R/W\n26 (A)\n40 AC")
    assert (lot, acres) == ("26", 40.0)


def test_scaled_dimension_before_lot():
    lot, acres, _ = parse_ocr_response("315'\n59.1 (old)\n2 AC")
    assert (lot, acres) == ("59.1", 2.0)


def test_comma_acres():
    lot, acres, _ = parse_ocr_response("10\n1,234 AC")
    assert (lot, acres) == ("10", 1234.0)


def test_dotted_ac_unit():
    lot, acres, _ = parse_ocr_response("42\n7.39 A.C.")
    assert (lot, acres) == ("42", 7.39)


def test_glm_html_table_fused_output():
    raw = '<table border="1"><tr><td>$\\textcircled{1}$</td><td>36.38.49AC</td></tr></table>'
    lot, acres, _ = parse_ocr_response(raw)
    assert (lot, acres) == ("36.3", 8.49)


def test_glm_fused_lot_and_acres_with_hint():
    lot, acres, _ = parse_ocr_response("41.85AC", hint_acres=1.85)
    assert (lot, acres) == ("4", 1.85)


@pytest.mark.xfail(strict=True, reason="Real glm-ocr LaTeX fraction output from tight crop is not unwrapped")
def test_bug_glm_latex_fraction():
    raw = "$$\n\\frac {2 2 - 1 1}{2 . 1 7 A C}\n$$"
    lot, acres, _ = parse_ocr_response(raw)
    assert (lot, acres) == ("22-11", 2.17)


@pytest.mark.xfail(strict=True, reason="Greedy JSON regex r'\\{.*\\}' fails on two JSON objects")
def test_bug_multiple_json_objects():
    raw = '{"lot": "53", "acres": 39}\n{"lot": "54", "acres": 48}'
    lot, acres, _ = parse_ocr_response(raw)
    assert (lot, acres) == ("53", 39.0)


def test_prompt_echo_12_34_ignored():
    raw = '```json\n{\n    "lot": "53",\n    "acres": 12.34,\n    "raw": ""\n}\n```'
    lot, acres, _ = parse_ocr_response(raw)
    assert acres != 12.34
