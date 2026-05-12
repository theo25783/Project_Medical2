import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.compliance import check_compliance


def test_allergy_block():
    result = check_compliance(["aspirin"], [], ["aspirin"])
    blocked = [r for r in result if r["action"] == "block"]
    assert len(blocked) > 0


def test_no_issues():
    result = check_compliance(["metformin"], [], [])
    blocked = [r for r in result if r["action"] == "block"]
    assert len(blocked) == 0


def test_anticoagulant_combination_warning():
    result = check_compliance(["warfarin", "aspirin"], [], [])
    warnings = [r for r in result if r["rule_id"] == "anticoagulant_combination"]
    assert len(warnings) > 0
