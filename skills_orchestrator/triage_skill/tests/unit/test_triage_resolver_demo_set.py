"""
tests for deterministic triage routing with demo_set_a case-level expected flags.

These tests simulate what the LLM *should* extract from each real private case
and verify the deterministic resolver routes to the correct SA set.

No LLM calls — purely deterministic.
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

from skills_orchestrator.triage_skill.scripts.triage_resolver import resolve_triage_agents


# ── Expected triage flags per demo_set_a case (ground truth from clinical review) ──

DEMO_BATCH_TRIAGE_GROUND_TRUTH = {
    "DEMO_PATIENT_D": {
        "description": "Lung cancer, post-craniotomy recurrence, 12mm nodule, no midline shift, no NGS data",
        "flags": {
            "has_cns_metastases": True,
            "primary_tumor_known": True,
            "has_mass_effect_or_hydrocephalus": False,  # 中线结构居中, 脑室正常
            "needs_molecular_testing": True,  # No NGS/molecular testing reported, only IHC
            "has_known_actionable_biomarker": False,
        },
        "expected_agents": sorted([
            "imaging-specialist",
            "radiation-oncology-specialist",
            "primary-oncology-specialist",
            "molecular-pathology-specialist",
        ]),
    },
    "DEMO_PATIENT_B": {
        "description": "Lung adenocarcinoma, post-craniotomy recurrence, left ventricle compressed, mild right shift",
        "flags": {
            "has_cns_metastases": True,
            "primary_tumor_known": True,
            "has_mass_effect_or_hydrocephalus": True,  # 左侧脑室受压变形, 中线轻度右偏
            "needs_molecular_testing": False,  # Icotinib ongoing (EGFR inhibitor), no request for retesting
            "has_known_actionable_biomarker": False,  # No explicit EGFR/ALK result mentioned, only icotinib treatment
        },
        "expected_agents": sorted([
            "imaging-specialist",
            "radiation-oncology-specialist",
            "neurosurgery-specialist",
            "primary-oncology-specialist",
        ]),
    },
    "DEMO_PATIENT_E": {
        "description": "Melanoma (cervical) with single brain met, no midline shift, no molecular data",
        "flags": {
            "has_cns_metastases": True,
            "primary_tumor_known": True,  # Malignant melanoma confirmed
            "has_mass_effect_or_hydrocephalus": False,  # 中线结构居中, 脑室未见明显异常
            "needs_molecular_testing": True,  # No BRAF or other molecular testing mentioned
            "has_known_actionable_biomarker": False,
        },
        "expected_agents": sorted([
            "imaging-specialist",
            "radiation-oncology-specialist",
            "primary-oncology-specialist",
            "molecular-pathology-specialist",
        ]),
    },
    "DEMO_PATIENT_A": {
        "description": "Colorectal cancer, multi-lesion brain mets, post-craniotomy, midline shift right, KRAS G12V",
        "flags": {
            "has_cns_metastases": True,
            "primary_tumor_known": True,
            "has_mass_effect_or_hydrocephalus": True,  # 中线结构右移, 左侧脑室受压变形
            "needs_molecular_testing": False,
            "has_known_actionable_biomarker": True,  # KRAS G12V
        },
        "expected_agents": sorted([
            "imaging-specialist",
            "radiation-oncology-specialist",
            "neurosurgery-specialist",
            "primary-oncology-specialist",
            "molecular-pathology-specialist",
        ]),
    },
    "DEMO_PATIENT_F": {
        "description": "Gastric/GEJ cancer, multi-lesion brain mets, 4th ventricle compressed, HER2 1+, MSS",
        "flags": {
            "has_cns_metastases": True,
            "primary_tumor_known": True,
            "has_mass_effect_or_hydrocephalus": True,  # 四脑室受压变形
            "needs_molecular_testing": False,
            "has_known_actionable_biomarker": False,  # HER2(1+) is negative; MSS = not MSI-H
        },
        "expected_agents": sorted([
            "imaging-specialist",
            "radiation-oncology-specialist",
            "neurosurgery-specialist",
            "primary-oncology-specialist",
        ]),
    },
    "DEMO_PATIENT_C": {
        "description": "Lung adenocarcinoma, EGFR exon19 + T790M, brain mets",
        "flags": {
            "has_cns_metastases": True,
            "primary_tumor_known": True,
            "has_mass_effect_or_hydrocephalus": False,
            "needs_molecular_testing": False,
            "has_known_actionable_biomarker": True,  # EGFR exon19, T790M
        },
        "expected_agents": sorted([
            "imaging-specialist",
            "radiation-oncology-specialist",
            "primary-oncology-specialist",
            "molecular-pathology-specialist",
        ]),
    },
    "DEMO_PATIENT_G": {
        "description": "Lung cancer, MET amplification + MET fusion, brain mets",
        "flags": {
            "has_cns_metastases": True,
            "primary_tumor_known": True,
            "has_mass_effect_or_hydrocephalus": False,
            "needs_molecular_testing": False,
            "has_known_actionable_biomarker": True,  # MET amplification, MET fusion
        },
        "expected_agents": sorted([
            "imaging-specialist",
            "radiation-oncology-specialist",
            "primary-oncology-specialist",
            "molecular-pathology-specialist",
        ]),
    },
    "DEMO_PATIENT_H": {
        "description": "Breast cancer, HER2 3+, brain mets",
        "flags": {
            "has_cns_metastases": True,
            "primary_tumor_known": True,
            "has_mass_effect_or_hydrocephalus": False,
            "needs_molecular_testing": False,
            "has_known_actionable_biomarker": True,  # HER2(3+)
        },
        "expected_agents": sorted([
            "imaging-specialist",
            "radiation-oncology-specialist",
            "primary-oncology-specialist",
            "molecular-pathology-specialist",
        ]),
    },
    "DEMO_PATIENT_I": {
        "description": "Lung adenocarcinoma, GNAS R201C, MYC amplification, CDKN2A loss, STK11 frameshift",
        "flags": {
            "has_cns_metastases": True,
            "primary_tumor_known": True,
            "has_mass_effect_or_hydrocephalus": False,
            "needs_molecular_testing": False,
            "has_known_actionable_biomarker": True,  # Multiple molecular findings
        },
        "expected_agents": sorted([
            "imaging-specialist",
            "radiation-oncology-specialist",
            "primary-oncology-specialist",
            "molecular-pathology-specialist",
        ]),
    },
}


@pytest.mark.parametrize(
    "case_id",
    list(DEMO_BATCH_TRIAGE_GROUND_TRUTH.keys()),
    ids=[f"DemoBatch-{c}" for c in DEMO_BATCH_TRIAGE_GROUND_TRUTH.keys()],
)
def test_resolver_routes_correctly_for_demo_set_case(case_id: str):
    """Given expected triage flags from demo_set_a case, resolver produces correct SA list."""
    ground = DEMO_BATCH_TRIAGE_GROUND_TRUTH[case_id]
    agents = resolve_triage_agents(ground["flags"])
    assert agents == ground["expected_agents"], (
        f"Case {case_id} ({ground['description']}): "
        f"expected {ground['expected_agents']}, got {agents}"
    )


# ── Cross-case invariants ──


def test_all_demo_set_cases_include_imaging():
    """Every brain metastases case must always route to imaging-specialist."""
    for case_id, ground in DEMO_BATCH_TRIAGE_GROUND_TRUTH.items():
        agents = resolve_triage_agents(ground["flags"])
        assert "imaging-specialist" in agents, f"Case {case_id} missing imaging-specialist"


def test_all_cns_positive_demo_set_cases_include_radiation():
    """Every case with has_cns_metastases=True must include radiation-oncology-specialist."""
    for case_id, ground in DEMO_BATCH_TRIAGE_GROUND_TRUTH.items():
        if ground["flags"].get("has_cns_metastases"):
            agents = resolve_triage_agents(ground["flags"])
            assert "radiation-oncology-specialist" in agents, (
                f"Case {case_id} has CNS mets but missing radiation-oncology-specialist"
            )


def test_mass_effect_cases_always_include_neurosurgery():
    """Cases with mass effect/hydrocephalus must route to neurosurgery-specialist."""
    mass_effect_cases = [
        c for c, g in DEMO_BATCH_TRIAGE_GROUND_TRUTH.items()
        if g["flags"].get("has_mass_effect_or_hydrocephalus")
    ]
    assert len(mass_effect_cases) >= 3, "Need at least 3 mass effect cases in test data"
    for case_id in mass_effect_cases:
        agents = resolve_triage_agents(DEMO_BATCH_TRIAGE_GROUND_TRUTH[case_id]["flags"])
        assert "neurosurgery-specialist" in agents, (
            f"Case {case_id} has mass effect but missing neurosurgery-specialist"
        )


def test_actionable_biomarker_cases_include_molecular():
    """Cases with known actionable biomarkers must route to molecular-pathology-specialist."""
    biomarker_cases = [
        c for c, g in DEMO_BATCH_TRIAGE_GROUND_TRUTH.items()
        if g["flags"].get("has_known_actionable_biomarker")
    ]
    assert len(biomarker_cases) >= 4, "Need at least 4 actionable biomarker cases"
    for case_id in biomarker_cases:
        agents = resolve_triage_agents(DEMO_BATCH_TRIAGE_GROUND_TRUTH[case_id]["flags"])
        assert "molecular-pathology-specialist" in agents, (
            f"Case {case_id} has actionable biomarker but missing molecular-pathology-specialist"
        )
