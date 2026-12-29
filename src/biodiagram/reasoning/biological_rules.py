
"""
BioDiagramAI Initial Biological Rules.

Defines biological rules based on the global biological ontology.

This module:
- Uses existing ontology entity and relation IDs.
- Represents verified biological facts as rule definitions.
- Preserves biological context and qualifiers.
- Does not implement teacher assessment or scoring.
- Does not depend on the future rule engine.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


BIOLOGICAL_RULES: list[dict[str, Any]] = [
    {
        "id": "rule.cell_membrane_surrounds_cell",
        "name": "Cell Membrane Surrounds Cell",
        "description": (
            "The cell membrane forms the boundary surrounding a cell."
        ),
        "rule_type": "biological",
        "status": "verified",
        "scope": "general",
        "ontology_fact_id": "fact.cell_membrane_surrounds_cell",
        "expected_fact": {
            "subject": "bio.cell_membrane",
            "predicate": "rel.surrounds",
            "object": "bio.cell",
        },
        "qualifiers": [
            (
                "In plant cells, the cell wall is located outside "
                "the cell membrane."
            )
        ],
    },
    {
        "id": "rule.nucleus_contains_dna",
        "name": "Nucleus Contains DNA",
        "description": (
            "The nucleus of a typical eukaryotic cell contains "
            "most of its DNA."
        ),
        "rule_type": "biological",
        "status": "verified",
        "scope": "general",
        "ontology_fact_id": "fact.nucleus_contains_dna",
        "expected_fact": {
            "subject": "bio.nucleus",
            "predicate": "rel.contains",
            "object": "bio.dna",
        },
        "qualifiers": [
            (
                "Most eukaryotic cellular DNA is nuclear; "
                "mitochondria and chloroplasts also contain DNA."
            )
        ],
    },
    {
        "id": "rule.ribosome_protein_synthesis",
        "name": "Ribosome Participates in Protein Synthesis",
        "description": (
            "Ribosomes are the structures where translation "
            "and protein synthesis occur."
        ),
        "rule_type": "biological",
        "status": "verified",
        "scope": "general",
        "ontology_fact_id": "fact.ribosome_performs_protein_synthesis",
        "expected_fact": {
            "subject": "bio.ribosome",
            "predicate": "rel.participates_in",
            "object": "bio.protein_synthesis",
        },
        "qualifiers": [
            (
                "Ribosomes perform translation, a central step "
                "in protein synthesis."
            )
        ],
    },
    {
        "id": "rule.chloroplast_photosynthesis",
        "name": "Chloroplast Participates in Photosynthesis",
        "description": (
            "Chloroplasts are principal sites of photosynthesis "
            "in plants and many algae."
        ),
        "rule_type": "biological",
        "status": "verified",
        "scope": "category_specific",
        "ontology_fact_id": "fact.chloroplast_performs_photosynthesis",
        "expected_fact": {
            "subject": "bio.chloroplast",
            "predicate": "rel.participates_in",
            "object": "bio.photosynthesis",
        },
        "qualifiers": [
            (
                "Not every plant cell contains chloroplasts. "
                "Photosynthesis occurs in photosynthetic cells."
            )
        ],
    },
    {
        "id": "rule.mitochondrion_cellular_respiration",
        "name": "Mitochondrion Participates in Cellular Respiration",
        "description": (
            "Mitochondria are major sites of aerobic cellular "
            "respiration in eukaryotic cells."
        ),
        "rule_type": "biological",
        "status": "verified",
        "scope": "general",
        "ontology_fact_id": (
            "fact.mitochondrion_participates_in_respiration"
        ),
        "expected_fact": {
            "subject": "bio.mitochondrion",
            "predicate": "rel.participates_in",
            "object": "bio.cellular_respiration",
        },
        "qualifiers": [
            (
                "Some stages of cellular respiration occur outside "
                "mitochondria, and not all cells contain mitochondria."
            )
        ],
    },
]


def get_biological_rules() -> list[dict[str, Any]]:
    """Return a copy of all initial biological rules."""
    return deepcopy(BIOLOGICAL_RULES)


def get_biological_rule(rule_id: str) -> dict[str, Any] | None:
    """Return a biological rule matching its ID, or None."""
    for rule in BIOLOGICAL_RULES:
        if rule["id"] == rule_id:
            return deepcopy(rule)

    return None


def get_rules_by_scope(scope: str) -> list[dict[str, Any]]:
    """Return copies of biological rules matching the given scope."""
    return [
        deepcopy(rule)
        for rule in BIOLOGICAL_RULES
        if rule["scope"] == scope
    ]


def get_expected_facts() -> list[dict[str, str]]:
    """Return the expected subject-predicate-object facts."""
    return [
        deepcopy(rule["expected_fact"])
        for rule in BIOLOGICAL_RULES
    ]
