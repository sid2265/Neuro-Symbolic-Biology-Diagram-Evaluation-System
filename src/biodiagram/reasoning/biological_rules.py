
"""
BioDiagramAI Biological Rules.

Defines generic and diagram-specific biological rules based on
the supplied NCERT Biology content and the global ontology.

Supported diagram categories:
    - General biology
    - Neuron
    - Stomata and epidermal tissue
    - Dicotyledonous seed
    - Binary fission
    - Hydra budding

This module:
- Uses ontology-style entity and relation identifiers.
- Represents biological constraints as structured rule definitions.
- Preserves biological context, exceptions, and qualifiers.
- Does not implement teacher assessment or scoring.
- Does not depend on the rule engine.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


BIOLOGICAL_RULES: list[dict[str, Any]] = [

    # ============================================================
    # GENERAL BIOLOGICAL RULES
    # ============================================================

    {
        "id": "rule.cell_membrane_surrounds_cell",
        "name": "Cell Membrane Surrounds Cell",
        "description": "The cell membrane forms the boundary surrounding a cell.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "general_biology",
        "scope": "general",
        "ontology_fact_id": "fact.cell_membrane_surrounds_cell",
        "expected_fact": {
            "subject": "bio.cell_membrane",
            "predicate": "rel.surrounds",
            "object": "bio.cell",
        },
        "qualifiers": [
            "In plant cells, the cell wall is located outside the cell membrane."
        ],
    },
    {
        "id": "rule.nucleus_contains_dna",
        "name": "Nucleus Contains DNA",
        "description": "The nucleus of a typical eukaryotic cell contains most of its DNA.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "general_biology",
        "scope": "general",
        "ontology_fact_id": "fact.nucleus_contains_dna",
        "expected_fact": {
            "subject": "bio.nucleus",
            "predicate": "rel.contains",
            "object": "bio.dna",
        },
        "qualifiers": [
            "Most eukaryotic cellular DNA is nuclear.",
            "Mitochondria and chloroplasts also contain DNA."
        ],
    },
    {
        "id": "rule.ribosome_protein_synthesis",
        "name": "Ribosome Participates in Protein Synthesis",
        "description": "Ribosomes are the structures where translation and protein synthesis occur.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "general_biology",
        "scope": "general",
        "ontology_fact_id": "fact.ribosome_performs_protein_synthesis",
        "expected_fact": {
            "subject": "bio.ribosome",
            "predicate": "rel.participates_in",
            "object": "bio.protein_synthesis",
        },
        "qualifiers": [
            "Ribosomes perform translation, a central step in protein synthesis."
        ],
    },
    {
        "id": "rule.chloroplast_photosynthesis",
        "name": "Chloroplast Participates in Photosynthesis",
        "description": "Chloroplasts are principal sites of photosynthesis in plants and many algae.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "general_biology",
        "scope": "category_specific",
        "ontology_fact_id": "fact.chloroplast_performs_photosynthesis",
        "expected_fact": {
            "subject": "bio.chloroplast",
            "predicate": "rel.participates_in",
            "object": "bio.photosynthesis",
        },
        "qualifiers": [
            "Not every plant cell contains chloroplasts.",
            "Photosynthesis occurs in photosynthetic cells."
        ],
    },
    {
        "id": "rule.mitochondrion_cellular_respiration",
        "name": "Mitochondrion Participates in Cellular Respiration",
        "description": "Mitochondria are major sites of aerobic cellular respiration in eukaryotic cells.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "general_biology",
        "scope": "general",
        "ontology_fact_id": "fact.mitochondrion_participates_in_respiration",
        "expected_fact": {
            "subject": "bio.mitochondrion",
            "predicate": "rel.participates_in",
            "object": "bio.cellular_respiration",
        },
        "qualifiers": [
            "Some stages of cellular respiration occur outside mitochondria.",
            "Not all cells contain mitochondria."
        ],
    },

    # ============================================================
    # NEURON: STRUCTURAL AND FUNCTIONAL UNIT OF NERVOUS SYSTEM
    # NCERT Chapter 18, supplied excerpt
    # ============================================================

    {
        "id": "rule.neuron_has_cell_body",
        "name": "Neuron Has Cell Body",
        "description": "The cell body is one of the three major structural parts of a neuron.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.neuron",
            "predicate": "rel.has_part",
            "object": "bio.neuron_cell_body",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.neuron_has_dendrites",
        "name": "Neuron Has Dendrites",
        "description": "Dendrites are major structural parts of a neuron.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.neuron",
            "predicate": "rel.has_part",
            "object": "bio.dendrite",
        },
        "qualifiers": [
            "Dendrites are short fibres that branch repeatedly."
        ],
    },
    {
        "id": "rule.neuron_has_axon",
        "name": "Neuron Has Axon",
        "description": "The axon is one of the three major structural parts of a neuron.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.neuron",
            "predicate": "rel.has_part",
            "object": "bio.axon",
        },
        "qualifiers": [
            "The axon is generally a long fibre."
        ],
    },
    {
        "id": "rule.dendrites_extend_from_cell_body",
        "name": "Dendrites Extend From Cell Body",
        "description": "Dendrites are short fibres that branch repeatedly and project out of the cell body.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.dendrite",
            "predicate": "rel.extends_from",
            "object": "bio.neuron_cell_body",
        },
        "qualifiers": [
            "Dendrites branch repeatedly."
        ],
    },
    {
        "id": "rule.neuron_cell_body_contains_nucleus",
        "name": "Neuron Cell Body Contains Nucleus",
        "description": "The neuron cell body contains cytoplasm and typical cellular organelles, including the nucleus.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.neuron_cell_body",
            "predicate": "rel.contains",
            "object": "bio.nucleus",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.nissl_granules_in_cell_body",
        "name": "Nissl Granules Occur in Cell Body",
        "description": "The neuron cell body contains granular bodies called Nissl granules.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.nissl_granules",
            "predicate": "rel.located_in",
            "object": "bio.neuron_cell_body",
        },
        "qualifiers": [
            "The supplied NCERT excerpt also states that dendrites contain Nissl granules."
        ],
    },
    {
        "id": "rule.axon_transmits_impulses_away",
        "name": "Axon Transmits Impulses Away From Cell Body",
        "description": "The axon transmits nerve impulses away from the cell body.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.axon",
            "predicate": "rel.transmits_impulses_away_from",
            "object": "bio.neuron_cell_body",
        },
        "qualifiers": [
            "The axon carries impulses towards a synapse or neuromuscular junction."
        ],
    },
    {
        "id": "rule.axon_terminates_in_synaptic_knobs",
        "name": "Axon Terminates in Synaptic Knobs",
        "description": "The terminal branches of an axon end in bulb-like structures called synaptic knobs.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.synaptic_knob",
            "predicate": "rel.part_of",
            "object": "bio.axon_terminal",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.synaptic_knobs_contain_vesicles",
        "name": "Synaptic Knobs Contain Synaptic Vesicles",
        "description": "Synaptic knobs possess synaptic vesicles containing neurotransmitters.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.synaptic_knob",
            "predicate": "rel.contains",
            "object": "bio.synaptic_vesicle",
        },
        "qualifiers": [
            "Synaptic vesicles contain chemicals called neurotransmitters."
        ],
    },
    {
        "id": "rule.schwann_cells_form_myelin_sheath",
        "name": "Schwann Cells Form Myelin Sheath",
        "description": "Schwann cells envelop myelinated nerve fibres and form a myelin sheath around the axon.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.schann_cell",
            "predicate": "rel.forms",
            "object": "bio.myelin_sheath",
        },
        "qualifiers": [
            "The supplied NCERT excerpt describes the myelin sheath around the axon."
        ],
    },
    {
        "id": "rule.myelin_sheath_surrounds_axon",
        "name": "Myelin Sheath Surrounds Axon",
        "description": "In myelinated nerve fibres, the myelin sheath surrounds the axon.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.myelin_sheath",
            "predicate": "rel.surrounds",
            "object": "bio.axon",
        },
        "qualifiers": [
            "Unmyelinated nerve fibres do not have a myelin sheath around the axon."
        ],
    },
    {
        "id": "rule.node_of_ranvier_between_myelin_sheaths",
        "name": "Nodes of Ranvier Occur Between Myelin Sheaths",
        "description": "The gaps between two adjacent myelin sheaths are called Nodes of Ranvier.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "neuron",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.node_of_ranvier",
            "predicate": "rel.located_between",
            "object": "bio.adjacent_myelin_sheaths",
        },
        "qualifiers": [],
    },

    # ============================================================
    # STOMATA AND EPIDERMAL TISSUE
    # NCERT Chapter 6, supplied excerpt
    # ============================================================

    {
        "id": "rule.epidermis_outermost_plant_covering",
        "name": "Epidermis Forms Outermost Plant Covering",
        "description": "The epidermis is the outermost layer of the primary plant body.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "stomata",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.epidermis",
            "predicate": "rel.forms_outer_covering_of",
            "object": "bio.primary_plant_body",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.guard_cells_enclose_stomatal_pore",
        "name": "Guard Cells Enclose Stomatal Pore",
        "description": "Each stoma is composed of two guard cells that enclose the stomatal pore.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "stomata",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.guard_cells",
            "predicate": "rel.enclose",
            "object": "bio.stomatal_pore",
        },
        "qualifiers": [
            "The supplied NCERT excerpt describes bean-shaped guard cells."
        ],
    },
    {
        "id": "rule.guard_cells_regulate_stomatal_pore",
        "name": "Guard Cells Regulate Stomatal Pore",
        "description": "Guard cells regulate the opening and closing of the stomatal pore.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "stomata",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.guard_cells",
            "predicate": "rel.regulates",
            "object": "bio.stomatal_pore",
        },
        "qualifiers": [
            "Stomata regulate transpiration and gaseous exchange."
        ],
    },
    {
        "id": "rule.guard_cells_contain_chloroplasts",
        "name": "Guard Cells Possess Chloroplasts",
        "description": "The supplied NCERT excerpt states that guard cells possess chloroplasts.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "stomata",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.guard_cell",
            "predicate": "rel.contains",
            "object": "bio.chloroplast",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.stomatal_apparatus_includes_guard_cells",
        "name": "Stomatal Apparatus Includes Guard Cells",
        "description": "Guard cells and surrounding subsidiary cells together form the stomatal apparatus.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "stomata",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.stomatal_apparatus",
            "predicate": "rel.includes",
            "object": "bio.guard_cells",
        },
        "qualifiers": [
            "The stomatal apparatus also includes surrounding subsidiary cells."
        ],
    },
    {
        "id": "rule.subsidiary_cells_part_of_stomatal_apparatus",
        "name": "Subsidiary Cells Part of Stomatal Apparatus",
        "description": "The surrounding subsidiary cells are part of the stomatal apparatus.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "stomata",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.subsidiary_cells",
            "predicate": "rel.part_of",
            "object": "bio.stomatal_apparatus",
        },
        "qualifiers": [],
    },

    # ============================================================
    # DICOTYLEDONOUS SEED
    # NCERT Chapter 5, supplied excerpt
    # ============================================================

    {
        "id": "rule.dicot_seed_has_seed_coat",
        "name": "Dicot Seed Has Seed Coat",
        "description": "The outermost covering of a dicotyledonous seed is the seed coat.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "dicot_seed",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.dicot_seed",
            "predicate": "rel.has_covering",
            "object": "bio.seed_coat",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.seed_coat_has_testa_and_tegmen",
        "name": "Seed Coat Has Testa and Tegmen",
        "description": "The seed coat consists of an outer testa and an inner tegmen.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "dicot_seed",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.seed_coat",
            "predicate": "rel.consists_of",
            "object": "bio.testa_and_tegmen",
        },
        "qualifiers": [
            "Testa is the outer layer.",
            "Tegmen is the inner layer."
        ],
    },
    {
        "id": "rule.hilum_marks_seed_attachment",
        "name": "Hilum Marks Seed Attachment",
        "description": "The hilum is a scar on the seed coat marking where the developing seed was attached to the fruit.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "dicot_seed",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.hilum",
            "predicate": "rel.marks_attachment_to",
            "object": "bio.fruit",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.micropyle_above_hilum",
        "name": "Micropyle Located Above Hilum",
        "description": "The micropyle is a small pore located above the hilum in the supplied NCERT seed diagram description.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "dicot_seed",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.micropyle",
            "predicate": "rel.located_above",
            "object": "bio.hilum",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.dicot_embryo_has_two_cotyledons",
        "name": "Dicot Embryo Has Two Cotyledons",
        "description": "The dicot seed embryo consists of an embryonal axis and two cotyledons.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "dicot_seed",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.dicot_embryo",
            "predicate": "rel.has",
            "object": "bio.two_cotyledons",
        },
        "qualifiers": [
            "Cotyledons are often fleshy and contain reserve food materials."
        ],
    },
    {
        "id": "rule.radicle_and_plumule_at_embryonal_axis_ends",
        "name": "Radicle and Plumule at Embryonal Axis Ends",
        "description": "The radicle and plumule are present at the two ends of the embryonal axis.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "dicot_seed",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.radicle_and_plumule",
            "predicate": "rel.located_at_ends_of",
            "object": "bio.embryonal_axis",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.endosperm_stores_food",
        "name": "Endosperm Stores Food",
        "description": "In some seeds, endosperm is a food-storing tissue formed as a result of double fertilisation.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "dicot_seed",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.endosperm",
            "predicate": "rel.stores",
            "object": "bio.reserve_food",
        },
        "qualifiers": [
            "Endosperm is present in mature seeds of some plants.",
            "Mature bean, gram, and pea seeds are described as non-endospermous in the supplied excerpt."
        ],
    },

    # ============================================================
    # BINARY FISSION
    # NCERT Chapter 7, supplied excerpt
    # ============================================================

    {
        "id": "rule.binary_fission_produces_two_daughter_cells",
        "name": "Binary Fission Produces Two Daughter Cells",
        "description": "Binary fission results in the formation of two daughter cells from a parent cell.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "binary_fission",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.parent_cell",
            "predicate": "rel.divides_into",
            "object": "bio.two_daughter_cells",
        },
        "qualifiers": [
            "The supplied NCERT excerpt describes binary fission in unicellular organisms."
        ],
    },
    {
        "id": "rule.amoeba_fission_any_plane",
        "name": "Amoeba Fission Can Occur in Any Plane",
        "description": "In Amoeba, splitting during binary fission can take place in any plane.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "binary_fission",
        "scope": "organism_specific",
        "expected_fact": {
            "subject": "bio.amoeba",
            "predicate": "rel.fission_orientation",
            "object": "bio.any_plane",
        },
        "qualifiers": [],
    },
    {
        "id": "rule.leishmania_fission_definite_orientation",
        "name": "Leishmania Fission Has Definite Orientation",
        "description": "In Leishmania, binary fission occurs in a definite orientation in relation to its structures.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "binary_fission",
        "scope": "organism_specific",
        "expected_fact": {
            "subject": "bio.leishmania",
            "predicate": "rel.fission_orientation",
            "object": "bio.definite_orientation",
        },
        "qualifiers": [
            "The supplied excerpt refers to the organism's structures when describing the orientation."
        ],
    },

    # ============================================================
    # HYDRA BUDDING
    # NCERT Chapter 7, supplied excerpt
    # ============================================================

    {
        "id": "rule.hydra_bud_develops_as_outgrowth",
        "name": "Hydra Bud Develops as Outgrowth",
        "description": "In Hydra, a bud develops as an outgrowth due to repeated cell division at a specific site.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "hydra_budding",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.hydra_bud",
            "predicate": "rel.develops_as",
            "object": "bio.outgrowth",
        },
        "qualifiers": [
            "The bud develops through repeated cell division at a specific site."
        ],
    },
    {
        "id": "rule.hydra_bud_grows_into_individual",
        "name": "Hydra Bud Grows into New Individual",
        "description": "The bud develops into a tiny individual and becomes independent when fully mature.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "hydra_budding",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.hydra_bud",
            "predicate": "rel.develops_into",
            "object": "bio.new_individual",
        },
        "qualifiers": [
            "The mature bud detaches from the parent body and becomes independent."
        ],
    },
    {
        "id": "rule.hydra_bud_detaches_from_parent",
        "name": "Mature Hydra Bud Detaches from Parent",
        "description": "A fully mature Hydra bud detaches from the parent body to become an independent individual.",
        "rule_type": "biological",
        "status": "verified",
        "diagram_type": "hydra_budding",
        "scope": "diagram_specific",
        "expected_fact": {
            "subject": "bio.hydra_bud",
            "predicate": "rel.detaches_from",
            "object": "bio.parent_hydra",
        },
        "qualifiers": [],
    },
]


# ============================================================
# RULE ACCESS FUNCTIONS
# ============================================================

def get_biological_rules() -> list[dict[str, Any]]:
    """Return a deep copy of all biological rules."""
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


def get_rules_by_diagram_type(
    diagram_type: str,
) -> list[dict[str, Any]]:
    """Return copies of rules applicable to a diagram category."""
    return [
        deepcopy(rule)
        for rule in BIOLOGICAL_RULES
        if rule["diagram_type"] == diagram_type
    ]


def get_expected_facts() -> list[dict[str, str]]:
    """Return expected subject-predicate-object facts from all rules."""
    return [
        deepcopy(rule["expected_fact"])
        for rule in BIOLOGICAL_RULES
    ]


def get_expected_facts_by_diagram_type(
    diagram_type: str,
) -> list[dict[str, str]]:
    """Return expected facts for a specific diagram category."""
    return [
        deepcopy(rule["expected_fact"])
        for rule in BIOLOGICAL_RULES
        if rule["diagram_type"] == diagram_type
    ]
