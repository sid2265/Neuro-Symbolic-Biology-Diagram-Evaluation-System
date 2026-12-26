
"""Tests for biological scene graph comparison."""

from biodiagram.representation.graph_matcher import compare_graphs


def make_node(node_id, element_type, label):
    return {
        "node_id": node_id,
        "element_type": element_type,
        "label": label,
        "x": 10.0,
        "y": 20.0,
    }


def make_edge(edge_id, source, target, relation):
    return {
        "edge_id": edge_id,
        "source_node_id": source,
        "target_node_id": target,
        "relation_type": relation,
    }


def test_identical_graphs_match():
    student = {
        "nodes": [make_node("s1", "nucleus", "Nucleus")],
        "edges": [],
    }

    reference = {
        "nodes": [make_node("r1", "nucleus", "Nucleus")],
        "edges": [],
    }

    result = compare_graphs(student, reference)

    assert result["is_identical"] is True
    assert result["matched_node_count"] == 1
    assert result["similarity"] == 1.0


def test_normalized_entity_names_match():
    student = {
        "nodes": [make_node("s1", " NUCLEUS ", "Nucleus")],
        "edges": [],
    }

    reference = {
        "nodes": [make_node("r1", "nucleus", "NUCLEUS")],
        "edges": [],
    }

    result = compare_graphs(student, reference)

    assert result["matched_node_count"] == 1
    assert result["is_identical"] is True


def test_missing_and_extra_entities():
    student = {
        "nodes": [
            make_node("s1", "nucleus", "Nucleus"),
            make_node("s2", "vacuole", "Vacuole"),
        ],
        "edges": [],
    }

    reference = {
        "nodes": [
            make_node("r1", "nucleus", "Nucleus"),
            make_node("r2", "cytoplasm", "Cytoplasm"),
        ],
        "edges": [],
    }

    result = compare_graphs(student, reference)

    assert len(result["missing_entities"]) == 1
    assert len(result["extra_entities"]) == 1
    assert result["is_identical"] is False
    assert result["similarity"] == 0.5


def test_label_mismatch_is_identified():
    student = {
        "nodes": [make_node("s1", "cell_part", "Wrong Label")],
        "edges": [],
    }

    reference = {
        "nodes": [make_node("r1", "cell_part", "Correct Label")],
        "edges": [],
    }

    result = compare_graphs(student, reference)

    assert len(result["node_mismatches"]) == 1
    assert result["is_identical"] is False


def test_relationships_are_matched():
    student = {
        "nodes": [
            make_node("s1", "nucleus", "Nucleus"),
            make_node("s2", "cell", "Cell"),
        ],
        "edges": [
            make_edge("se1", "s1", "s2", "inside")
        ],
    }

    reference = {
        "nodes": [
            make_node("r1", "nucleus", "Nucleus"),
            make_node("r2", "cell", "Cell"),
        ],
        "edges": [
            make_edge("re1", "r1", "r2", "inside")
        ],
    }

    result = compare_graphs(student, reference)

    assert result["matched_node_count"] == 2
    assert result["matched_edge_count"] == 1
    assert result["is_identical"] is True


def test_duplicate_relationships_are_handled():
    student = {
        "nodes": [
            make_node("s1", "nucleus", "Nucleus"),
            make_node("s2", "cell", "Cell"),
        ],
        "edges": [
            make_edge("se1", "s1", "s2", "inside"),
            make_edge("se2", "s1", "s2", "inside"),
        ],
    }

    reference = {
        "nodes": [
            make_node("r1", "nucleus", "Nucleus"),
            make_node("r2", "cell", "Cell"),
        ],
        "edges": [
            make_edge("re1", "r1", "r2", "inside"),
        ],
    }

    result = compare_graphs(student, reference)

    assert result["matched_edge_count"] == 1
    assert len(result["extra_edges"]) == 1
    assert result["is_identical"] is False
