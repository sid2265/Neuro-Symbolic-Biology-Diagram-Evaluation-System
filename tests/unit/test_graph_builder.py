
"""Unit tests for scene graph construction."""

import pytest
from pydantic import ValidationError
from typing import Any, cast

from biodiagram.representation.graph_builder import build_scene_graph


@pytest.fixture
def sample_detections():
    return [
        {
            "node_id": "node_1",
            "element_type": "  Nucleus ",
            "label": "  Nucleus   ",
            "x": 100.0,
            "y": 120.0,
            "width": 40.0,
            "height": 30.0,
            "confidence": 0.95,
        },
        {
            "node_id": "node_2",
            "element_type": " Cytoplasm ",
            "label": None,
            "x": 200.0,
            "y": 150.0,
            "width": 80.0,
            "height": 60.0,
            "confidence": 0.90,
        },
    ]


def test_build_scene_graph_creates_nodes(sample_detections):
    graph = build_scene_graph(sample_detections)

    assert len(graph.nodes) == 2
    assert graph.nodes[0].node_id == "node_1"
    assert graph.nodes[1].node_id == "node_2"


def test_entity_type_is_normalized(sample_detections):
    graph = build_scene_graph(sample_detections)

    assert graph.nodes[0].element_type == "nucleus"
    assert graph.nodes[1].element_type == "cytoplasm"


def test_node_label_whitespace_is_cleaned(sample_detections):
    graph = build_scene_graph(sample_detections)

    assert graph.nodes[0].label == "Nucleus"
    assert graph.nodes[1].label is None


def test_node_coordinates_are_preserved(sample_detections):
    graph = build_scene_graph(sample_detections)

    assert graph.nodes[0].x == 100.0
    assert graph.nodes[0].y == 120.0
    assert graph.nodes[0].width == 40.0
    assert graph.nodes[0].height == 30.0


def test_node_confidence_is_preserved(sample_detections):
    graph = build_scene_graph(sample_detections)

    assert graph.nodes[0].confidence == 0.95
    assert graph.nodes[1].confidence == 0.90


def test_node_id_is_generated_when_missing():
    detections = [
        {
            "element_type": "Cell",
            "x": 10.0,
            "y": 20.0,
        }
    ]

    graph = build_scene_graph(detections)

    assert graph.nodes[0].node_id == "node_1"
    assert graph.nodes[0].element_type == "cell"


def test_generated_node_ids_are_unique():
    detections = [
        {
            "node_id": "node_1",
            "element_type": "Cell",
            "x": 10.0,
            "y": 20.0,
        },
        {
            "element_type": "Nucleus",
            "x": 30.0,
            "y": 40.0,
        },
    ]

    graph = build_scene_graph(detections)

    ids = [node.node_id for node in graph.nodes]

    assert len(ids) == len(set(ids))
    assert ids[0] == "node_1"
    assert ids[1] == "node_2"


def test_duplicate_node_id_raises_error():
    detections = [
        {
            "node_id": "same_id",
            "element_type": "Cell",
            "x": 10.0,
            "y": 20.0,
        },
        {
            "node_id": "same_id",
            "element_type": "Nucleus",
            "x": 30.0,
            "y": 40.0,
        },
    ]

    with pytest.raises(ValueError, match="Duplicate node ID"):
        build_scene_graph(detections)


def test_missing_element_type_raises_error():
    detections = [
        {
            "x": 10.0,
            "y": 20.0,
        }
    ]

    with pytest.raises(ValueError, match="element_type"):
        build_scene_graph(detections)


def test_empty_element_type_raises_error():
    detections = [
        {
            "element_type": "   ",
            "x": 10.0,
            "y": 20.0,
        }
    ]

    with pytest.raises(ValueError, match="element_type"):
        build_scene_graph(detections)


def test_non_mapping_detection_raises_error():
    # Intentionally invalid input for runtime validation.
    detections = cast(Any, ["Cell"])

    with pytest.raises(ValueError, match="mapping"):
        build_scene_graph(detections)


def test_build_scene_graph_creates_edges():
    detections = [
        {
            "node_id": "node_1",
            "element_type": "Cell",
            "x": 10.0,
            "y": 20.0,
        },
        {
            "node_id": "node_2",
            "element_type": "Nucleus",
            "x": 30.0,
            "y": 40.0,
        },
    ]

    relationships = [
        {
            "source_node_id": "node_1",
            "target_node_id": "node_2",
            "relation_type": "  CONTAINS ",
            "confidence": 0.95,
        }
    ]

    graph = build_scene_graph(
        detections,
        relationships=relationships,
    )

    assert len(graph.edges) == 1

    edge = graph.edges[0]

    assert edge.edge_id == "edge_1"
    assert edge.source_node_id == "node_1"
    assert edge.target_node_id == "node_2"
    assert edge.relation_type == "contains"
    assert edge.confidence == 0.95


def test_unknown_source_node_raises_error():
    detections = [
        {
            "node_id": "node_1",
            "element_type": "Cell",
            "x": 10.0,
            "y": 20.0,
        }
    ]

    relationships = [
        {
            "source_node_id": "unknown",
            "target_node_id": "node_1",
            "relation_type": "contains",
        }
    ]

    with pytest.raises(ValueError, match="Unknown source node"):
        build_scene_graph(
            detections,
            relationships=relationships,
        )


def test_unknown_target_node_raises_error():
    detections = [
        {
            "node_id": "node_1",
            "element_type": "Cell",
            "x": 10.0,
            "y": 20.0,
        }
    ]

    relationships = [
        {
            "source_node_id": "node_1",
            "target_node_id": "unknown",
            "relation_type": "contains",
        }
    ]

    with pytest.raises(ValueError, match="Unknown target node"):
        build_scene_graph(
            detections,
            relationships=relationships,
        )


def test_missing_relation_type_raises_error():
    detections = [
        {
            "node_id": "node_1",
            "element_type": "Cell",
            "x": 10.0,
            "y": 20.0,
        },
        {
            "node_id": "node_2",
            "element_type": "Nucleus",
            "x": 30.0,
            "y": 40.0,
        },
    ]

    relationships = [
        {
            "source_node_id": "node_1",
            "target_node_id": "node_2",
            "relation_type": " ",
        }
    ]

    with pytest.raises(ValueError, match="relation_type"):
        build_scene_graph(
            detections,
            relationships=relationships,
        )


def test_build_scene_graph_creates_labels():
    labels = [
        {
            "text": "  Nucleus   ",
            "x": 100.0,
            "y": 120.0,
            "confidence": 0.98,
        }
    ]

    graph = build_scene_graph(
        detections=[],
        labels=labels,
    )

    assert len(graph.labels) == 1
    assert graph.labels[0].label_id == "label_1"
    assert graph.labels[0].text == "Nucleus"
    assert graph.labels[0].x == 100.0
    assert graph.labels[0].y == 120.0


def test_empty_label_text_raises_error():
    labels = [
        {
            "text": "   ",
            "x": 100.0,
            "y": 120.0,
        }
    ]

    with pytest.raises(ValueError, match="valid text"):
        build_scene_graph(
            detections=[],
            labels=labels,
        )


def test_duplicate_label_id_raises_error():
    labels = [
        {
            "label_id": "label_1",
            "text": "Nucleus",
            "x": 10.0,
            "y": 20.0,
        },
        {
            "label_id": "label_1",
            "text": "Cell",
            "x": 30.0,
            "y": 40.0,
        },
    ]

    with pytest.raises(ValueError, match="Duplicate label ID"):
        build_scene_graph(
            detections=[],
            labels=labels,
        )


def test_empty_graph_is_valid():
    graph = build_scene_graph([])

    assert graph.nodes == []
    assert graph.edges == []
    assert graph.labels == []


def test_invalid_confidence_is_rejected():
    detections = [
        {
            "element_type": "Cell",
            "x": 10.0,
            "y": 20.0,
            "confidence": 1.5,
        }
    ]

    with pytest.raises(ValidationError):
        build_scene_graph(detections)
