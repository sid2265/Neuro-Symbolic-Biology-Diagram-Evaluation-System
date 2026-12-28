
"""Integration tests for perception-to-scene-graph processing."""

from pathlib import Path

import numpy as np
import pytest

from biodiagram.perception.inference import DiagramInference
from biodiagram.representation.graph_builder import build_scene_graph
#from biodiagram.representation.label_attachment import (
#    attach_labels_to_nodes,
#)


@pytest.fixture
def mock_image(tmp_path):
    """Create a temporary image path for inference testing."""

    image_path = tmp_path / "biology_diagram.png"
    image_path.write_bytes(b"mock-image-data")

    return image_path


@pytest.fixture
def fake_image():
    """Provide a mock image with fixed dimensions."""

    return np.zeros((400, 600, 3), dtype=np.uint8)


@pytest.fixture
def mock_detections():
    """Return sample detector outputs."""

    return [
        {
            "class_id": 0,
            "class_name": "cell",
            "bbox_xyxy": [100, 100, 300, 300],
            "confidence": 0.95,
        },
        {
            "class_id": 1,
            "class_name": "nucleus",
            "bbox_xyxy": [160, 160, 230, 230],
            "confidence": 0.91,
        },
    ]


@pytest.fixture
def mock_ocr_results():
    """Return sample OCR outputs matching the OCR processor format."""

    return [
        {
            "text_region_id": "ocr_1",
            "bbox": {
                "x_min": 170,
                "y_min": 165,
                "x_max": 220,
                "y_max": 185,
            },
            "recognized_text": "Nucleus",
            "confidence": 0.98,
            "language": "en",
            "ocr_model": "mock_ocr",
        },
        {
            "text_region_id": "ocr_2",
            "bbox": {
                "x_min": 110,
                "y_min": 110,
                "x_max": 150,
                "y_max": 130,
            },
            "recognized_text": "Cell",
            "confidence": 0.96,
            "language": "en",
            "ocr_model": "mock_ocr",
        },
    ]


@pytest.fixture
def perception_result(
    monkeypatch,
    mock_image,
    fake_image,
    mock_detections,
    mock_ocr_results,
):
    """Run DiagramInference using mocked detector and OCR."""

    class FakeDetector:
        def __init__(self, config):
            self.config = config

        def predict(self, image_path, confidence=None):
            return mock_detections

    class FakeOCRProcessor:
        def __init__(
            self,
            languages,
            gpu,
            confidence_threshold,
            mode,
            mag_ratio,
        ):
            self.languages = languages
            self.gpu = gpu
            self.confidence_threshold = confidence_threshold

        def extract_text(
            self,
            image_path,
            suppress_lines=False,
            use_preprocessing=True,
        ):
            return mock_ocr_results

    monkeypatch.setattr(
        "biodiagram.perception.inference.BiologyDetector",
        FakeDetector,
    )

    monkeypatch.setattr(
        "biodiagram.perception.inference.OCRProcessor",
        FakeOCRProcessor,
    )

    monkeypatch.setattr(
        "biodiagram.perception.inference.resolve_path",
        lambda path: Path(path),
    )

    monkeypatch.setattr(
        "biodiagram.perception.inference.load_image",
        lambda path: fake_image,
    )

    monkeypatch.setattr(
        "biodiagram.perception.inference.preprocess_image",
        lambda path: fake_image,
    )

    pipeline = DiagramInference(
        detector_config="mock_config.yaml",
        run_detector=True,
        run_ocr=True,
    )

    return pipeline.run(
        image_path=str(mock_image),
        apply_preprocessing=True,
    )


def convert_perception_to_graph_inputs(result):
    """Convert perception outputs into scene graph inputs."""

    detections = []

    for item in result.detections:
        bbox = item.bbox

        width = bbox.x_max - bbox.x_min
        height = bbox.y_max - bbox.y_min

        detections.append(
            {
                "node_id": item.detection_id,
                "element_type": item.class_name,
                "x": bbox.x_min + width / 2,
                "y": bbox.y_min + height / 2,
                "width": width,
                "height": height,
                "confidence": item.confidence,
            }
        )

    labels = []

    for index, item in enumerate(result.text_regions, start=1):
        bbox = item.bbox

        labels.append(
            {
                "label_id": item.text_region_id or f"label_{index}",
                "text": item.recognized_text,
                "x": bbox.x_min + (
                    bbox.x_max - bbox.x_min
                ) / 2,
                "y": bbox.y_min + (
                    bbox.y_max - bbox.y_min
                ) / 2,
                "confidence": item.confidence,
            }
        )

    return detections, labels


def test_inference_returns_perception_result(perception_result):
    """Inference should return a valid combined result."""

    assert perception_result.image.filename == "biology_diagram.png"
    assert perception_result.image.width == 600
    assert perception_result.image.height == 400

    assert perception_result.detector_status == "success"
    assert perception_result.ocr_status == "success"

    assert len(perception_result.detections) == 2
    assert len(perception_result.text_regions) == 2


def test_perception_detections_convert_to_graph_nodes(
    perception_result,
):
    """Detector outputs should become valid scene graph nodes."""

    detections, labels = convert_perception_to_graph_inputs(
        perception_result
    )

    graph = build_scene_graph(
        detections=detections,
        labels=labels,
    )

    assert len(graph.nodes) == 2

    cell = graph.nodes[0]
    nucleus = graph.nodes[1]

    assert cell.node_id == "det_1"
    assert cell.element_type == "cell"
    assert cell.x == 200
    assert cell.y == 200

    assert nucleus.node_id == "det_2"
    assert nucleus.element_type == "nucleus"
    assert nucleus.x == 195
    assert nucleus.y == 195


def test_ocr_outputs_convert_to_graph_labels(
    perception_result,
):
    """OCR text regions should become scene graph labels."""

    detections, labels = convert_perception_to_graph_inputs(
        perception_result
    )

    graph = build_scene_graph(
        detections=detections,
        labels=labels,
    )

    assert len(graph.labels) == 2

    assert graph.labels[0].text == "Nucleus"
    assert graph.labels[0].label_id == "ocr_1"

    assert graph.labels[1].text == "Cell"
    assert graph.labels[1].label_id == "ocr_2"


def test_complete_perception_to_graph_flow(
    perception_result,
):
    """Test inference, graph construction, and label attachment."""

    detections, labels = convert_perception_to_graph_inputs(
        perception_result
    )

    relationships = [
        {
            "source_node_id": "det_1",
            "target_node_id": "det_2",
            "relation_type": "contains",
            "confidence": 0.99,
        }
    ]

    graph = build_scene_graph(
        detections=detections,
        relationships=relationships,
        labels=labels,
    )

    graph = attach_labels_to_nodes(
        graph,
        pointer_targets={
            "ocr_1": "det_2",
            "ocr_2": "det_1",
        },
    )

    assert len(graph.nodes) == 2
    assert len(graph.edges) == 1
    assert len(graph.labels) == 2

    assert graph.edges[0].relation_type == "contains"

    nucleus = next(
        node
        for node in graph.nodes
        if node.node_id == "det_2"
    )

    cell = next(
        node
        for node in graph.nodes
        if node.node_id == "det_1"
    )

    assert nucleus.label == "Nucleus"
    assert cell.label == "Cell"


def test_perception_result_bounding_boxes_are_valid(
    perception_result,
):
    """All detected boxes should fit inside the source image."""

    for detection in perception_result.detections:
        assert detection.bbox.x_min >= 0
        assert detection.bbox.y_min >= 0

        assert detection.bbox.x_max <= (
            perception_result.image.width
        )

        assert detection.bbox.y_max <= (
            perception_result.image.height
        )

    for text_region in perception_result.text_regions:
        assert text_region.bbox.x_min >= 0
        assert text_region.bbox.y_min >= 0

        assert text_region.bbox.x_max <= (
            perception_result.image.width
        )

        assert text_region.bbox.y_max <= (
            perception_result.image.height
        )


def test_graph_preserves_detection_confidence(
    perception_result,
):
    """Confidence scores should survive perception-to-graph conversion."""

    detections, labels = convert_perception_to_graph_inputs(
        perception_result
    )

    graph = build_scene_graph(
        detections=detections,
        labels=labels,
    )

    assert graph.nodes[0].confidence == pytest.approx(0.95)
    assert graph.nodes[1].confidence == pytest.approx(0.91)


def test_label_attachment_updates_graph_in_place(
    perception_result,
):
    """Label attachment should return the same graph object."""

    detections, labels = convert_perception_to_graph_inputs(
        perception_result
    )

    graph = build_scene_graph(
        detections=detections,
        labels=labels,
    )

    updated_graph = attach_labels_to_nodes(
        graph,
        pointer_targets={
            "ocr_1": "det_2",
            "ocr_2": "det_1",
        },
    )

    assert updated_graph is graph

    nucleus = next(
        node for node in graph.nodes
        if node.node_id == "det_2"
    )

    cell = next(
        node for node in graph.nodes
        if node.node_id == "det_1"
    )

    assert nucleus.label == "Nucleus"
    assert cell.label == "Cell"
