
"""Integration tests for perception-to-scene-graph construction."""

from types import SimpleNamespace

import pytest

from biodiagram.pipeline.evaluation_pipeline import EvaluationPipeline
from biodiagram.pipeline.schemas import PipelineInput


def make_detection(
    detection_id="det_1",
    class_name="neuron",
    bbox=None,
    confidence=0.95,
):
    """Create a mock object detection."""
    return SimpleNamespace(
        detection_id=detection_id,
        class_id=0,
        class_name=class_name,
        bbox=bbox or {
            "x_min": 10,
            "y_min": 10,
            "x_max": 50,
            "y_max": 50,
        },
        confidence=confidence,
        model_name="mock_detector",
        attributes={},
    )


def make_ocr_region(
    text="Neuron",
    bbox=None,
    confidence=0.90,
):
    """Create a mock OCR detection."""
    return SimpleNamespace(
        text_region_id="ocr_1",
        bbox=bbox or {
            "x_min": 15,
            "y_min": 15,
            "x_max": 35,
            "y_max": 25,
        },
        recognized_text=text,
        confidence=confidence,
        language="en",
        ocr_model="mock_ocr",
    )


def make_perception_result(
    detections=None,
    text_regions=None,
    detector_status="success",
    ocr_status="success",
    warnings=None,
):
    """Create a mock perception result."""
    return SimpleNamespace(
        detections=detections if detections is not None else [
            make_detection()
        ],
        text_regions=text_regions if text_regions is not None else [
            make_ocr_region()
        ],
        detector_status=detector_status,
        ocr_status=ocr_status,
        warnings=warnings or [],
    )


class MockInferenceEngine:
    """Mock perception engine for integration testing."""

    def __init__(self, result=None, error=None):
        self.result = result or make_perception_result()
        self.error = error
        self.received_image_path = None

    def run(self, image_path):
        self.received_image_path = image_path

        if self.error:
            raise self.error

        return self.result


@pytest.fixture
def pipeline_input():
    return PipelineInput(
        student_id="student_001",
        submission_id="submission_001",
        image_path="tests/fixtures/sample_diagram.jpg",
    )


def test_perception_results_create_scene_graph(pipeline_input):
    """Detections and OCR results should produce a scene graph."""
    engine = MockInferenceEngine()
    pipeline = EvaluationPipeline(inference_engine=engine)

    output = pipeline.run(pipeline_input)

    assert output.submission_id == "submission_001"
    assert output.result.status == "completed"
    assert output.result.scene_graph is not None

    graph = output.result.scene_graph

    assert len(graph.nodes) == 1
    assert graph.nodes[0].node_id == "det_1"
    assert graph.nodes[0].element_type == "neuron"

    assert len(graph.labels) == 1
    assert graph.labels[0].text == "Neuron"

    assert engine.received_image_path == pipeline_input.image_path


def test_multiple_detections_create_multiple_nodes(pipeline_input):
    """Multiple detected biological elements should create graph nodes."""
    detections = [
        make_detection(
            detection_id="det_1",
            class_name="neuron",
            bbox={
                "x_min": 10,
                "y_min": 10,
                "x_max": 50,
                "y_max": 50,
            },
        ),
        make_detection(
            detection_id="det_2",
            class_name="nucleus",
            bbox={
                "x_min": 20,
                "y_min": 20,
                "x_max": 30,
                "y_max": 30,
            },
        ),
    ]

    engine = MockInferenceEngine(
        result=make_perception_result(
            detections=detections,
            text_regions=[],
        )
    )

    pipeline = EvaluationPipeline(inference_engine=engine)
    output = pipeline.run(pipeline_input)

    assert output.result.status == "completed"
    assert len(output.result.scene_graph.nodes) == 2

    node_types = {
        node.element_type for node in output.result.scene_graph.nodes
    }

    assert node_types == {"neuron", "nucleus"}


def test_ocr_failure_produces_partial_result(pipeline_input):
    """The pipeline should preserve detections when OCR fails."""
    engine = MockInferenceEngine(
        result=make_perception_result(
            text_regions=[],
            ocr_status="failed",
        )
    )

    pipeline = EvaluationPipeline(inference_engine=engine)
    output = pipeline.run(pipeline_input)

    assert output.result.status == "partial"
    assert output.result.scene_graph is not None
    assert len(output.result.scene_graph.nodes) == 1
    assert any("OCR status" in error for error in output.result.errors)


def test_no_detections_produces_failed_result(pipeline_input):
    """The pipeline should fail gracefully if no objects are detected."""
    engine = MockInferenceEngine(
        result=make_perception_result(
            detections=[],
        )
    )

    pipeline = EvaluationPipeline(inference_engine=engine)
    output = pipeline.run(pipeline_input)

    assert output.result.status == "failed"
    assert output.result.scene_graph is None
    assert any(
        "No biological diagram elements" in error
        for error in output.result.errors
    )


def test_perception_exception_is_handled(pipeline_input):
    """Perception exceptions should not crash the pipeline."""
    engine = MockInferenceEngine(
        error=RuntimeError("Mock detector failure")
    )

    pipeline = EvaluationPipeline(inference_engine=engine)
    output = pipeline.run(pipeline_input)

    assert output.result.status == "failed"
    assert output.result.scene_graph is None
    assert any(
        "Mock detector failure" in error
        for error in output.result.errors
    )


def test_spatial_relationships_are_extracted(pipeline_input):
    """The pipeline should derive spatial relationships between nodes."""
    detections = [
        make_detection(
            detection_id="det_1",
            class_name="cell",
            bbox={
                "x_min": 10,
                "y_min": 10,
                "x_max": 50,
                "y_max": 50,
            },
        ),
        make_detection(
            detection_id="det_2",
            class_name="nucleus",
            bbox={
                "x_min": 20,
                "y_min": 20,
                "x_max": 30,
                "y_max": 30,
            },
        ),
    ]

    engine = MockInferenceEngine(
        result=make_perception_result(
            detections=detections,
            text_regions=[],
        )
    )

    pipeline = EvaluationPipeline(inference_engine=engine)
    output = pipeline.run(pipeline_input)

    assert output.result.status == "completed"

    graph = output.result.scene_graph

    assert len(graph.nodes) == 2
    assert any(
        edge.relation_type == "contains"
        for edge in graph.edges
    )


def test_pipeline_does_not_generate_unavailable_score(pipeline_input):
    """Scoring should remain unset until grading is integrated."""
    engine = MockInferenceEngine()
    pipeline = EvaluationPipeline(inference_engine=engine)

    output = pipeline.run(pipeline_input)

    assert output.result.score is None
