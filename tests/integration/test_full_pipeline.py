"""End-to-end evaluation pipeline tests."""

from types import SimpleNamespace

import pytest

from biodiagram.pipeline.evaluation_pipeline import EvaluationPipeline
from biodiagram.pipeline.schemas import PipelineInput


def make_detection(
    detection_id,
    class_name,
    bbox,
    confidence=0.95,
):
    """Create a mock biological object detection."""
    return SimpleNamespace(
        detection_id=detection_id,
        class_id=0,
        class_name=class_name,
        bbox=bbox,
        confidence=confidence,
        model_name="mock-detector",
        attributes={},
    )


def make_ocr_region(text_region_id, text, bbox, confidence=0.90):
    """Create a mock OCR text region."""
    return SimpleNamespace(
        text_region_id=text_region_id,
        bbox=bbox,
        recognized_text=text,
        confidence=confidence,
        language="en",
        ocr_model="mock-ocr",
    )


def make_perception_result(
    detections,
    text_regions,
    detector_status="success",
    ocr_status="success",
    warnings=None,
):
    """Create a mock perception result."""
    return SimpleNamespace(
        detections=detections,
        text_regions=text_regions,
        detector_status=detector_status,
        ocr_status=ocr_status,
        warnings=warnings or [],
    )


class MockInferenceEngine:
    """Simulate image perception without requiring a trained model."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.received_image_path = None

    def run(self, image_path):
        self.received_image_path = image_path

        if self.error:
            raise self.error

        return self.result


@pytest.fixture
def pipeline_input(tmp_path):
    """Create a temporary image-path input for the pipeline."""
    image_path = tmp_path / "sample_diagram.jpg"
    image_path.write_bytes(b"mock image content")

    return PipelineInput(
        student_id="student_001",
        submission_id="submission_001",
        image_path=str(image_path),
    )


def test_full_pipeline_creates_scene_graph(pipeline_input):
    """Test image input through perception and graph generation."""
    perception_result = make_perception_result(
        detections=[
            make_detection(
                "node_1",
                "neuron",
                {
                    "x_min": 10,
                    "y_min": 10,
                    "x_max": 100,
                    "y_max": 100,
                },
            ),
            make_detection(
                "node_2",
                "nucleus",
                {
                    "x_min": 30,
                    "y_min": 30,
                    "x_max": 60,
                    "y_max": 60,
                },
            ),
        ],
        text_regions=[
            make_ocr_region(
                "label_1",
                "Neuron",
                {
                    "x_min": 10,
                    "y_min": 105,
                    "x_max": 70,
                    "y_max": 125,
                },
            )
        ],
    )

    engine = MockInferenceEngine(result=perception_result)
    pipeline = EvaluationPipeline(inference_engine=engine)

    output = pipeline.run(pipeline_input)

    assert engine.received_image_path == pipeline_input.image_path
    assert output.submission_id == "submission_001"
    assert output.result.status == "completed"

    assert output.result.scene_graph is not None
    assert len(output.result.scene_graph.nodes) == 2
    assert len(output.result.scene_graph.labels) == 1

    node_types = {
        node.element_type for node in output.result.scene_graph.nodes
    }
    assert node_types == {"neuron", "nucleus"}

    assert output.result.score is None


def test_pipeline_handles_multiple_biological_elements(pipeline_input):
    """Test that multiple detections become separate graph nodes."""
    perception_result = make_perception_result(
        detections=[
            make_detection(
                "node_1",
                "cell",
                {
                    "x_min": 10,
                    "y_min": 10,
                    "x_max": 100,
                    "y_max": 100,
                },
            ),
            make_detection(
                "node_2",
                "nucleus",
                {
                    "x_min": 30,
                    "y_min": 30,
                    "x_max": 60,
                    "y_max": 60,
                },
            ),
            make_detection(
                "node_3",
                "cytoplasm",
                {
                    "x_min": 20,
                    "y_min": 20,
                    "x_max": 90,
                    "y_max": 90,
                },
            ),
        ],
        text_regions=[],
    )

    engine = MockInferenceEngine(result=perception_result)
    output = EvaluationPipeline(engine).run(pipeline_input)

    assert output.result.status == "completed"
    assert len(output.result.scene_graph.nodes) == 3


def test_pipeline_returns_partial_result_when_ocr_fails(pipeline_input):
    """Test that object detections are retained when OCR fails."""
    perception_result = make_perception_result(
        detections=[
            make_detection(
                "node_1",
                "neuron",
                {
                    "x_min": 10,
                    "y_min": 10,
                    "x_max": 80,
                    "y_max": 80,
                },
            )
        ],
        text_regions=[],
        ocr_status="failed",
    )

    engine = MockInferenceEngine(result=perception_result)
    output = EvaluationPipeline(engine).run(pipeline_input)

    assert output.result.status == "partial"
    assert output.result.scene_graph is not None
    assert len(output.result.scene_graph.nodes) == 1
    assert any("OCR status" in error for error in output.result.errors)


def test_pipeline_fails_when_no_elements_are_detected(pipeline_input):
    """Test handling of an image with no detected biological elements."""
    perception_result = make_perception_result(
        detections=[],
        text_regions=[],
    )

    engine = MockInferenceEngine(result=perception_result)
    output = EvaluationPipeline(engine).run(pipeline_input)

    assert output.result.status == "failed"
    assert output.result.scene_graph is None
    assert any(
        "No biological diagram elements" in error
        for error in output.result.errors
    )


def test_pipeline_handles_perception_exception(pipeline_input):
    """Test handling of inference engine errors."""
    engine = MockInferenceEngine(
        error=RuntimeError("Mock inference failure")
    )

    output = EvaluationPipeline(engine).run(pipeline_input)

    assert output.result.status == "failed"
    assert output.result.scene_graph is None
    assert any(
        "Mock inference failure" in error
        for error in output.result.errors
    )


def test_pipeline_extracts_spatial_relationships(pipeline_input):
    """Test that nested biological elements produce spatial relationships."""
    perception_result = make_perception_result(
        detections=[
            make_detection(
                "node_1",
                "cell",
                {
                    "x_min": 10,
                    "y_min": 10,
                    "x_max": 100,
                    "y_max": 100,
                },
            ),
            make_detection(
                "node_2",
                "nucleus",
                {
                    "x_min": 30,
                    "y_min": 30,
                    "x_max": 60,
                    "y_max": 60,
                },
            ),
        ],
        text_regions=[],
    )

    engine = MockInferenceEngine(result=perception_result)
    output = EvaluationPipeline(engine).run(pipeline_input)

    assert output.result.status == "completed"
    assert output.result.scene_graph is not None
    assert len(output.result.scene_graph.edges) >= 1


def test_pipeline_does_not_generate_score_before_grading(pipeline_input):
    """Test that the perception pipeline does not invent a score."""
    perception_result = make_perception_result(
        detections=[
            make_detection(
                "node_1",
                "neuron",
                {
                    "x_min": 10,
                    "y_min": 10,
                    "x_max": 80,
                    "y_max": 80,
                },
            )
        ],
        text_regions=[],
    )

    engine = MockInferenceEngine(result=perception_result)
    output = EvaluationPipeline(engine).run(pipeline_input)

    assert output.result.score is None
