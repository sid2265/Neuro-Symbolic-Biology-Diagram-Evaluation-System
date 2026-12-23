
"""End-to-end diagram evaluation pipeline.

Coordinates perception, scene graph construction, label attachment,
and spatial relation extraction.
"""

from typing import Any, Callable, Mapping, Optional, Sequence

from biodiagram.pipeline.schemas import (
    EvaluationResult,
    PipelineInput,
    PipelineOutput,
)
from biodiagram.representation.graph_builder import build_scene_graph
from biodiagram.representation.label_attachment import attach_labels_to_nodes
from biodiagram.representation.relation_extractor import extract_spatial_relations


class EvaluationPipeline:
    """Runs a student diagram through perception and graph construction."""

    def __init__(self, inference_engine: Optional[Any] = None) -> None:
        """Initialize the pipeline.

        An inference engine can be injected for testing. If none is supplied,
        the default DiagramInference implementation is initialized.
        """
        if inference_engine is None:
            from biodiagram.perception.inference import DiagramInference

            inference_engine = DiagramInference()

        self.inference_engine = inference_engine

    @staticmethod
    def _convert_detections(
        detections: Sequence[Any],
    ) -> list[dict[str, Any]]:
        """Convert perception detections into graph-builder input."""
        converted = []

        for detection in detections:
            if isinstance(detection, Mapping):
             item = dict(detection)
            elif hasattr(detection, "model_dump"):
             item = detection.model_dump()
            elif hasattr(detection, "dict"):
             item = detection.dict()
            elif hasattr(detection, "__dict__"):
             item = vars(detection)
            else:
             raise TypeError(
                      "Unsupported detection object."
         )

            bbox = item.get("bbox")

            if bbox is None:
                raise ValueError("Detection is missing its bounding box.")

            if hasattr(bbox, "model_dump"):
                bbox = bbox.model_dump()
            elif hasattr(bbox, "dict"):
                bbox = bbox.dict()

            if isinstance(bbox, Mapping):
                x_min = bbox["x_min"]
                y_min = bbox["y_min"]
                x_max = bbox["x_max"]
                y_max = bbox["y_max"]
            else:
                x_min, y_min, x_max, y_max = bbox

            converted.append(
                {
                    "node_id": item.get("detection_id"),
                    "element_type": item.get("class_name", "unknown"),
                    "label": item.get("label"),
                    "x": (x_min + x_max) / 2,
                    "y": (y_min + y_max) / 2,
                    "width": x_max - x_min,
                    "height": y_max - y_min,
                    "confidence": item.get("confidence"),
                }
            )

        return converted

    @staticmethod
    def _convert_labels(
        text_regions: Sequence[Any],
    ) -> list[dict[str, Any]]:
        """Convert OCR detections into graph-builder label input."""
        converted = []

        for region in text_regions:
            if isinstance(region, Mapping):
             item = dict(region)
            elif hasattr(region, "model_dump"):
             item = region.model_dump()
            elif hasattr(region, "dict"):
             item = region.dict()
            elif hasattr(region, "__dict__"):
             item = vars(region)
            else:
             raise TypeError(
        "Unsupported OCR region object."
    )

            
            bbox = item.get("bbox")

            if bbox is None:
                raise ValueError("OCR region is missing its bounding box.")

            if hasattr(bbox, "model_dump"):
                bbox = bbox.model_dump()
            elif hasattr(bbox, "dict"):
                bbox = bbox.dict()

            if isinstance(bbox, Mapping):
                x_min = bbox["x_min"]
                y_min = bbox["y_min"]
                x_max = bbox["x_max"]
                y_max = bbox["y_max"]
            else:
                x_min, y_min, x_max, y_max = bbox

            converted.append(
                {
                    "label_id": item.get("text_region_id"),
                    "text": item.get("recognized_text", ""),
                    "x": (x_min + x_max) / 2,
                    "y": (y_min + y_max) / 2,
                    "confidence": item.get("confidence"),
                }
            )

        return converted

    def run(self, pipeline_input: PipelineInput) -> PipelineOutput:
        """Execute perception and convert the results into a scene graph."""
        if not isinstance(pipeline_input, PipelineInput):
            pipeline_input = PipelineInput.model_validate(pipeline_input)

        submission_id = pipeline_input.submission_id
        errors: list[str] = []
        feedback: list[str] = []

        try:
            perception_result = self.inference_engine.run(
                pipeline_input.image_path
            )

            detections = perception_result.detections or []
            text_regions = perception_result.text_regions or []

            detector_status = perception_result.detector_status
            ocr_status = perception_result.ocr_status

            errors.extend(getattr(perception_result, "warnings", []) or [])

            if detector_status != "success":
                errors.append(
                    f"Object detection status: {detector_status}"
                )

            if ocr_status != "success":
                errors.append(f"OCR status: {ocr_status}")

            # No useful graph can be created if object detection failed.
            if not detections:
                return PipelineOutput(
                    submission_id=submission_id,
                    result=EvaluationResult(
                        submission_id=submission_id,
                        status="failed",
                        errors=errors + [
                            "No biological diagram elements were detected."
                        ],
                    ),
                )

            graph_detections = self._convert_detections(detections)
            graph_labels = self._convert_labels(text_regions)

            scene_graph = build_scene_graph(
                detections=graph_detections,
                labels=graph_labels,
            )

            # Attach recognized text to the nearest suitable graph nodes.
            attach_labels_to_nodes(scene_graph)

            # Derive geometric relationships between detected elements.
            extract_spatial_relations(scene_graph)

            feedback.append(
                f"Constructed a scene graph with "
                f"{len(scene_graph.nodes)} nodes, "
                f"{len(scene_graph.edges)} relationships, and "
                f"{len(scene_graph.labels)} OCR labels."
            )

            # A score is intentionally not generated here. Grading and
            # reference-diagram comparison belong to a later pipeline stage.
            status = (
                "completed"
                if detector_status == "success" and ocr_status == "success"
                else "partial"
            )

            return PipelineOutput(
                submission_id=submission_id,
                result=EvaluationResult(
                    submission_id=submission_id,
                    status=status,
                    scene_graph=scene_graph,
                    score=None,
                    feedback=feedback,
                    errors=errors,
                ),
            )

        except Exception as exc:
            return PipelineOutput(
                submission_id=submission_id,
                result=EvaluationResult(
                    submission_id=submission_id,
                    status="failed",
                    errors=errors + [
                        f"Pipeline execution failed: {exc}"
                    ],
                ),
            )


def run_evaluation(
    pipeline_input: PipelineInput,
    inference_engine: Optional[Any] = None,
) -> PipelineOutput:
    """Convenience function for running a diagram evaluation."""
    pipeline = EvaluationPipeline(inference_engine=inference_engine)
    return pipeline.run(pipeline_input)
