# API Contracts and Module Data Structures

## Project

Neuro-Symbolic-Biology-Diagram-Evaluation-System

## 1. Purpose

This document defines the initial input/output structures shared between project modules.

All team members must follow these common contracts to ensure that modules can be integrated without changing each other's internal implementation.

The structures are initial design contracts and may be refined as development progresses.

## 2. Common Data Flow

Student Image
→ Perception Output
→ Scene Graph
→ Graph Comparison
→ Reasoning Output
→ Assessment Output
→ Final Evaluation Report

## 3. Perception Output

The perception module returns detected entities, labels, bounding boxes, and confidence values.

Example:

{
  "image_id": "IMG_001",
  "detections": [
    {
      "entity_id": "E001",
      "class_name": "biological_structure",
      "bbox": [100, 120, 220, 260],
      "confidence": 0.92
    }
  ],
  "labels": [
    {
      "text": "Example Label",
      "bbox": [230, 150, 310, 180],
      "confidence": 0.85
    }
  ]
}

## 4. Scene Graph Structure

The representation module converts detections into nodes and edges.

Example:

{
  "graph_id": "GRAPH_001",
  "diagram_type": "diagram_type_001",
  "nodes": [
    {
      "node_id": "N001",
      "entity_type": "entity_type_001",
      "label": "Example Entity",
      "confidence": 0.92
    }
  ],
  "edges": [
    {
      "source": "N001",
      "target": "N002",
      "relation": "relation_type_001",
      "confidence": 0.80
    }
  ]
}

## 5. Graph Comparison Output

The graph matcher identifies similarities and structural differences.

Example:

{
  "comparison_id": "CMP_001",
  "matched_entities": ["N001"],
  "missing_entities": ["REF_002"],
  "extra_entities": [],
  "incorrect_relations": [],
  "comparison_status": "completed"
}

## 6. Reasoning Output

The reasoning module validates graph facts using biological rules.

Example:

{
  "reasoning_id": "REASON_001",
  "rule_results": [
    {
      "rule_id": "RULE_001",
      "status": "passed",
      "evidence": ["N001"],
      "explanation": "The detected entity satisfies the configured biological constraint."
    }
  ],
  "validation_status": "completed"
}

## 7. Assessment Output

The assessment engine evaluates graph and reasoning outcomes against a teacher-defined rubric.

Example:

{
  "assessment_id": "assessment_001",
  "criteria_results": [
    {
      "criterion_id": "C001",
      "marks_awarded": 2,
      "max_marks": 2,
      "status": "correct",
      "evidence": ["N001"]
    }
  ],
  "total_marks": 10
}

## 8. Final Evaluation Report

Example:

{
  "evaluation_id": "EVAL_001",
  "submission_id": "SUB_001",
  "assessment_id": "assessment_001",
  "score": 8,
  "maximum_score": 10,
  "errors": [],
  "feedback": [
    "Review the missing or incorrectly identified structures."
  ],
  "confidence": 0.85,
  "review_required": false,
  "status": "completed"
}

## 9. Common Rules

- IDs must be unique within their respective data structures.
- Confidence values must be between 0 and 1.
- Bounding boxes must use a consistent coordinate convention.
- Entity and relation names must follow the agreed ontology.
- Missing information must be represented explicitly rather than silently inferred.
- Every grading outcome should reference its evidence and assessment criterion.
- JSON structures should be validated before integration.
- Diagram-specific entities should be stored in configuration or ontology files rather than hardcoded into shared schemas.

## 10. Integration Responsibility

Member 1 provides perception outputs.

Member 2 consumes perception outputs and provides scene graphs, comparison results, and reasoning outcomes.

Member 3 coordinates module execution and manages API, assessment, and final report interfaces.

All members must communicate schema changes before implementation.
