# Team Responsibilities

## Project

Neuro-Symbolic-Biology-Diagram-Evaluation-System

## Team Structure

The project is developed by three members working on separate but interconnected modules.

## Member 1 — Perception and Machine Learning

### Primary Ownership
- Dataset preparation and annotation.
- Image preprocessing.
- Biological entity detection.
- OCR integration.
- Arrow and pointer detection.
- Model training and inference.
- Detection confidence.
- Perception evaluation metrics.

### Main Modules
- src/biodiagram/perception/
- dataset/
- models/
- scripts/train_detector.py
- scripts/evaluate_detector.py

### Expected Deliverables
- Prepared dataset.
- Trained or integrated detector.
- OCR extraction pipeline.
- Perception output matching agreed schemas.
- Detection evaluation report.

## Member 2 — Representation, Ontology, and Reasoning

### Primary Ownership
- Scene graph representation.
- Graph construction and matching.
- Biological ontology design.
- Entity and relation normalization.
- Symbolic reasoning.
- Assessment rule integration.
- Biological validation.

### Main Modules
- src/biodiagram/representation/
- src/biodiagram/ontology/
- src/biodiagram/reasoning/
- ontology/
- tests/unit/test_graph_builder.py

### Expected Deliverables
- Scene graph schemas.
- Reference graph format.
- Biological ontology.
- Graph comparison module.
- Deterministic reasoning engine.
- Rule validation and reasoning traces.

## Member 3 — Backend, Frontend, and Integration

### Primary Ownership
- FastAPI backend.
- Streamlit student interface.
- Streamlit teacher interface.
- Database design.
- Evaluation pipeline integration.
- Assessment configuration interface.
- Result presentation.
- Deployment.

### Main Modules
- src/biodiagram/backend/
- src/biodiagram/frontend/
- src/biodiagram/pipeline/
- tests/integration/

### Expected Deliverables
- Image upload interface.
- API endpoints.
- Database models.
- Integrated evaluation workflow.
- Teacher review interface.
- Evaluation report interface.

## Shared Responsibilities

All members are responsible for:
- Architecture review.
- Common schema agreement.
- Integration testing.
- Code review.
- Documentation.
- Debugging.
- Dataset quality review.
- Final validation and demonstration.

## Collaboration Rule

Each member owns their primary modules but must coordinate changes to shared interfaces and schemas.

Integration should occur continuously throughout the project.
