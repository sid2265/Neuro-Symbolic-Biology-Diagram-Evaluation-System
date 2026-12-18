# System Architecture

## Project

Neuro-Symbolic-Biology-Diagram-Evaluation-System

## 1. Architecture Overview

The system combines neural perception with structured biological knowledge and deterministic assessment rules.

The architecture is divided into four primary intelligence layers, supported by ontology management, backend services, frontend interfaces, and a common evaluation pipeline.

## 2. System Layers

### Layer 1: Perception

Purpose: Extract visual information from uploaded diagrams.

Responsibilities:
- Image preprocessing.
- Image resizing and normalization.
- Biological entity detection.
- Label and text extraction using OCR.
- Arrow and pointer detection.
- Detection confidence estimation.

Output: Detected entities, labels, bounding boxes, and visual relationships.

### Layer 2: Representation

Purpose: Convert perception outputs into structured diagram representations.

Responsibilities:
- Scene graph construction.
- Entity normalization.
- Label-to-entity association.
- Relationship extraction.
- Reference graph comparison.
- Missing and extra entity identification.

Output: Student scene graph and structural comparison results.

### Layer 3: Knowledge and Reasoning

Purpose: Validate biological correctness using structured knowledge.

Responsibilities:
- Biological ontology loading.
- Entity and relation validation.
- Synonym resolution.
- Biological constraint validation.
- Deterministic rule execution.
- Rule trace generation.

Output: Verified biological facts, violations, and reasoning evidence.

### Layer 4: Assessment, Grading, and Explainability

Purpose: Evaluate diagrams using teacher-defined criteria.

Responsibilities:
- Assessment ontology loading.
- Rubric interpretation.
- Marks allocation.
- Partial-credit calculation.
- Error severity and deductions.
- Confidence-based teacher review.
- Explanation generation.
- Evaluation report creation.

Output: Final score, detected errors, explanations, and review status.

## 3. Supporting Subsystems

### Ontology Management
Maintains biological entities, synonyms, valid relations, reference graphs, and assessment definitions.

Global biological knowledge must remain separate from teacher-specific assessment criteria.

### Backend
FastAPI will manage uploads, evaluation requests, assessment selection, result retrieval, and teacher review.

### Frontend
Streamlit will provide student upload, evaluation result display, teacher assessment configuration, and review interfaces.

### Database
SQLite will initially store submissions, assessment configurations, evaluation records, scores, and teacher corrections.

## 4. Architecture Diagram

Student Diagram
    |
    v
Image Preprocessing
    |
    v
Perception Layer
(Entity Detection + OCR + Pointer Detection)
    |
    v
Representation Layer
(Scene Graph + Graph Matching)
    |
    v
Knowledge and Reasoning Layer
(Biological Ontology + Symbolic Rules)
    |
    v
Assessment and Grading Layer
(Teacher Rubric + Partial Credit)
    |
    v
Explainability and Report Generation
    |
    v
Student Results / Teacher Review

Backend coordinates the pipeline.
Ontology management provides biological and assessment knowledge.
Database stores relevant records and versions.

## 5. Design Principles

- Modular architecture.
- Separation of perception and reasoning.
- Deterministic grading.
- Explainable evaluation.
- Configurable diagram categories.
- Teacher-controlled assessment criteria.
- Confidence-aware human review.
- Reproducible evaluation through versioned ontologies and rubrics.

## 6. Technology Stack

Python, OpenCV, PyTorch, OCR, NetworkX, JSON, FastAPI, Streamlit, SQLite, and pytest.
