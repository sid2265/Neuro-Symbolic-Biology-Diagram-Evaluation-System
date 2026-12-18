# Project Overview

## Project Title

Neuro-Symbolic-Biology-Diagram-Evaluation-System

## 1. Problem Statement

Biological diagrams are an important component of science education and require students to demonstrate structural knowledge, labeling accuracy, and biological relationships.

Manual assessment of these diagrams requires subject expertise and considerable time. Evaluation may also vary between teachers.

Traditional computer vision systems can identify visual structures but may not understand their biological significance or relationships.

## 2. Proposed Solution

The proposed system combines computer vision and machine learning with symbolic biological knowledge to automatically evaluate student-drawn diagrams.

The system extracts visual information, converts it into a structured scene graph, compares it with a reference representation, applies biological reasoning, and evaluates the result using teacher-defined rubrics.

## 3. Objectives

- Detect diagram components using machine learning.
- Extract handwritten and printed labels using OCR.
- Identify arrows, pointer lines, and structural relationships.
- Represent diagram contents using scene graphs.
- Compare student representations with reference graphs.
- Validate biological entities and relationships using ontologies.
- Calculate marks using configurable assessment criteria.
- Generate explainable feedback and error reports.
- Provide teacher review for uncertain predictions.
- Support different diagram types using configuration rather than diagram-specific code.

## 4. Project Scope

The initial MVP will focus on a limited biological diagram category to validate the complete system.

The architecture will remain extensible to other diagram categories.

The initial system will include:
- Student diagram upload.
- Image preprocessing.
- Structure and label detection.
- Scene graph construction.
- Reference graph comparison.
- Ontology-based reasoning.
- Rubric-based grading.
- Explainable results.
- Teacher review and correction.

## 5. Dataset

The current dataset contains 193 biological diagram images.

The dataset will be prepared, annotated, divided into training, validation, and test sets, and evaluated carefully.

The dataset size may limit generalization. The project will document dataset limitations and avoid claiming performance beyond the available evaluation evidence.

## 6. Expected Deliverables

- Biological diagram perception module.
- Structured scene graph representation.
- Biological ontology and reasoning engine.
- Teacher-configurable assessment system.
- Explainable grading engine.
- Student and teacher interfaces.
- End-to-end evaluation pipeline.
- Scientific evaluation and final demonstration.

## 7. Core Design Principle

Neural models will perform visual detection and extraction. Biological correctness and marks will be determined through verified ontology definitions, symbolic rules, and teacher-configured rubrics.

The system should remain modular, explainable, and extensible.
