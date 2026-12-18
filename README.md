# Neuro-Symbolic-Biology-Diagram-Evaluation-System

## Overview

The Neuro-Symbolic-Biology-Diagram-Evaluation-System is an AI-powered application designed to automatically evaluate student-drawn biological diagrams using computer vision, machine learning, symbolic reasoning, and Explainable AI.

The system analyzes student diagrams, detects biological structures and labels, represents them in a structured format, validates their correctness using biological knowledge, and generates rubric-based scores with understandable feedback.

## Problem Statement

Manual evaluation of biological diagrams is time-consuming and may lead to inconsistencies in marking. Traditional image recognition systems can detect visual objects but often fail to understand biological relationships, label correctness, and structural organization.

This project aims to combine neural perception with symbolic biological reasoning to provide accurate, consistent, and explainable diagram evaluation.

## Objectives

- Detect biological entities, labels, arrows, and relationships from student diagrams.
- Convert detected information into structured scene graphs.
- Compare student diagrams against reference representations.
- Validate biological correctness using ontology-based reasoning.
- Evaluate diagrams using teacher-defined assessment rubrics.
- Provide partial credit, error identification, and explainable feedback.
- Support multiple diagram types through configurable ontologies and assessment files.

## Proposed Architecture

1. Perception Layer
2. Representation Layer
3. Knowledge and Reasoning Layer
4. Assessment, Grading, and Explainability Layer
5. Application and Integration Layer

## Technology Stack

- Python
- OpenCV
- PyTorch
- OCR Libraries
- NetworkX
- FastAPI
- Streamlit
- SQLite
- pytest
- JSON

## Repository Structure

The repository is organized into modular components for perception, representation, ontology, reasoning, grading, backend, frontend, pipeline, datasets, models, configuration, scripts, and tests.

## Project Dataset

The project currently uses a dataset of 193 biological diagram images. Dataset preparation, annotation, preprocessing, and evaluation will be performed systematically.

## Installation

Clone the repository:

    git clone https://github.com/sid2265/Neuro-Symbolic-Biology-Diagram-Evaluation-System.git

Navigate to the project directory:

    cd Neuro-Symbolic-Biology-Diagram-Evaluation-System

Create a virtual environment:

    python -m venv venv

Activate it on Windows:

    venv\Scripts\activate

Install dependencies:

    pip install -r requirements.txt

## Project Status

Currently in the initial system design and documentation phase.

## Core Principle

Machine learning identifies visual components, while biological ontology, symbolic reasoning, and deterministic assessment rules handle correctness and grading. The system should not rely on an LLM alone to determine biological correctness or assign marks.

## License

License and third-party model or dataset usage terms will be documented before public release.

# Git & GitHub Team Workflow

Repository: https://github.com/sid2265/Neuro-Symbolic-Biology-Diagram-Evaluation-System

## 1. First-Time Setup (Team Members)

Clone the repository:

```bash
git clone https://github.com/sid2265/Neuro-Symbolic-Biology-Diagram-Evaluation-System.git
cd Neuro-Symbolic-Biology-Diagram-Evaluation-System
```

Switch to your assigned branch:

**Member 1**
```bash
git switch -c perception-dev --track origin/perception-dev
```

**Member 2**
```bash
git switch -c reasoning-dev --track origin/reasoning-dev
```

**Member 3**
```bash
git switch -c backend-dev --track origin/backend-dev
```

## 2. Daily Pull, Commit & Push Workflow

Before starting work:

```bash
git pull
```

After making changes:

```bash
git status
git add .
git commit -m "Describe your changes"
git push
```

## 3. Pull Latest Changes

```bash
git pull
```

Or explicitly specify your branch:

```bash
git pull origin your-branch
```

## 4. Push Changes

```bash
git add .
git commit -m "Describe your changes"
git push
```

Or explicitly specify your branch:

```bash
git push origin your-branch
```

## 5. Update Your Branch with Latest Main

```bash
git fetch origin
git merge origin/main
```

## 6. Useful Git Commands

Check current branch:
```bash
git branch --show-current
```

Check working status:
```bash
git status
```

View all branches:
```bash
git branch -a
```

View commit history:
```bash
git log --oneline
```

Switch branches:
```bash
git switch your-branch
```

Download latest remote branch information:
```bash
git fetch origin
```

## 7. Team Rules

- Always work on your assigned development branch.
- Pull before starting work.
- Commit meaningful changes.
- Test code before pushing.
- Never push directly to `main`.
- Merge into `main` through Pull Requests.
- Never commit API keys, passwords, or large model weights.

### Standard Daily Workflow

```bash
git pull
# Make code changes
git add .
git commit -m "Describe your changes"
git push
```

