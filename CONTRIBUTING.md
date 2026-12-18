# Contributing Guidelines

## Project

Neuro-Symbolic-Biology-Diagram-Evaluation-System

## Purpose

These guidelines establish a common development workflow for the three-member project team to ensure consistent code quality, modular development, and reliable integration.

## Team Development Rules

1. Each member should primarily work on their assigned modules.
2. Changes to shared files must be discussed with the team.
3. Every module should follow the agreed input/output contracts.
4. Code should be modular, readable, and maintainable.
5. Avoid hardcoding diagram-specific evaluation logic.
6. Biological validation and grading should use deterministic rules.

## Git Branching Strategy

- `main`: Stable and integrated project version.
- `dev`: Shared development branch.
- `feature/<module-name>`: Individual feature development.

Example:

    feature/perception
    feature/ontology
    feature/backend

## Commit Convention

Use meaningful commit messages.

Examples:

    Day 1: Add project architecture documentation
    Add image preprocessing module
    Implement scene graph construction
    Add biological ontology validation
    Fix rubric scoring logic

## Pull Request Workflow

1. Create a feature branch.
2. Implement the assigned functionality.
3. Run relevant tests.
4. Commit changes.
5. Push the feature branch.
6. Create a pull request into dev.
7. Request review from another team member.
8. Merge only after review and successful testing.

## Coding Standards

- Use Python 3.
- Follow PEP 8 naming and formatting conventions.
- Use descriptive variable, function, and class names.
- Add docstrings to important functions and classes.
- Use type hints wherever practical.
- Avoid unnecessary code duplication.
- Keep configuration separate from implementation.

## Testing Rules

- Every major module should have unit tests.
- Integration changes should be tested across connected modules.
- Tests should cover normal, missing-data, and uncertain cases.
- Run pytest before merging.

## Dataset Rules

- Preserve original dataset images.
- Avoid duplicate images across training and test splits.
- Document annotation changes.
- Ensure dataset usage and sharing permissions are respected.

## Integration Principle

The main branch should remain stable and runnable. Modules should be integrated progressively rather than waiting until the final stage.
