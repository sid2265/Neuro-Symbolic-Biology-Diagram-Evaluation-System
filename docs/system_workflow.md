# System Workflow

## Neuro-Symbolic-Biology-Diagram-Evaluation-System

## 1. Student Evaluation Workflow

### Step 1: Diagram Upload
The student uploads a hand-drawn biological diagram through the application interface.

The system validates the image format, size, and upload status.

### Step 2: Image Preprocessing
The image is processed to improve its quality.

Operations may include:
- Image resizing.
- Rotation correction.
- Noise reduction.
- Contrast enhancement.
- Image normalization.

### Step 3: Perception
The perception module identifies:
- Biological entities.
- Labels and text.
- Bounding boxes.
- Arrows and pointer lines.
- Detection confidence.

### Step 4: Representation
The detected information is converted into a structured scene graph.

The graph contains:
- Entity nodes.
- Label information.
- Relationships.
- Spatial and structural properties.

### Step 5: Reference Graph Comparison
The student scene graph is compared with the selected reference graph.

The system identifies:
- Correct entities.
- Missing entities.
- Extra entities.
- Incorrect labels.
- Incorrect relationships.

### Step 6: Biological Reasoning
The reasoning engine validates detected entities and relationships against the biological ontology and verified rules.

### Step 7: Assessment
The system loads the teacher-defined assessment configuration and evaluates the diagram against the required criteria.

### Step 8: Grading
The grading engine calculates:
- Marks awarded.
- Marks deducted.
- Partial credit.
- Criterion-level outcomes.
- Total score.

### Step 9: Explainability
The system generates feedback explaining:
- Correctly identified structures.
- Missing or incorrect components.
- Labeling errors.
- Relationship errors.
- Reasons for deductions.

### Step 10: Teacher Review
Uncertain or flagged evaluations are sent to the teacher for review.

The teacher may correct detections, adjust marks, and finalize the evaluation.

### Step 11: Result Generation
The system displays the final score, feedback, detected errors, and review status.

## 2. Teacher Assessment Workflow

1. Teacher creates a new assessment.
2. Teacher selects a diagram category.
3. Teacher selects or configures a reference representation.
4. Teacher defines required entities and relationships.
5. Teacher allocates marks and partial-credit conditions.
6. Teacher saves the assessment configuration.
7. Student submissions are evaluated using the selected assessment.

## 3. System Design Principle

Perception generates visual evidence. Representation organizes the evidence. Biological reasoning validates facts. The assessment engine applies teacher-defined scoring rules.

The system must maintain traceability between detected evidence, reasoning outcomes, assessment criteria, and final marks.
