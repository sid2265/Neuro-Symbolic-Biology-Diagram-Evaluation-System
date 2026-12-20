
# BioDiagramAI Annotation Guidelines

## 1. Purpose

This directory contains annotations for biology diagram images used by
the Neuro-Symbolic Biology Diagram Evaluation System.

Annotations support:

- Biological entity detection
- OCR and label recognition
- Label-to-structure association
- Arrow and pointer interpretation
- Scene graph construction
- Reference graph comparison
- Explainable evaluation

The annotation process should produce reliable ground-truth data for
training, testing, and evaluating the perception and representation
subsystems.

## 2. Dataset Storage

The original dataset contains 193 images organized by category in
Google Drive.

Raw images are stored externally and are not copied into GitHub.

The dataset manifest is maintained at:

`dataset/dataset_manifest.csv`

Each image must have a unique image ID and a recorded Drive-relative path.

## 3. Annotation Tool

Recommended annotation tool:

CVAT - Computer Vision Annotation Tool

https://www.cvat.ai/

The tool can be used for drawing bounding boxes, assigning class labels,
and exporting annotation data.

For OCR and relationships, additional structured annotation may be
required after the bounding box export.

## 4. Annotation Types

Each selected image may contain the following annotation types.

### 4.1 Biological entities

Examples:

- Nucleus
- Cell membrane
- Cytoplasm
- Chloroplast
- Mitochondrion
- Vacuole
- Cell wall

Only annotate entities that are visibly represented in the image.

Do not add invisible structures based only on biological knowledge.

### 4.2 Text labels

Annotate the text appearing in the diagram.

Record:

- Original visible text
- Bounding box
- Normalized text, if required
- Recognition confidence, if produced by an OCR model

Preserve the student's original spelling in the raw annotation.

Corrected biological terms may be recorded separately.

### 4.3 Label-to-structure associations

For each label, identify the biological structure it refers to.

Possible evidence:

- Arrow endpoint
- Leader line
- Spatial proximity
- Explicit connector
- Teacher-reviewed interpretation

Do not assume that a nearby label always refers to the nearest structure.

If the association is unclear, mark it as uncertain.

### 4.4 Relationships

Record visible or biologically verified relationships.

Examples:

- Contains
- Part of
- Surrounds
- Located in
- Performs function

Keep visual relationships separate from biological relationships.

A drawn arrow may represent a pointer rather than a biological process.

## 5. Bounding Box Convention

All bounding boxes use:

`[x_min, y_min, x_max, y_max]`

Coordinates are absolute pixel coordinates in the original image.

Rules:

1. Include the visible object within the box.
2. Avoid excessive surrounding background.
3. Do not include neighboring objects unless they are part of the same entity.
4. Keep boxes within image boundaries.
5. Annotate partially visible objects if they are identifiable.
6. Do not create boxes for invisible or imagined structures.
7. Use a consistent class label for the same type of structure.

## 6. Annotation Format

Annotations are stored in JSON.

A record should contain:

- image_id
- filename
- image dimensions
- entities
- text labels
- label associations
- relationships
- annotator
- review status

See `annotation_example.json` or the project fixture for a complete example.

## 7. Quality Control

Annotations should be reviewed before being considered ground truth.

Review checklist:

- Correct image and category
- All visible target entities annotated
- No unnecessary duplicate boxes
- Boxes fit the visible structures
- Text transcription is faithful
- Label-to-structure associations are correct
- Relationships are supported by visual or verified evidence
- Uncertain cases are clearly marked

## 8. Annotation Status

Use the following statuses in the dataset manifest:

- pending: Not started
- in_progress: Currently being annotated
- annotated: Initial annotation completed
- reviewed: Annotation reviewed and accepted

Only reviewed annotations should be used as verified ground truth.

## 9. Annotation Progress

The annotation team should update the dataset manifest after each batch.

Record:

- Annotator
- Reviewer
- Status
- Notes
- Category
- Image ID

## 10. Data Splits

Training, validation, and test splits must be assigned at image level.

Images belonging to the same original source or near-duplicate group should
not be distributed across different splits.

The test split must remain held out from training and model tuning.

## 11. Annotation Limitations

Student diagrams may contain:

- Inconsistent drawing styles
- Unclear or overlapping labels
- Missing biological structures
- Incorrect biological representations
- Ambiguous arrows
- Poor image quality

These should be recorded rather than silently corrected.

The purpose of annotation is to describe what is present in the image,
not to turn every student diagram into a perfect biology illustration.

Biological correctness should be evaluated using a separately verified
reference ontology and teacher-defined assessment rubric.