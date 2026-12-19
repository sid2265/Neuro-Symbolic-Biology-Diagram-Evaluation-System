# Annotation guidelines

:::writing{variant="document" id="62842"}
# Biological Diagram Annotation Guidelines

## 1. Purpose

These guidelines define a consistent method for annotating biological diagram images for the BioDiagramAI project.

Annotations will support object detection, relationship extraction, OCR, and scene graph construction.

## 2. Annotation Format

Each annotation should contain:

- Image filename
- Object class
- Bounding box coordinates
- Optional text label
- Optional relationship or arrow information

Use the following bounding box format:

`[x_min, y_min, x_max, y_max]`

Coordinates should be measured in pixels relative to the original image.

## 3. Object Annotation Rules

1. Draw a bounding box around each clearly identifiable biological entity.
2. Keep the box as tight as possible around the object.
3. Avoid including unrelated objects or excessive background.
4. Assign the correct class ID from `class_mapping.json`.
5. Do not guess the identity of unclear biological structures.
6. Annotate repeated visible objects separately when they are distinct.

## 4. Arrow and Relationship Annotation

- Record arrows separately from biological object bounding boxes.
- Identify the arrow's starting and ending entities when they are clear.
- Preserve the direction of arrows.
- Do not infer relationships that are not visually supported.
- Mark ambiguous arrows for manual review.

## 5. Text and OCR Annotation

- Transcribe visible biological labels accurately.
- Preserve the original spelling as written.
- Do not silently correct student spelling.
- Associate a text label with an entity only when the association is visually clear.
- Mark unreadable text as unclear rather than inventing a label.

## 6. Image Quality Guidelines

Check each image for:

- Blur or poor focus.
- Excessive shadows or low contrast.
- Cropping of important diagram elements.
- Rotation or incorrect orientation.
- Very small or unreadable labels.

Do not delete poor-quality images automatically. Flag them for review.

## 7. Quality Control

- Verify that each annotation uses a valid class ID.
- Check that bounding boxes stay within image boundaries.
- Ensure coordinates follow the specified order.
- Check for missing or duplicate annotations.
- Ask for a second review when the biological identity is uncertain.

## 8. Important Notes

- Preserve original images.
- Keep annotations separate from raw images.
- Maintain consistent class names and IDs.
- Record uncertainty instead of guessing.
- Follow the same rules across all six dataset categories.

These guidelines may be refined as the annotation workflow and project requirements become more specific.
:::
