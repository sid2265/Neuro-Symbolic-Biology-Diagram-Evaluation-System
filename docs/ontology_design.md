
# Biological Ontology Design

## 1. Purpose

The biological ontology provides a structured, machine-readable representation of verified biological knowledge for the Neuro-Symbolic Biology Diagram Evaluation System.

It supports:
- Biological entity identification
- Biological relationship validation
- Diagram-specific reasoning
- Semantic and structural validation
- Explainable grading
- Ontology extension for new diagram categories

The ontology acts as the biological knowledge layer of the evaluation pipeline.

Machine learning models detect objects, labels, and structures in student diagrams. The ontology and deterministic reasoning engine validate the extracted information against biological knowledge.

An LLM must not independently determine biological correctness or assign marks.

## 2. Ontology Architecture

The ontology is divided into three major components.

### 2.1 Global Biological Ontology

Location:

`ontology/global/biology_base.json`

This contains reusable biological knowledge that applies across multiple diagram categories.

It includes:
- General biological entities
- Entity classifications
- Canonical names
- Synonyms and alternative labels
- Generic biological relationship types
- Verified biological facts that are broadly reusable

Examples:
- Cell
- Tissue
- Organ
- Organ system
- Organism
- Nucleus
- Cell membrane
- Cytoplasm
- Mitochondrion
- Chloroplast
- DNA
- Protein
- Photosynthesis
- Cellular respiration

The global ontology must not be restricted to one diagram category.

### 2.2 Diagram-Specific Ontology

Location:

`ontology/global/<diagram_type>.json`

This contains knowledge required for a particular diagram category.

It may include:
- Category-specific entities
- Specific biological relationships
- Required and optional structures
- Verified structural constraints
- Category-specific synonyms
- Diagram-specific biological facts

Examples:
- `plant_cell.json`
- `animal_cell.json`
- `human_heart.json`
- `mitosis.json`
- `photosynthesis.json`

Diagram-specific ontologies extend the global ontology instead of duplicating all its content.

### 2.3 Teacher Assessment Ontology

Teacher assessment data must remain separate from biological knowledge.

It defines:
- Expected labels
- Required structures
- Expected relationships
- Mark allocation
- Partial-credit conditions
- Penalties
- Assessment-specific tolerances

Teacher-provided criteria cannot override verified biological facts.

## 3. Entity Representation

Each entity has:

- A stable unique ID
- A canonical name
- An entity category
- A biological description
- Synonyms
- Optional properties

Entity IDs should remain stable across ontology revisions.

Entity categories provide broad classifications such as:
- biological_level
- structure
- organelle
- molecule
- organism
- process
- process_stage
- anatomical_structure
- biological_material

Synonyms are used to map different labels to the same canonical biological entity.

For example, "Plasma Membrane" and "Cell Membrane" may map to the same entity ID.

## 4. Relationship Representation

Relationships are directed and represented using reusable predicate definitions.

Examples:
- contains
- part_of
- surrounds
- located_in
- performs_function
- produces
- transforms_into
- participates_in
- transports
- regulates

Each relationship type defines:
- Its unique ID
- Its canonical name
- Its description
- Permitted subject categories
- Permitted object categories

Biological facts use entity IDs and relationship IDs.

Example:

Cell membrane -- surrounds --> Cytoplasm

The direction of a relationship must be preserved.

## 5. Validation Approach

Validation is performed at multiple levels.

### 5.1 Structural Validation

JSON Schema verifies:
- Required fields
- Data types
- Allowed entity categories
- Valid ID formats
- Valid property structures
- Correct ontology metadata structure

### 5.2 Semantic Validation

Python validation checks:
- Duplicate entity IDs
- Duplicate relationship IDs
- Duplicate fact IDs
- Unknown entity references
- Unknown relationship references
- Subject and object category compatibility
- Invalid ontology references

### 5.3 Diagram-Specific Validation

The reasoning engine loads the relevant diagram-specific ontology and checks extracted diagram relationships against verified biological facts and category-specific constraints.

A valid global ontology does not automatically imply that a student diagram is biologically correct.

## 6. Ontology Versioning

Every ontology must contain:
- Ontology ID
- Version
- Description
- Schema version

Ontology changes must be versioned.

The system should record the ontology version used during each evaluation so results remain reproducible.

## 7. Extensibility

New diagram categories should be introduced through separate ontology files.

A new category should reuse existing global entities and relationship definitions wherever possible.

Only genuinely new entities, relations, or category-specific facts should be added.

The global ontology should evolve when new knowledge is broadly reusable, not merely because one diagram category requires it.

## 8. Design Principles

- Keep biological knowledge separate from grading criteria.
- Keep global ontology separate from diagram-specific ontology.
- Use stable IDs rather than matching names alone.
- Use synonyms for label normalization.
- Prefer deterministic biological validation.
- Avoid dataset-specific overfitting.
- Add only verified biological facts.
- Preserve ontology versions for reproducibility.
- Keep the ontology machine-readable and easy to extend.
