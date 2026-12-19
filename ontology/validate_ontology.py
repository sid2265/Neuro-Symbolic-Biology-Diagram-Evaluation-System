
import json
import sys
from pathlib import Path
from collections import Counter

from jsonschema import Draft202012Validator


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCHEMA_PATH = (
    PROJECT_ROOT
    / "ontology"
    / "schemas"
    / "biological_ontology.schema.json"
)

ONTOLOGY_PATH = (
    PROJECT_ROOT
    / "ontology"
    / "global"
    / "biology_ontology.json"
)


# --------------------------------------------------
# 2. Load JSON files
# --------------------------------------------------

def load_json(path):
    """
    Load a JSON file and handle parsing or file errors.
    """

    if not path.exists():
        print(f"ERROR: File not found: {path}")
        sys.exit(1)

    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)

    except json.JSONDecodeError as error:
        print(f"ERROR: Invalid JSON in {path}")
        print(f"Line: {error.lineno}, Column: {error.colno}")
        print(f"Details: {error.msg}")
        sys.exit(1)


# --------------------------------------------------
# 3. Check duplicate IDs
# --------------------------------------------------

def check_duplicate_ids(items, section_name):
    """
    Detect duplicate IDs in a JSON ontology section.
    """

    ids = [
        item.get("id")
        for item in items
        if isinstance(item, dict) and item.get("id")
    ]

    counts = Counter(ids)

    duplicates = [
        item_id
        for item_id, count in counts.items()
        if count > 1
    ]

    if duplicates:
        for item_id in duplicates:
            print(
                f"ERROR: Duplicate ID '{item_id}' "
                f"in section '{section_name}'"
            )

        return False

    return True


# --------------------------------------------------
# 4. Validate relation references
# --------------------------------------------------

def validate_relations(ontology):
    """
    Check whether relation domain and range categories
    exist in the ontology's entity_categories list.
    """

    valid_categories = set(
        ontology.get("entity_categories", [])
    )

    valid = True

    for relation in ontology.get("relation_types", []):

        relation_id = relation.get("id", "UNKNOWN")

        domain = relation.get("domain", [])
        relation_range = relation.get("range", [])

        for category in domain + relation_range:

            if category not in valid_categories:

                print(
                    f"ERROR: Unknown category '{category}' "
                    f"in relation '{relation_id}'"
                )

                valid = False

    return valid


# --------------------------------------------------
# 5. Validate biological facts
# --------------------------------------------------

def validate_facts(ontology):
    """
    Check fact references against entity and relation IDs.
    Also verify domain/range compatibility.
    """

    valid = True

    entity_categories = {
        entity["id"]: entity["category"]
        for entity in ontology.get("entities", [])
        if "id" in entity and "category" in entity
    }

    relation_definitions = {
        relation["id"]: relation
        for relation in ontology.get("relation_types", [])
        if "id" in relation
    }

    entity_ids = set(entity_categories.keys())
    relation_ids = set(relation_definitions.keys())

    for fact in ontology.get("facts", []):

        fact_id = fact.get("id", "UNKNOWN")
        subject = fact.get("subject")
        predicate = fact.get("predicate")
        object_id = fact.get("object")

        # Check subject

        if subject not in entity_ids:

            print(
                f"ERROR: Unknown subject entity '{subject}' "
                f"in fact '{fact_id}'"
            )

            valid = False

        # Check object

        if object_id not in entity_ids:

            print(
                f"ERROR: Unknown object entity '{object_id}' "
                f"in fact '{fact_id}'"
            )

            valid = False

        # Check predicate

        if predicate not in relation_ids:

            print(
                f"ERROR: Unknown predicate '{predicate}' "
                f"in fact '{fact_id}'"
            )

            valid = False

            # Cannot check domain/range without a relation definition.
            continue

        relation = relation_definitions[predicate]

        # Check subject category against relation domain

        if subject in entity_categories:

            subject_category = entity_categories[subject]

            if subject_category not in relation["domain"]:

                print(
                    f"ERROR: Subject category '{subject_category}' "
                    f"is not allowed in domain of relation "
                    f"'{predicate}' in fact '{fact_id}'"
                )

                valid = False

        # Check object category against relation range

        if object_id in entity_categories:

            object_category = entity_categories[object_id]

            if object_category not in relation["range"]:

                print(
                    f"ERROR: Object category '{object_category}' "
                    f"is not allowed in range of relation "
                    f"'{predicate}' in fact '{fact_id}'"
                )

                valid = False

    return valid


# --------------------------------------------------
# 6. Main validation process
# --------------------------------------------------

def main():

    print("=" * 50)
    print("BIOLOGICAL ONTOLOGY VALIDATION")
    print("=" * 50)

    # Load files

    schema = load_json(SCHEMA_PATH)
    ontology = load_json(ONTOLOGY_PATH)

    errors_found = False

    # Check schema itself

    try:

        Draft202012Validator.check_schema(schema)

        print("PASS: JSON Schema is valid.")

    except Exception as error:

        print("ERROR: JSON Schema definition is invalid.")
        print(error)

        sys.exit(1)

    # Validate ontology structure

    validator = Draft202012Validator(schema)

    errors = sorted(
        validator.iter_errors(ontology),
        key=lambda error: list(error.path)
    )

    if errors:

        print("\nSTRUCTURAL VALIDATION FAILED:")

        for error in errors:

            location = ".".join(
                str(item) for item in error.path
            )

            if not location:
                location = "root"

            print(
                f"- Location: {location}\n"
                f"  Error: {error.message}"
            )

        errors_found = True

    else:

        print("PASS: Ontology matches JSON Schema.")

    # Additional semantic checks

    print("\nRUNNING SEMANTIC VALIDATION...")

    entities = ontology.get("entities", [])
    relation_types = ontology.get("relation_types", [])
    facts = ontology.get("facts", [])

    if not check_duplicate_ids(entities, "entities"):
        errors_found = True

    if not check_duplicate_ids(
        relation_types,
        "relation_types"
    ):
        errors_found = True

    if not check_duplicate_ids(facts, "facts"):
        errors_found = True

    if not validate_relations(ontology):
        errors_found = True

    if not validate_facts(ontology):
        errors_found = True

    # Final result

    print("\n" + "=" * 50)

    if errors_found:

        print("VALIDATION FAILED")
        print("Please fix the reported errors.")

        sys.exit(1)

    else:

        print("VALIDATION SUCCESSFUL")
        print("Ontology structure and references are valid.")

    print("=" * 50)


# --------------------------------------------------
# 7. Entry point
# --------------------------------------------------

if __name__ == "__main__":
    main()
