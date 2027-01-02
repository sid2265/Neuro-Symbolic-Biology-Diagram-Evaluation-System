
"""Teacher interface for authoring and versioning biological ontologies."""

from copy import deepcopy

import streamlit as st

from biodiagram.backend.database import (
    OntologyVersion,
    SessionLocal,
)
from biodiagram.ontology.ontology_loader import load_global_ontology
from biodiagram.ontology.ontology_validator import OntologyValidator


def _load_initial_ontology():
    """Load the existing global ontology."""
    return load_global_ontology()


def _get_next_version(current_version):
    """Increment the patch number of a semantic version."""
    try:
        major, minor, patch = (
            int(part) for part in current_version.split(".")
        )
        return f"{major}.{minor}.{patch + 1}"
    except (ValueError, AttributeError):
        return "1.0.1"


def _save_ontology_version(ontology):
    """Validate and save a new ontology version in the database."""

    metadata = ontology.get("metadata", {})
    ontology_id = metadata.get("ontology_id")

    if not ontology_id:
        raise ValueError("Ontology ID is missing from ontology metadata.")

    validator = OntologyValidator(ontology)
    validation_errors = validator.validate()

    if validation_errors:
        return False, validation_errors

    db = SessionLocal()

    try:
        latest_version = (
            db.query(OntologyVersion)
            .filter(OntologyVersion.ontology_id == ontology_id)
            .order_by(OntologyVersion.id.desc())
            .first()
        )

        base_version = (
            latest_version.version
            if latest_version is not None
            else metadata.get("version", "1.0.0")
        )

        new_version = _get_next_version(base_version)

        updated_ontology = deepcopy(ontology)
        updated_ontology["metadata"]["version"] = new_version

        record = OntologyVersion(
            ontology_id=ontology_id,
            version=new_version,
            schema_data=updated_ontology,
        )

        db.add(record)
        db.commit()

        return True, new_version

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def _display_ontology_summary(ontology):
    """Display basic information about the current ontology."""

    metadata = ontology.get("metadata", {})

    st.subheader("Current Ontology")

    st.write("**Name:**", metadata.get("name", "Not available"))
    st.write(
        "**Ontology ID:**",
        metadata.get("ontology_id", "Not available"),
    )
    st.write(
        "**Version:**",
        metadata.get("version", "Not available"),
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Entity Categories",
            len(ontology.get("entity_categories", [])),
        )

    with col2:
        st.metric(
            "Biological Entities",
            len(ontology.get("entities", [])),
        )

    with col3:
        st.metric(
            "Relation Types",
            len(ontology.get("relation_types", [])),
        )


def render_ontology_builder():
    """Render the teacher-facing biological ontology builder."""

    st.title("BioDiagramAI - Ontology Builder")

    st.write(
        "Teachers can define biological entity categories, "
        "biological entities and relationships used by "
        "the diagram evaluation system."
    )

    if "ontology_builder_data" not in st.session_state:
        try:
            st.session_state["ontology_builder_data"] = (
                _load_initial_ontology()
            )
        except Exception as error:
            st.error(f"Unable to load the global ontology: {error}")
            return

    ontology = st.session_state["ontology_builder_data"]

    _display_ontology_summary(ontology)

    st.divider()

    # --------------------------------------------------
    # 1. Add entity category
    # --------------------------------------------------

    st.header("1. Define Biological Entity Categories")

    st.write(
        "Examples: organism, organelle, cell_type, "
        "tissue_type and process."
    )

    with st.form("add_entity_category_form"):

        category_name = st.text_input(
            "New category ID",
            placeholder="Example: cell_component",
        )

        add_category = st.form_submit_button(
            "Add Entity Category"
        )

        if add_category:
            category_name = category_name.strip()

            if not category_name:
                st.error("Please enter a category ID.")

            elif category_name in ontology["entity_categories"]:
                st.warning("This category already exists.")

            else:
                ontology["entity_categories"].append(category_name)
                st.session_state["ontology_builder_data"] = ontology
                st.success(
                    f"Category '{category_name}' added successfully."
                )
                st.rerun()

    st.divider()

    # --------------------------------------------------
    # 2. Add biological entity
    # --------------------------------------------------

    st.header("2. Define Biological Entities")

    categories = ontology.get("entity_categories", [])

    if not categories:
        st.warning(
            "Add an entity category before defining biological entities."
        )
    else:
        with st.form("add_biological_entity_form"):

            entity_id = st.text_input(
                "Entity ID",
                placeholder="Example: bio.mitochondrion",
            )

            entity_name = st.text_input(
                "Entity Name",
                placeholder="Example: Mitochondrion",
            )

            entity_category = st.selectbox(
                "Entity Category",
                categories,
            )

            entity_description = st.text_area(
                "Entity Description",
                placeholder="Describe the biological entity.",
            )

            add_entity = st.form_submit_button(
                "Add Biological Entity"
            )

            if add_entity:
                entity_id = entity_id.strip()
                entity_name = entity_name.strip()

                if not entity_id or not entity_name:
                    st.error(
                        "Entity ID and entity name are required."
                    )

                elif any(
                    entity.get("id") == entity_id
                    for entity in ontology["entities"]
                ):
                    st.error("An entity with this ID already exists.")

                else:
                    ontology["entities"].append({
                        "id": entity_id,
                        "name": entity_name,
                        "category": entity_category,
                        "description": entity_description.strip(),
                    })

                    st.session_state["ontology_builder_data"] = ontology

                    st.success(
                        f"Biological entity '{entity_name}' added."
                    )
                    st.rerun()

    st.divider()

    # --------------------------------------------------
    # 3. Define relation types
    # --------------------------------------------------

    st.header("3. Define Biological Relationships")

    if not categories:
        st.warning(
            "Entity categories are required before defining relationships."
        )
    else:
        with st.form("add_relation_type_form"):

            relation_id = st.text_input(
                "Relation ID",
                placeholder="Example: rel.produces",
            )

            relation_name = st.text_input(
                "Relation Name",
                placeholder="Example: Produces",
            )

            relation_description = st.text_area(
                "Relation Description",
                placeholder="Describe this biological relationship.",
            )

            relation_domain = st.multiselect(
                "Domain - allowed subject categories",
                categories,
            )

            relation_range = st.multiselect(
                "Range - allowed object categories",
                categories,
            )

            add_relation = st.form_submit_button(
                "Add Relation Type"
            )

            if add_relation:
                relation_id = relation_id.strip()
                relation_name = relation_name.strip()

                if not relation_id or not relation_name:
                    st.error(
                        "Relation ID and relation name are required."
                    )

                elif any(
                    relation.get("id") == relation_id
                    for relation in ontology["relation_types"]
                ):
                    st.error(
                        "A relation with this ID already exists."
                    )

                elif not relation_domain or not relation_range:
                    st.error(
                        "Please select at least one domain "
                        "and one range category."
                    )

                else:
                    ontology["relation_types"].append({
                        "id": relation_id,
                        "name": relation_name,
                        "description": relation_description.strip(),
                        "domain": relation_domain,
                        "range": relation_range,
                    })

                    st.session_state["ontology_builder_data"] = ontology

                    st.success(
                        f"Relation '{relation_name}' added."
                    )
                    st.rerun()

    st.divider()

    # --------------------------------------------------
    # 4. Preview ontology definitions
    # --------------------------------------------------

    st.header("4. Ontology Preview")

    with st.expander("View Entity Categories"):
        st.write(ontology.get("entity_categories", []))

    with st.expander("View Biological Entities"):
        st.json(ontology.get("entities", []))

    with st.expander("View Relation Types"):
        st.json(ontology.get("relation_types", []))

    st.divider()

    # --------------------------------------------------
    # 5. Validate ontology
    # --------------------------------------------------

    st.header("5. Validate Ontology")

    if st.button("Validate Current Ontology"):

        validation_errors = OntologyValidator(
            ontology
        ).validate()

        if validation_errors:
            st.error("Ontology validation failed.")

            for error in validation_errors:
                st.write(f"- {error}")

        else:
            st.success(
                "Ontology validation successful. "
                "No validation errors were found."
            )

    st.divider()

    # --------------------------------------------------
    # 6. Save ontology version
    # --------------------------------------------------

    st.header("6. Save Ontology Version")

    st.info(
        "Saving creates a new version in the database. "
        "The original global ontology JSON file is not overwritten."
    )

    if st.button("Validate and Save New Version"):

        try:
            success, response = _save_ontology_version(ontology)

            if success:
                ontology["metadata"]["version"] = response

                st.session_state["ontology_builder_data"] = ontology

                st.success(
                    f"Ontology version {response} saved successfully."
                )

            else:
                st.error("Ontology cannot be saved because validation failed.")

                for error in response:
                    st.write(f"- {error}")

        except Exception as error:
            st.error(f"Unable to save ontology version: {error}")


if __name__ == "__main__":
    render_ontology_builder()
