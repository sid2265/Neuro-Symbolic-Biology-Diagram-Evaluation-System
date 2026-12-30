"""Load ontology, reference graph, and biological rule data."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ONTOLOGY_PATH = (
    PROJECT_ROOT / "ontology" / "global" / "biology_ontology.json"
)
DEFAULT_REFERENCE_GRAPH_PATH = (
    PROJECT_ROOT / "ontology" / "reference_graphs" / "reference_graph_001.json"
)


class OntologyLoadError(ValueError):
    """Raised when ontology data cannot be read or has an invalid shape."""


def _load_json_object(path: str | Path, data_name: str) -> dict[str, Any]:
    """Read one JSON object and report file and parsing errors clearly."""
    source = Path(path)
    try:
        with source.open(encoding="utf-8") as json_file:
            data = json.load(json_file)
    except FileNotFoundError as error:
        raise OntologyLoadError(f"{data_name} file not found: {source}") from error
    except OSError as error:
        raise OntologyLoadError(
            f"Could not read {data_name} file {source}: {error}"
        ) from error
    except json.JSONDecodeError as error:
        raise OntologyLoadError(
            f"Invalid JSON in {data_name} file {source} "
            f"at line {error.lineno}, column {error.colno}: {error.msg}"
        ) from error

    if not isinstance(data, dict):
        raise OntologyLoadError(
            f"{data_name} file must contain a JSON object: {source}"
        )
    return data


class OntologyLoader:
    """Load the repository's shared ontology resources.

    Paths can be supplied to use another compatible ontology or reference graph.
    Biological rules default to the maintained Python rule definitions; a JSON
    rule document with a top-level ``rules`` array can be supplied instead.
    """

    def __init__(
        self,
        ontology_path: str | Path | None = None,
        reference_graph_path: str | Path | None = None,
        rules_path: str | Path | None = None,
    ) -> None:
        self.ontology_path = Path(ontology_path or DEFAULT_ONTOLOGY_PATH)
        self.reference_graph_path = Path(
            reference_graph_path or DEFAULT_REFERENCE_GRAPH_PATH
        )
        self.rules_path = Path(rules_path) if rules_path is not None else None

    def load_global_ontology(self) -> dict[str, Any]:
        """Load the global biological ontology JSON object."""
        return _load_json_object(self.ontology_path, "Global ontology")

    def load_reference_graph(self) -> dict[str, Any]:
        """Load the configured reference scene graph JSON object."""
        return _load_json_object(self.reference_graph_path, "Reference graph")

    def load_biological_rules(self) -> list[dict[str, Any]]:
        """Load biological rules from JSON or the maintained Python definitions."""
        if self.rules_path is not None:
            data = _load_json_object(self.rules_path, "Biological rules")
            rules = data.get("rules")
            if not isinstance(rules, list):
                raise OntologyLoadError(
                    "Biological rules file must contain a 'rules' array: "
                    f"{self.rules_path}"
                )
        else:
            try:
                from biodiagram.reasoning.biological_rules import get_biological_rules

                rules = get_biological_rules()
            except (ImportError, AttributeError) as error:
                raise OntologyLoadError(
                    "Could not load biological rules from "
                    "biodiagram.reasoning.biological_rules"
                ) from error

        if not isinstance(rules, list) or any(
            not isinstance(rule, dict) for rule in rules
        ):
            raise OntologyLoadError(
                "Biological rules must be a list of JSON-like objects"
            )
        return deepcopy(rules)

    def load_all(self) -> dict[str, Any]:
        """Load all default or configured resources as independent objects."""
        return {
            "global_ontology": self.load_global_ontology(),
            "reference_graph": self.load_reference_graph(),
            "biological_rules": self.load_biological_rules(),
        }


def load_global_ontology(path: str | Path | None = None) -> dict[str, Any]:
    """Convenience function for loading the global ontology."""
    return OntologyLoader(ontology_path=path).load_global_ontology()


def load_reference_graph(path: str | Path | None = None) -> dict[str, Any]:
    """Convenience function for loading a reference graph."""
    return OntologyLoader(reference_graph_path=path).load_reference_graph()


def load_biological_rules(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Convenience function for loading biological rules."""
    return OntologyLoader(rules_path=path).load_biological_rules()


def load_ontology_data(
    ontology_path: str | Path | None = None,
    reference_graph_path: str | Path | None = None,
    rules_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load the global ontology, reference graph, and biological rules."""
    return OntologyLoader(
        ontology_path=ontology_path,
        reference_graph_path=reference_graph_path,
        rules_path=rules_path,
    ).load_all()
