"""Validate ontology definitions and their graph and rule dependencies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _items(data: Mapping[str, Any], key: str, errors: list[str]) -> list[Any]:
    """Return an ontology section as a list, recording malformed sections."""
    value = data.get(key, [])
    if not isinstance(value, list):
        errors.append(f"'{key}' must be an array")
        return []
    return value


def _id_index(
    records: Sequence[Any], section: str, errors: list[str]
) -> dict[str, Mapping[str, Any]]:
    """Index object records by ID and report malformed or duplicate IDs."""
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            errors.append(f"{section}[{index}] must be an object")
            continue
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id:
            errors.append(f"{section}[{index}] is missing a non-empty 'id'")
            continue
        if record_id in indexed:
            errors.append(f"Duplicate ID '{record_id}' in {section}")
        else:
            indexed[record_id] = record
    return indexed


def _entity_aliases(entities: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Map unqualified entity IDs to ontology IDs when the alias is unique."""
    aliases: dict[str, str] = {}
    ambiguous: set[str] = set()
    for entity_id in entities:
        alias = entity_id.rsplit(".", 1)[-1]
        if alias in aliases and aliases[alias] != entity_id:
            ambiguous.add(alias)
        else:
            aliases[alias] = entity_id
    return {
        alias: entity_id
        for alias, entity_id in aliases.items()
        if alias not in ambiguous
    }


class OntologyValidator:
    """Validate entity, relation, graph-reference, and rule dependencies."""

    def __init__(self, ontology: Mapping[str, Any]) -> None:
        if not isinstance(ontology, Mapping):
            raise TypeError("ontology must be a mapping")
        self.ontology = ontology

    def validate_entities(self) -> list[str]:
        """Check entity IDs and category references."""
        errors: list[str] = []
        categories = _items(self.ontology, "entity_categories", errors)
        category_ids = {
            category for category in categories if isinstance(category, str)
        }
        if len(category_ids) != len(categories):
            errors.append("'entity_categories' must contain unique string values")

        entities = _id_index(
            _items(self.ontology, "entities", errors), "entities", errors
        )
        for entity_id, entity in entities.items():
            category = entity.get("category")
            if not isinstance(category, str) or category not in category_ids:
                errors.append(
                    f"Entity '{entity_id}' references unknown category '{category}'"
                )
        return errors

    def validate_relations(self) -> list[str]:
        """Check relation IDs and their domain and range categories."""
        errors: list[str] = []
        categories = _items(self.ontology, "entity_categories", errors)
        category_ids = {
            category for category in categories if isinstance(category, str)
        }
        relations = _id_index(
            _items(self.ontology, "relation_types", errors), "relation_types", errors
        )
        for relation_id, relation in relations.items():
            for field in ("domain", "range"):
                values = relation.get(field)
                if not isinstance(values, list):
                    errors.append(
                        f"Relation '{relation_id}' field '{field}' must be an array"
                    )
                    continue
                for category in values:
                    if not isinstance(category, str) or category not in category_ids:
                        errors.append(
                            f"Relation '{relation_id}' {field} references "
                            f"unknown category '{category}'"
                        )
        return errors

    def validate_references(
        self, reference_graph: Mapping[str, Any] | None = None
    ) -> list[str]:
        """Check ontology fact references and, when supplied, graph links."""
        errors: list[str] = []
        entities = _id_index(
            _items(self.ontology, "entities", errors), "entities", errors
        )
        relations = _id_index(
            _items(self.ontology, "relation_types", errors), "relation_types", errors
        )
        facts = _id_index(_items(self.ontology, "facts", errors), "facts", errors)
        entity_categories = {
            entity_id: entity.get("category") for entity_id, entity in entities.items()
        }

        for fact_id, fact in facts.items():
            subject = fact.get("subject")
            predicate = fact.get("predicate")
            object_id = fact.get("object")
            if not isinstance(subject, str) or subject not in entities:
                errors.append(
                    f"Fact '{fact_id}' references unknown subject entity '{subject}'"
                )
            if not isinstance(object_id, str) or object_id not in entities:
                errors.append(
                    f"Fact '{fact_id}' references unknown object entity '{object_id}'"
                )
            relation = relations.get(predicate) if isinstance(predicate, str) else None
            if relation is None:
                errors.append(
                    f"Fact '{fact_id}' references unknown relation '{predicate}'"
                )
                continue
            domain = relation.get("domain")
            relation_range = relation.get("range")
            domain = domain if isinstance(domain, list) else []
            relation_range = relation_range if isinstance(relation_range, list) else []
            if (
                isinstance(subject, str)
                and subject in entity_categories
                and entity_categories[subject] not in domain
            ):
                errors.append(
                    f"Fact '{fact_id}' subject category '{entity_categories[subject]}' "
                    f"is outside relation '{predicate}' domain"
                )
            if (
                isinstance(object_id, str)
                and object_id in entity_categories
                and entity_categories[object_id] not in relation_range
            ):
                errors.append(
                    f"Fact '{fact_id}' object category '{entity_categories[object_id]}' "
                    f"is outside relation '{predicate}' range"
                )

        if reference_graph is not None:
            if not isinstance(reference_graph, Mapping):
                errors.append("reference_graph must be an object")
                return errors
            nodes = _items(reference_graph, "nodes", errors)
            node_index: dict[str, Mapping[str, Any]] = {}
            aliases = _entity_aliases(entities)
            for index, node in enumerate(nodes):
                if not isinstance(node, Mapping):
                    errors.append(f"reference_graph.nodes[{index}] must be an object")
                    continue
                node_id = node.get("node_id")
                if not isinstance(node_id, str) or not node_id:
                    errors.append(
                        f"reference_graph.nodes[{index}] is missing 'node_id'"
                    )
                    continue
                if node_id in node_index:
                    errors.append(f"Duplicate node_id '{node_id}' in reference graph")
                else:
                    node_index[node_id] = node
                entity_id = node.get("entity_id")
                if isinstance(entity_id, str) and entity_id not in entities:
                    if entity_id not in aliases:
                        errors.append(
                            f"Reference graph node '{node_id}' references unknown "
                            f"ontology entity '{entity_id}'"
                        )

            edges = _items(reference_graph, "edges", errors)
            edge_ids: set[str] = set()
            for index, edge in enumerate(edges):
                if not isinstance(edge, Mapping):
                    errors.append(f"reference_graph.edges[{index}] must be an object")
                    continue
                edge_id = edge.get("edge_id")
                if isinstance(edge_id, str):
                    if edge_id in edge_ids:
                        errors.append(
                            f"Duplicate edge_id '{edge_id}' in reference graph"
                        )
                    edge_ids.add(edge_id)
                for endpoint in ("source", "target"):
                    node_id = edge.get(endpoint)
                    if not isinstance(node_id, str) or node_id not in node_index:
                        errors.append(
                            f"Reference graph edge '{edge_id or index}' has unknown "
                            f"{endpoint} node '{node_id}'"
                        )

            for index, association in enumerate(
                _items(reference_graph, "label_associations", errors)
            ):
                if not isinstance(association, Mapping):
                    errors.append(
                        f"reference_graph.label_associations[{index}] must be an object"
                    )
                    continue
                target = association.get("target_node_id")
                if not isinstance(target, str) or target not in node_index:
                    errors.append(
                        f"Reference graph label association {index} has unknown "
                        f"target_node_id '{target}'"
                    )
        return errors

    def validate_rule_dependencies(
        self, rules: Sequence[Mapping[str, Any]]
    ) -> list[str]:
        """Check rule IDs, ontology fact links, and expected fact references."""
        errors: list[str] = []
        entities = _id_index(
            _items(self.ontology, "entities", errors), "entities", errors
        )
        relations = _id_index(
            _items(self.ontology, "relation_types", errors), "relation_types", errors
        )
        facts = _id_index(_items(self.ontology, "facts", errors), "facts", errors)
        if not isinstance(rules, Sequence) or isinstance(rules, (str, bytes)):
            return ["biological rules must be an array"]

        seen_rule_ids: set[str] = set()
        for index, rule in enumerate(rules):
            if not isinstance(rule, Mapping):
                errors.append(f"biological_rules[{index}] must be an object")
                continue
            rule_id = rule.get("id", f"index {index}")
            if isinstance(rule_id, str):
                if rule_id in seen_rule_ids:
                    errors.append(f"Duplicate rule ID '{rule_id}'")
                seen_rule_ids.add(rule_id)

            fact_id = rule.get("ontology_fact_id")
            expected_fact = rule.get("expected_fact")
            if fact_id is not None:
                fact = facts.get(fact_id) if isinstance(fact_id, str) else None
                if fact is None:
                    errors.append(
                        f"Rule '{rule_id}' references unknown ontology fact '{fact_id}'"
                    )
                elif isinstance(expected_fact, Mapping):
                    for field in ("subject", "predicate", "object"):
                        if expected_fact.get(field) != fact.get(field):
                            errors.append(
                                f"Rule '{rule_id}' expected_fact {field} does not match "
                                f"ontology fact '{fact_id}'"
                            )

            if expected_fact is None:
                continue
            if not isinstance(expected_fact, Mapping):
                errors.append(f"Rule '{rule_id}' expected_fact must be an object")
                continue
            subject = expected_fact.get("subject")
            predicate = expected_fact.get("predicate")
            object_id = expected_fact.get("object")
            if not isinstance(subject, str) or subject not in entities:
                errors.append(
                    f"Rule '{rule_id}' references unknown subject entity '{subject}'"
                )
            if not isinstance(predicate, str) or predicate not in relations:
                errors.append(
                    f"Rule '{rule_id}' references unknown relation '{predicate}'"
                )
            if not isinstance(object_id, str) or object_id not in entities:
                errors.append(
                    f"Rule '{rule_id}' references unknown object entity '{object_id}'"
                )

        return errors

    def validate(
        self,
        reference_graph: Mapping[str, Any] | None = None,
        rules: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[str]:
        """Run all available checks and return human-readable validation errors."""
        errors = self.validate_entities()
        errors.extend(self.validate_relations())
        errors.extend(self.validate_references(reference_graph))
        if rules is not None:
            errors.extend(self.validate_rule_dependencies(rules))
        return errors

    def is_valid(
        self,
        reference_graph: Mapping[str, Any] | None = None,
        rules: Sequence[Mapping[str, Any]] | None = None,
    ) -> bool:
        """Return whether all requested validation checks pass."""
        return not self.validate(reference_graph=reference_graph, rules=rules)


def validate_ontology(
    ontology: Mapping[str, Any],
    reference_graph: Mapping[str, Any] | None = None,
    rules: Sequence[Mapping[str, Any]] | None = None,
) -> list[str]:
    """Validate ontology data and optional dependent reference graph and rules."""
    return OntologyValidator(ontology).validate(
        reference_graph=reference_graph, rules=rules
    )
