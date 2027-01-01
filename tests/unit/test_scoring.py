
"""
Unit tests for BioDiagramAI grading modules.

Currently tests:
- Proportional partial-credit calculation.
- Component-level partial-credit calculation.
- Input validation and error handling.
"""

import pytest

from biodiagram.grading.partial_credit import (
    calculate_component_credit,
    calculate_partial_credit,
)

from biodiagram.grading.scoring_engine import (
    calculate_assessment_score,
)


class TestCalculatePartialCredit:

    def test_full_credit(self):
        result = calculate_partial_credit(
            max_marks=5,
            total_components=4,
            satisfied_components=4,
        )

        assert result["awarded_marks"] == 5.0
        assert result["credit_ratio"] == 1.0
        assert result["unsatisfied_components"] == 0

    def test_partial_credit(self):
        result = calculate_partial_credit(
            max_marks=5,
            total_components=4,
            satisfied_components=3,
        )

        assert result["awarded_marks"] == 3.75
        assert result["credit_ratio"] == 0.75
        assert result["unsatisfied_components"] == 1

    def test_zero_credit(self):
        result = calculate_partial_credit(
            max_marks=5,
            total_components=4,
            satisfied_components=0,
        )

        assert result["awarded_marks"] == 0.0
        assert result["credit_ratio"] == 0.0
        assert result["unsatisfied_components"] == 4

    def test_zero_max_marks(self):
        result = calculate_partial_credit(
            max_marks=0,
            total_components=4,
            satisfied_components=2,
        )

        assert result["awarded_marks"] == 0.0

    def test_decimal_max_marks(self):
        result = calculate_partial_credit(
            max_marks=7.5,
            total_components=3,
            satisfied_components=2,
        )

        assert result["awarded_marks"] == 5.0

    def test_invalid_max_marks(self):
        invalid_values = [
            -1,
            float("inf"),
            float("nan"),
            True,
            "5",
        ]

        for value in invalid_values:
            with pytest.raises(ValueError):
                calculate_partial_credit(
                    max_marks=value,  # type: ignore[arg-type]
                    total_components=4,
                    satisfied_components=2,
                )

    def test_invalid_total_components(self):
        invalid_values = [0, -1, 2.5, True, "4"]

        for value in invalid_values:
            with pytest.raises(ValueError):
                calculate_partial_credit(
                    max_marks=5,
                    total_components=value,  # type: ignore[arg-type]
                    satisfied_components=2,
                )

    def test_negative_satisfied_components(self):
        with pytest.raises(ValueError):
            calculate_partial_credit(
                max_marks=5,
                total_components=4,
                satisfied_components=-1,
            )

    def test_satisfied_components_exceed_total(self):
        with pytest.raises(ValueError):
            calculate_partial_credit(
                max_marks=5,
                total_components=4,
                satisfied_components=5,
            )

    def test_result_contains_explanation(self):
        result = calculate_partial_credit(
            max_marks=5,
            total_components=4,
            satisfied_components=3,
        )

        assert "explanation" in result
        assert "3 out of 4 components satisfied" in result["explanation"]


class TestCalculateComponentCredit:

    def test_component_level_full_credit(self):
        criterion = {
            "criterion_id": "C1",
            "name": "Labelling",
            "max_marks": 5,
        }

        components = [
            {"component_id": "P1", "satisfied": True},
            {"component_id": "P2", "satisfied": True},
            {"component_id": "P3", "satisfied": True},
            {"component_id": "P4", "satisfied": True},
        ]

        result = calculate_component_credit(criterion, components)

        assert result["awarded_marks"] == 5.0
        assert result["satisfied_components"] == 4
        assert result["criterion_id"] == "C1"

    def test_component_level_partial_credit(self):
        criterion = {
            "criterion_id": "C2",
            "name": "Diagram structure",
            "max_marks": 8,
        }

        components = [
            {"component_id": "P1", "satisfied": True},
            {"component_id": "P2", "satisfied": True},
            {"component_id": "P3", "satisfied": False},
            {"component_id": "P4", "satisfied": False},
        ]

        result = calculate_component_credit(criterion, components)

        assert result["awarded_marks"] == 4.0
        assert result["credit_ratio"] == 0.5
        assert result["satisfied_components"] == 2
        assert result["unsatisfied_components"] == 2

    def test_component_level_zero_credit(self):
        criterion = {
            "criterion_id": "C3",
            "name": "Labelling",
            "max_marks": 5,
        }

        components = [
            {"component_id": "P1", "satisfied": False},
            {"component_id": "P2", "satisfied": False},
        ]

        result = calculate_component_credit(criterion, components)

        assert result["awarded_marks"] == 0.0
        assert result["satisfied_components"] == 0

    def test_missing_max_marks(self):
        criterion = {
            "criterion_id": "C1",
            "name": "Labelling",
        }

        with pytest.raises(ValueError):
            calculate_component_credit(
                criterion,
                [{"satisfied": True}],
            )

    def test_invalid_criterion(self):
        with pytest.raises(ValueError):
            calculate_component_credit(
                "invalid",  # type: ignore[arg-type]
                [{"satisfied": True}],
            )

    def test_negative_max_marks(self):
        criterion = {
            "criterion_id": "C1",
            "name": "Labelling",
            "max_marks": -5,
        }

        with pytest.raises(ValueError):
            calculate_component_credit(
                criterion,
                [{"satisfied": True}],
            )

    def test_empty_component_results(self):
        criterion = {
            "criterion_id": "C1",
            "name": "Labelling",
            "max_marks": 5,
        }

        with pytest.raises(ValueError):
            calculate_component_credit(criterion, [])

    def test_invalid_component_result(self):
        criterion = {
            "criterion_id": "C1",
            "name": "Labelling",
            "max_marks": 5,
        }

        with pytest.raises(ValueError):
            calculate_component_credit(
                criterion,
                ["invalid"],  # type: ignore[list-item]
            )

    def test_missing_satisfied_field(self):
        criterion = {
            "criterion_id": "C1",
            "name": "Labelling",
            "max_marks": 5,
        }

        with pytest.raises(ValueError):
            calculate_component_credit(
                criterion,
                [{"component_id": "P1"}],
            )

    def test_non_boolean_satisfied_field(self):
        criterion = {
            "criterion_id": "C1",
            "name": "Labelling",
            "max_marks": 5,
        }

        with pytest.raises(ValueError):
            calculate_component_credit(
                criterion,
                [{"satisfied": 1}],
            )


class TestCalculateAssessmentScore:

    @pytest.fixture
    def sample_assessment(self):
        return {
            "assessment_id": "amoeba_binary_fission",
            "name": "Binary Fission in Amoeba",
            "description": "Class 10 Biology Assessment",
            "total_marks": 5.0,
            "rubric": [
                {
                    "criterion_id": "C3",
                    "name": "Labelling",
                    "description": "Correct labels and positioning",
                    "max_marks": 5.0,
                }
            ],
        }

    def test_full_assessment_score(self, sample_assessment):
        evidence = {
            "C3": [
                {"component_id": "P1", "satisfied": True},
                {"component_id": "P2", "satisfied": True},
                {"component_id": "P3", "satisfied": True},
                {"component_id": "P4", "satisfied": True},
            ]
        }

        result = calculate_assessment_score(
            sample_assessment,
            evidence,
        )

        assert result["awarded_marks"] == 5.0
        assert result["total_marks"] == 5.0
        assert result["percentage"] == 100.0
        assert result["teacher_review_required"] is False

    def test_partial_assessment_score(self, sample_assessment):
        evidence = {
            "C3": [
                {"component_id": "P1", "satisfied": True},
                {"component_id": "P2", "satisfied": True},
                {"component_id": "P3", "satisfied": True},
                {"component_id": "P4", "satisfied": False},
            ]
        }

        result = calculate_assessment_score(
            sample_assessment,
            evidence,
        )

        assert result["awarded_marks"] == 3.75
        assert result["percentage"] == 75.0
        assert result["teacher_review_required"] is False

    def test_zero_assessment_score(self, sample_assessment):
        evidence = {
            "C3": [
                {"component_id": "P1", "satisfied": False},
                {"component_id": "P2", "satisfied": False},
            ]
        }

        result = calculate_assessment_score(
            sample_assessment,
            evidence,
        )

        assert result["awarded_marks"] == 0.0
        assert result["percentage"] == 0.0

    def test_missing_criterion_evidence_requires_review(
        self,
        sample_assessment,
    ):
        result = calculate_assessment_score(
            sample_assessment,
            {},
        )

        assert result["awarded_marks"] == 0.0
        assert result["teacher_review_required"] is True
        assert result["criteria_requiring_review"] == ["C3"]

        assert (
            result["criteria_breakdown"][0]["status"]
            == "requires_teacher_review"
        )

    def test_unknown_criterion_id_raises_error(
        self,
        sample_assessment,
    ):
        evidence = {
            "UNKNOWN": [
                {"component_id": "P1", "satisfied": True}
            ]
        }

        with pytest.raises(ValueError):
            calculate_assessment_score(
                sample_assessment,
                evidence,
            )

    def test_empty_component_evidence_raises_error(
        self,
        sample_assessment,
    ):
        evidence = {"C3": []}

        with pytest.raises(ValueError):
            calculate_assessment_score(
                sample_assessment,
                evidence,
            )

    def test_invalid_assessment_raises_error(self):
        invalid_assessment = {
            "assessment_id": "",
            "name": "Invalid Assessment",
            "rubric": [],
        }

        with pytest.raises(ValueError):
            calculate_assessment_score(
                invalid_assessment,
                {},
            )

    def test_invalid_component_evidence_raises_error(
        self,
        sample_assessment,
    ):
        evidence = {
            "C3": [
                {"component_id": "P1", "satisfied": "yes"}
            ]
        }

        with pytest.raises(ValueError):
            calculate_assessment_score(
                sample_assessment,
                evidence,
            )

    def test_result_contains_criterion_breakdown(
        self,
        sample_assessment,
    ):
        evidence = {
            "C3": [
                {"component_id": "P1", "satisfied": True},
                {"component_id": "P2", "satisfied": False},
            ]
        }

        result = calculate_assessment_score(
            sample_assessment,
            evidence,
        )

        criterion = result["criteria_breakdown"][0]

        assert criterion["criterion_id"] == "C3"
        assert criterion["criterion_name"] == "Labelling"
        assert criterion["max_marks"] == 5.0
        assert criterion["awarded_marks"] == 2.5
        assert criterion["status"] == "evaluated"

    def test_assessment_name_and_id_are_returned(
        self,
        sample_assessment,
    ):
        result = calculate_assessment_score(
            sample_assessment,
            {},
        )

        assert result["assessment_id"] == "amoeba_binary_fission"
        assert result["assessment_name"] == "Binary Fission in Amoeba"

    def test_awarded_marks_do_not_exceed_maximum(
        self,
        sample_assessment,
    ):
        evidence = {
            "C3": [
                {"component_id": "P1", "satisfied": True},
                {"component_id": "P2", "satisfied": True},
            ]
        }

        result = calculate_assessment_score(
            sample_assessment,
            evidence,
        )

        assert result["awarded_marks"] <= result["total_marks"]

