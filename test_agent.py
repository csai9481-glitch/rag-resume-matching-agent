import pytest

from matching_agent import extract_requirements


def test_extract_python_requirement():
    result = extract_requirements(
        "Find Python developers with 3+ years experience"
    )

    assert "python" in result["must_have"]
    assert result["minimum_experience"] == 3.0


def test_extract_required_and_preferred_skills():
    result = extract_requirements(
        "Python and Django are required. AWS is preferred."
    )

    assert "python" in result["must_have"]
    assert "django" in result["must_have"]
    assert "aws" in result["nice_to_have"]


def test_extract_experience():
    result = extract_requirements(
        "Candidate must have at least 5 years experience"
    )

    assert result["minimum_experience"] == 5.0


def test_extract_must_have():
    result = extract_requirements(
        "PostgreSQL is mandatory and Redis is a bonus."
    )

    assert "postgresql" in result["must_have"]
    assert "redis" in result["nice_to_have"]


def test_no_javascript_false_match_for_java():
    result = extract_requirements(
        "We need Java developers."
    )

    assert "java" in result["must_have"]
    assert "javascript" not in result["must_have"]