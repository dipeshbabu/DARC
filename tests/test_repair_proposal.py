import pytest

from darc.live.repair_fixture import fixtures, passed_cases
from darc.live.repair_proposal import normalize_expression


@pytest.mark.parametrize("text", ["return max(value, floor)", "return value if value >= floor else floor"])
def test_allowed_return_forms_are_normalized_before_the_existing_guard(text):
    fixture = fixtures()[0]
    normalized = normalize_expression(text, fixture.parameters)
    assert normalized is not None
    assert passed_cases(normalized, fixture) == len(fixture.cases)


@pytest.mark.parametrize("text", ["return value.bit_length()", "return min(key=value)", "return max(value, floor, 3)",
                                  "return max(value, floor) # comment", "return value\nreturn floor", "return min([value, floor])"])
def test_adapter_cannot_extend_the_expression_language(text):
    assert normalize_expression(text, ("value", "floor")) is None
