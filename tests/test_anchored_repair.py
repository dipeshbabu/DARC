import pytest

from darc.live.repair_batch import apply_ranges
from experiments.anchored_repair import anchored_edit


def test_anchor_resolves_after_lines_shift_and_preserves_relative_indent():
    source = "# Added earlier\n\nclass Parser:\n    def value(self):\n        return 1\n"
    edit = anchored_edit(
        "parser.py", source, "def value(self):\n    return 1", "def value(self):\n    if True:\n        return 2",
    )
    assert edit.start_line == 4
    assert apply_ranges(source, [edit]) == (
        "# Added earlier\n\nclass Parser:\n    def value(self):\n        if True:\n            return 2\n"
    )


@pytest.mark.parametrize(("anchor", "count"), [("return 1", 2), ("return 3", 0)])
def test_anchor_rejects_ambiguous_or_stale_source(anchor, count):
    source = "def first():\n    return 1\n\ndef second():\n    return 1\n"
    with pytest.raises(ValueError, match=f"matches {count} current spans"):
        anchored_edit("pair.py", source, anchor, "return 2")
