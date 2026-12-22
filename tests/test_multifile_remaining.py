from darc.live.repair_batch import Edit
from experiments.multifile_named_blocks import extract
from experiments.multifile_remaining import DiagnosticWorkspace


def workspace(tmp_path):
    pristine = tmp_path / "pristine"
    pristine.mkdir()
    (pristine / "alpha.py").write_bytes(b"a = 1\n")
    (pristine / "beta.py").write_bytes(b"b = 2\n")
    repo = DiagnosticWorkspace(tmp_path / "versions", pristine, ["alpha.py", "beta.py"])
    repo.read("alpha.py")
    repo.read("beta.py")
    return repo


def test_unchanged_file_does_not_discard_another_material_edit(tmp_path):
    repo = workspace(tmp_path)
    base = repo.progress().revision
    receipt = repo.commit([Edit("alpha.py", 1, 1, "a = 1"), Edit("beta.py", 1, 1, "b = 12")],
                          expected_revision=base)
    assert receipt["reason"] == "committed"
    assert receipt["unchanged_paths"] == ["alpha.py"]
    assert receipt["effect"] == ["beta.py"]
    assert (repo.current / "alpha.py").read_bytes() == b"a = 1\n"
    assert (repo.current / "beta.py").read_bytes() == b"b = 12\n"


def test_invalid_material_edit_still_leaves_the_entire_revision_unchanged(tmp_path):
    repo = workspace(tmp_path)
    base = repo.progress().revision
    receipt = repo.commit([Edit("alpha.py", 1, 1, "a = 1"), Edit("beta.py", 1, 1, "b = (12")],
                          expected_revision=base)
    assert receipt["reason"] == "invalid_replacement"
    assert receipt["detail"].startswith("beta.py: Python syntax")
    assert repo.progress().revision == base


def test_named_method_replacement_preserves_the_current_range_and_indentation():
    source = "class Shape:\n    def extent(self):\n        return 2\n\n    def other(self):\n        return 0\n"
    method = extract("shape.py", source, "Shape.extent")
    assert method.text == "def extent(self):\n    return 2\n"
    assert method.edit("def extent(self):\n    return 6") == Edit(
        "shape.py", 2, 3, "    def extent(self):\n        return 6")
