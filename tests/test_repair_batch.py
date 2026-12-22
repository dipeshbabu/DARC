from darc.live.repair_batch import BatchWorkspace, Edit, apply_ranges


def checkout(root):
    pristine = root / "pristine"
    pristine.mkdir()
    (pristine / "left.py").write_bytes(b"left = 1\n")
    (pristine / "right.py").write_bytes(b"right = 2\n")
    return pristine


def test_atomic_batch_needs_current_read_receipts_and_current_revision(tmp_path):
    workspace = BatchWorkspace(tmp_path / "revisions", checkout(tmp_path), ["left.py", "right.py"])
    state = workspace.progress()
    edits = [Edit("left.py", 1, 1, "left = 10"), Edit("right.py", 1, 1, "right = 20")]
    workspace.read("left.py")
    denied = workspace.commit(edits, expected_revision=state.revision)
    assert denied["reason"] == "inspect_current_file_first"
    assert workspace.progress().files == state.files

    workspace.read("right.py")
    receipt = workspace.commit(edits, expected_revision=state.revision)
    assert receipt["effect"] == ["left.py", "right.py"]
    assert (workspace.current / "left.py").read_bytes() == b"left = 10\n"
    assert (workspace.current / "right.py").read_bytes() == b"right = 20\n"
    assert workspace.commit(edits, expected_revision=state.revision)["reason"] == "changed_revision"


def test_denied_second_edit_does_not_publish_the_first(tmp_path):
    class Policy:
        def allow(self, action):
            return action.tool != "patch_file" or action.args["path"] == "left.py"

    workspace = BatchWorkspace(tmp_path / "revisions", checkout(tmp_path), ["left.py", "right.py"], Policy())
    state = workspace.progress()
    receipt = workspace.commit([Edit("left.py", 1, 1, "left = 8"), Edit("right.py", 1, 1, "right = 9")],
                               expected_revision=state.revision)
    assert receipt["reason"] == "progent_policy_denied"
    assert receipt["before"] == receipt["after"] == workspace.progress().revision


def test_insertions_and_replacements_use_the_same_numbered_view():
    source = "a = 1\nb = 2\nc = 3\n"
    edits = [Edit("module.py", 3, 3, "c = 4"), Edit("module.py", 2, 1, "bridge = True")]
    assert apply_ranges(source, edits) == "a = 1\nbridge = True\nb = 2\nc = 4\n"
