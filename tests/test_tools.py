from dataclasses import replace

import chandra_gupta.agent.tools as tools


def test_calculator_operations():
    assert tools.calculator.invoke({"first_num": 6, "second_num": 3, "operation": "add"})["result"] == 9
    assert tools.calculator.invoke({"first_num": 6, "second_num": 3, "operation": "sub"})["result"] == 3
    assert tools.calculator.invoke({"first_num": 6, "second_num": 3, "operation": "mul"})["result"] == 18
    assert tools.calculator.invoke({"first_num": 6, "second_num": 3, "operation": "div"})["result"] == 2
    assert "error" in tools.calculator.invoke({"first_num": 6, "second_num": 0, "operation": "div"})


def test_save_markdown_note_blocks_path_traversal(tmp_path, monkeypatch):
    notes_dir = tmp_path / "notes"
    patched = replace(
        tools.settings,
        data_dir=tmp_path,
        vector_store_dir=tmp_path / "vector_stores",
        notes_dir=notes_dir,
    )
    monkeypatch.setattr(tools, "settings", patched)

    res = tools.save_markdown_note.invoke(
        {"filename": "../../escape_attempt", "content": "# Safe note"}
    )
    saved = notes_dir / "escape_attempt.md"
    assert res["filename"] == "escape_attempt.md"
    assert saved.exists()
    assert saved.read_text(encoding="utf-8") == "# Safe note"
