from taladro import agent


def test_results_roundtrip_and_best(tmp_path):
    path = tmp_path / "results.tsv"
    agent.append_result(path, {"dev_map": "0.56664", "status": "baseline", "idea": "a\tb"})
    agent.append_result(path, {"dev_map": "0.56700", "status": "keep"})
    agent.append_result(path, {"dev_map": "0.57000", "status": "discard"})
    agent.append_result(path, {"dev_map": "", "status": "crash"})
    rows = agent.read_results(path)
    assert [r["status"] for r in rows] == ["baseline", "keep", "discard", "crash"]
    assert agent.best_map(rows) == 0.567


def test_decide_is_strict():
    assert agent.decide(0.5, None) == "keep"
    assert agent.decide(0.5001, 0.5) == "keep"
    assert agent.decide(0.5, 0.5) == "discard"


def test_idea_of_docstring():
    assert (
        agent.idea_of('"""Shift cls bias.\n\nMore."""\ndef edit(m, c): pass\n') == "Shift cls bias."
    )
    assert agent.idea_of("def edit(m, c): pass\n") == ""


def test_edit_name_pattern():
    assert agent.EDIT_NAME.match("0001_bn_recalib.py")
    assert not agent.EDIT_NAME.match("1_bn.py")
    assert not agent.EDIT_NAME.match("0001_BN.py")


def test_best_map_restarts_at_latest_baseline():
    rows = [
        {"dev_map": "0.56739", "status": "baseline"},
        {"dev_map": "0.56750", "status": "keep"},
        {"dev_map": "0.56762", "status": "baseline"},
        {"dev_map": "0.56755", "status": "discard"},
    ]
    assert agent.best_map(rows) == 0.56762
    rows[2]["dev_map"] = "0.56700"
    assert agent.best_map(rows) == 0.567
