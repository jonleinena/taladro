from taladro import agent, control, orchestrator


def test_allowed_paths_per_branch_owner():
    assert control.allowed_paths("yolo9s", "p2", "yolo9s/p2/agent-3") == ("exp/yolo9s/p2/agent-3/",)
    orch = control.allowed_paths("yolo9s", "p2", "yolo9s/p2/orchestrator")
    assert "exp/yolo9s/p2/directions/" in orch and "exp/yolo9s/p2/BEST" in orch
    assert not any(p.startswith("src/") for p in orch)
    assert control.allowed_paths("yolo9s", "p2", "yolo9s/p1/agent-0") == ()
    assert control.allowed_paths("yolo9s", "p2", "master") == ()
    assert control.allowed_paths("yolo9s", "p2", "yolo9s/p2/agent-x") == ()


def test_best_map_counts_adopt():
    rows = [
        {"dev_map": "0.5666", "status": "baseline"},
        {"dev_map": "0.5690", "status": "adopt"},
        {"dev_map": "0.5680", "status": "discard"},
    ]
    assert agent.best_map(rows) == 0.569


def test_summarize_stuck_and_gain():
    rows = [{"dev_map": "0.5", "status": "baseline", "delta": "0", "idea": "", "edit": "-"}]
    rows.append({"dev_map": "0.51", "status": "keep", "delta": "+0.01", "idea": "a", "edit": "1"})
    rows += [
        {"dev_map": "0.505", "status": "discard", "delta": "-0.005", "idea": "b", "edit": "x"}
    ] * 6
    s = orchestrator.summarize(rows)
    assert s["kept"] == 1 and s["attempts"] == 7
    assert s["attempts_since_keep"] == 6 and s["stuck"]
    assert s["gain_over_base"] == 0.01
