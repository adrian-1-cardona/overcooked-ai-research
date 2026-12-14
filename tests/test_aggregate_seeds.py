"""Multi-seed summaries require complete paired games and matching weights."""
import csv
import json

import pytest

from evaluation import aggregate_seeds as aggregate

LEVELS = ["cramped_room", "coordination_ring"]
PARTNERS = ["ppo_sp", "greedy"]


def make_seed(root, seed, *, episodes=2):
    name = f"uc_fr_bc_seed{seed}"
    directory = root / "models" / name
    checkpoint = directory / "checkpoint_000002/checkpoint-2"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(f"weights-{seed}".encode())
    (directory / "metadata.json").write_text(json.dumps({"current_iter": 2, "total_iters": 2}))
    source = {"path": str(checkpoint), "sha256": aggregate.hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    path = root / "results" / f"{name}_eval.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["level", "agent_0", "agent_1", "trial", "score", "seed", "horizon", "old_dynamics"]
    rows = []
    for index, level in enumerate(LEVELS):
        for a in [name, *PARTNERS]:
            for b in [name, *PARTNERS]:
                if name not in (a, b):
                    continue
                for trial in range(1, episodes + 1):
                    rows.append(dict(zip(fields, [level, a, b, trial, seed * 20 + index * 10,
                                                  1000 + 37 * (trial - 1), 400, True])))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".manifest.json").write_text(json.dumps({
        "layouts": LEVELS, "episodes_per_pair_per_layout": episodes,
        "episode_seeds": [1000 + 37 * i for i in range(episodes)], "horizon": 400,
        "old_dynamics": True, "score_metric": "team_sparse_return", "policy_loading": "strict_no_fallback",
        "focus_agent": name, "target_checkpoint": source}))
    return path, name, rows, source


@pytest.mark.parametrize("damage", ["missing", "duplicate", "wrong_seed", "wrong_rules", "nan", "wrong_checkpoint"])
def test_incomplete_or_incompatible_games_cannot_be_aggregated(tmp_path, damage):
    path, name, rows, source = make_seed(tmp_path, 0)
    if damage == "missing":
        rows.pop()
    elif damage == "duplicate":
        rows[-1] = dict(rows[0])
    elif damage == "wrong_seed":
        rows[0]["seed"] = 1234
    elif damage == "wrong_rules":
        rows[0]["old_dynamics"] = False
    elif damage == "nan":
        rows[0]["score"] = "nan"
    else:
        source = {**source, "sha256": "different"}
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        aggregate.validate_eval_csv(path, name, PARTNERS, LEVELS, 2, focus_target=True, checkpoint_source=source)


def test_five_seed_summary_has_equal_layout_weight_and_reuses_only_valid_results(tmp_path, monkeypatch):
    for seed in range(5):
        make_seed(tmp_path, seed)
    monkeypatch.setattr(aggregate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(aggregate, "run_seed_eval", lambda **kw: pytest.fail("validated evaluations should be reused"))
    aggregate.main(["--name", "uc_fr_bc", "--seeds", "0", "1", "2", "3", "4",
                    "--partners", *PARTNERS, "--levels", *LEVELS, "--episodes", "2",
                    "--workers", "1", "--focus-target", "--reuse-validated"])
    path = tmp_path / "results/uc_fr_bc_multiseed_summary.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 15
    macro = [row for row in rows if row["level"] == "MACRO"]
    assert len(macro) == 5
    assert all(row["n_seeds"] == "5" and float(row["mean"]) == 45 for row in macro)
    assert all(float(row["std"]) == pytest.approx(31.62) for row in macro)
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    assert manifest["complete"] and manifest["total_episodes_verified"] == 100
    assert set(manifest["sources"]) == {"0", "1", "2", "3", "4"}


def test_focused_evaluation_command_keeps_both_partner_seats(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(aggregate.subprocess, "run", lambda command, **kwargs: calls.append(command))
    aggregate.run_seed_eval(seed_agent="uc_fr_bc_seed0", partners=PARTNERS, levels=LEVELS,
                            episodes=100, workers=1, output_csv=tmp_path / "out.csv", focus_target=True)
    assert calls[0][-2:] == ["--focus-agent", "uc_fr_bc_seed0"]
    from evaluation.eval_matrix import build_matchups
    pairs = build_matchups(["u", "p", "g"], ["u", "p", "g"], focus_agent="u")
    assert set(pairs) == {("u", "u"), ("u", "p"), ("p", "u"), ("u", "g"), ("g", "u")}
