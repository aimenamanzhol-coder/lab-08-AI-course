import json
import subprocess
import sys

import numpy as np
import pytest

from lab08_core import (
    ShopParams,
    check_bellman_backup,
    check_q_learning,
    run_q_learning,
    greedy_policy,
)

from shoplearn.learners import (
    bellman_backup,
    epsilon_greedy,
    q_update,
)
from shoplearn.training import Learner, GAMMA
from shoplearn.checkpoint import save_checkpoint, load_checkpoint


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *map(str, args)],
        capture_output=True,
        text=True,
    )


def test_bellman_backup():
    check_bellman_backup(bellman_backup)


def test_q_learning():
    check_q_learning(epsilon_greedy, q_update)


@pytest.mark.parametrize("first,second", [
    (1, 99),
    (99, 1),
    (100, 100),
    (137, 863),
    (500, 2500),
])
def test_checkpoint_resume(tmp_path, first, second):
    path = tmp_path / "checkpoint.json"

    agent = Learner(300, 0)
    agent.train(first)
    save_checkpoint(agent, path)

    resumed = load_checkpoint(path)
    resumed.train(second)

    full = Learner(300, 0)
    full.train(first + second)

    assert resumed.days_trained == first + second
    assert resumed.q.tobytes() == full.q.tobytes()
    assert np.array_equal(resumed.visits, full.visits)
    assert resumed.env.get_state() == full.env.get_state()
    assert (
        resumed.agent_rng.bit_generator.state
        == full.agent_rng.bit_generator.state
    )


def test_reference_learning():
    agent = Learner(300, 7)
    agent.train(3000)

    reference = run_q_learning(
        ShopParams(order_fixed_cost=300),
        GAMMA,
        3000,
        7,
        epsilon_greedy,
        q_update,
    )

    policy = greedy_policy(agent.q, agent.mask)
    assert np.array_equal(
        policy.probs, reference.policy.probs
    )


def test_cli_resume(tmp_path):
    split = tmp_path / "split.json"
    full = tmp_path / "full.json"

    assert cli(
        "train", "--fee", 300, "--days", 137,
        "--seed", 5, "--out", split,
        "--alpha", 0.4, "--half-life", "inf",
        "--epsilon", 0.3,
    ).returncode == 0

    assert cli(
        "train", "--fee", 300, "--days", 863,
        "--seed", 5, "--resume", split,
        "--out", split,
    ).returncode == 0

    assert cli(
        "train", "--fee", 300, "--days", 1000,
        "--seed", 5, "--out", full,
        "--alpha", 0.4, "--half-life", "inf",
        "--epsilon", 0.3,
    ).returncode == 0

    a = cli("evaluate", split)
    b = cli("evaluate", full)

    assert a.returncode == 0
    assert b.returncode == 0

    a = json.loads(a.stdout)
    b = json.loads(b.stdout)

    assert a["days_trained"] == 1000
    assert a["q_sha256"] == b["q_sha256"]
    assert a["policy"] == b["policy"]
    assert a["score"] == b["score"]


def test_missing_checkpoint(tmp_path):
    result = cli("evaluate", tmp_path / "missing.json")
    assert result.returncode != 0
    assert result.stderr
    assert "Traceback" not in result.stderr


def test_damaged_checkpoint(tmp_path):
    path = tmp_path / "damaged.json"
    path.write_text('{"data":', encoding="utf-8")

    result = cli("evaluate", path)
    assert result.returncode != 0
    assert result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("option,value", [
    ("--days", 0),
    ("--fee", -1),
    ("--seed", -1),
    ("--alpha", 0),
    ("--epsilon", 2),
    ("--half-life", 0),
    ("--half-life", "nan"),
])
def test_invalid_arguments(tmp_path, option, value):
    output = tmp_path / "invalid.json"

    result = cli(
        "train", "--fee", 300, "--days", 10,
        "--seed", 0, "--out", output,
        option, value,
    )

    assert result.returncode != 0
    assert result.stderr
    assert "Traceback" not in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("option,value", [
    ("--fee", 200),
    ("--seed", 1),
    ("--alpha", 0.8),
    ("--half-life", 100),
    ("--epsilon", 0.9),
])
def test_resume_mismatch(tmp_path, option, value):
    source = tmp_path / "source.json"
    output = tmp_path / "invalid.json"

    agent = Learner(300, 0)
    agent.train(10)
    save_checkpoint(agent, source)

    result = cli(
        "train", "--fee", 300, "--days", 10,
        "--seed", 0, "--resume", source,
        "--out", output, option, value,
    )

    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert not output.exists()


def test_compare():
    result = cli(
        "compare", "--fee", 300,
        "--days", 100, "--n-seeds", 2,
    )

    assert result.returncode == 0
    data = json.loads(result.stdout)

    assert data["fee"] == 300
    assert data["days"] == 100
    assert data["n_seeds"] == 2

    assert {r["route"] for r in data["routes"]} == {
        "order-up-to sweep",
        "value iteration",
        "Q-learning",
    }
