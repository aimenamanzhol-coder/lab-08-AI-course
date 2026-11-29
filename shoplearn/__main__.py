import argparse
import hashlib
import json
import math
import sys

import numpy as np

from lab08_core import (
    ShopParams,
    greedy_policy,
    score_policy,
    run_value_iteration,
    compare_strategies,
)

from shoplearn.learners import (
    bellman_backup,
    epsilon_greedy,
    q_update,
)

from shoplearn.training import Learner, GAMMA
from shoplearn.checkpoint import save_checkpoint, load_checkpoint


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def seed_count(value):
    number = int(value)
    if number < 2:
        raise argparse.ArgumentTypeError("must be >= 2")
    return number


def alpha_value(value):
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("alpha must be in (0, 1]")
    return number


def half_life_value(value):
    number = float(value)
    if not number > 0:
        raise argparse.ArgumentTypeError("half-life must be positive")
    return number


def epsilon_value(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("epsilon must be in [0, 1]")
    return number


def train_command(args):
    if args.resume:
        agent = load_checkpoint(args.resume)

        for name in ("fee", "seed", "alpha", "half_life", "epsilon"):
            given = getattr(args, name)
            saved = getattr(agent, name)

            if given is not None and given != saved:
                raise ValueError(f"Resume mismatch: {name}")
    else:
        agent = Learner(
            fee=args.fee,
            seed=args.seed,
            alpha=0.5 if args.alpha is None else args.alpha,
            half_life=50.0 if args.half_life is None else args.half_life,
            epsilon=0.2 if args.epsilon is None else args.epsilon,
        )

    agent.train(args.days)
    save_checkpoint(agent, args.out)

    print(json.dumps({
        "days_trained": agent.days_trained,
        "fee": agent.fee,
        "seed": agent.seed,
        "checkpoint": args.out,
    }))


def evaluate_command(args):
    agent = load_checkpoint(args.file)

    policy = greedy_policy(agent.q, agent.mask)
    score = score_policy(agent.params, policy, GAMMA)

    optimum = run_value_iteration(
        agent.params, GAMMA, bellman_backup
    ).score

    q_bytes = np.ascontiguousarray(
        agent.q, dtype="<f8"
    ).tobytes()

    result = {
        "days_trained": agent.days_trained,
        "fee": agent.fee,
        "seed": agent.seed,
        "score": float(score),
        "optimum": float(optimum),
        "regret": float(optimum - score),
        "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": hashlib.sha256(q_bytes).hexdigest(),
    }

    print(json.dumps(result, allow_nan=False))


def compare_command(args):
    params = ShopParams(order_fixed_cost=args.fee)

    comparison = compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=args.days,
        seeds=tuple(range(args.n_seeds)),
    )

    print(json.dumps({
        "fee": args.fee,
        "days": args.days,
        "n_seeds": args.n_seeds,
        "optimum": comparison.optimum,
        "routes": comparison.rows(),
    }, allow_nan=False))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train and evaluate inventory policies."
    )

    commands = parser.add_subparsers(
        dest="command", required=True
    )

    train = commands.add_parser("train")
    train.add_argument("--fee", type=nonnegative_int, required=True)
    train.add_argument("--days", type=positive_int, required=True)
    train.add_argument("--seed", type=nonnegative_int, required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=alpha_value)
    train.add_argument("--half-life", type=half_life_value)
    train.add_argument("--epsilon", type=epsilon_value)
    train.set_defaults(handler=train_command)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("file")
    evaluate.set_defaults(handler=evaluate_command)

    compare = commands.add_parser("compare")
    compare.add_argument("--fee", type=nonnegative_int, required=True)
    compare.add_argument("--days", type=positive_int, required=True)
    compare.add_argument("--n-seeds", type=seed_count, required=True)
    compare.set_defaults(handler=compare_command)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        args.handler(args)
        return 0

    except (ValueError, OSError, RuntimeError,
            TypeError, OverflowError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
