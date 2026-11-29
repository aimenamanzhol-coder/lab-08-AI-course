import json
import math
import hashlib
from pathlib import Path

import numpy as np

from shoplearn.training import Learner


FORMAT_VERSION = 1


def save_checkpoint(agent, filename):
    """Save the complete training state."""
    data = {
        "version": FORMAT_VERSION,
        "fee": agent.fee,
        "seed": agent.seed,
        "alpha": agent.alpha,
        "half_life": (
            "inf" if math.isinf(agent.half_life)
            else agent.half_life
        ),
        "epsilon": agent.epsilon,
        "days_trained": agent.days_trained,
        "q": np.where(agent.mask, agent.q, 0.0).tolist(),
        "visits": agent.visits.tolist(),
        "state": agent.state,
        "env_state": agent.env.get_state(),
        "agent_rng": agent.agent_rng.bit_generator.state,
    }

    payload = json.dumps(data, sort_keys=True, allow_nan=False)

    document = {
        "data": data,
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }

    path = Path(filename)
    path.write_text(
        json.dumps(document, indent=2, allow_nan=False),
        encoding="utf-8"
    )


def load_checkpoint(filename):
    """Restore a saved learner without replaying earlier days."""
    try:
        document = json.loads(
            Path(filename).read_text(encoding="utf-8")
        )

        data = document["data"]
        payload = json.dumps(data, sort_keys=True, allow_nan=False)
        checksum = hashlib.sha256(payload.encode("utf-8")).hexdigest()

        if checksum != document["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")

        if data["version"] != FORMAT_VERSION:
            raise ValueError("Unsupported checkpoint version")

        agent = Learner(
            fee=data["fee"],
            seed=data["seed"],
            alpha=data["alpha"],
            half_life=float(data["half_life"]),
            epsilon=data["epsilon"],
        )

        q = np.asarray(data["q"], dtype=float)
        visits = np.asarray(data["visits"], dtype=float)

        if q.shape != agent.mask.shape:
            raise ValueError("Invalid Q-table shape")

        if visits.shape != agent.mask.shape:
            raise ValueError("Invalid visits shape")

        if not np.isfinite(q).all():
            raise ValueError("Invalid Q-table values")

        if not np.isfinite(visits).all() or (visits < 0).any():
            raise ValueError("Invalid visit counts")

        agent.q = q
        agent.q[~agent.mask] = -np.inf
        agent.visits = visits
        agent.days_trained = data["days_trained"]
        agent.state = data["state"]

        agent.env.set_state(data["env_state"])
        agent.agent_rng.bit_generator.state = data["agent_rng"]

        return agent

    except FileNotFoundError:
        raise ValueError("Checkpoint file not found") from None

    except (OSError, ValueError, KeyError, TypeError,
            OverflowError, AttributeError) as exc:
        raise ValueError(f"Invalid checkpoint: {exc}") from None
