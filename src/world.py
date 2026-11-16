"""A small but non-trivial world contract for Phase 0.

The world deliberately exposes consequences, not truth, reward, or a query
interface.  The evaluator may inspect private state for an audit, but an agent
receives only :class:`Observation` values returned by ``step``.

This is an experimental environment, not a claim that a finite toy world is an
open world.  Its purpose is to make the boundary explicit before adding a
learner or a model-based controller.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
from typing import Callable, Iterable, Mapping, Protocol


ObjectName = str
ContainerName = str


@dataclass(frozen=True)
class Action:
    """An action emitted by an agent.

    The representation is intentionally data-only so trajectories can be
    replayed without giving the agent access to the world's internal state.
    """

    name: str
    argument: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "argument": self.argument}


@dataclass(frozen=True)
class Observation:
    """Raw consequence data returned by one world transition."""

    time: int
    action: str
    payload: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "time": self.time,
            "action": self.action,
            "payload": dict(self.payload),
        }


class World(Protocol):
    """Minimal environment boundary available to an agent."""

    @property
    def time(self) -> int:
        ...

    def step(self, action: Action) -> Observation:
        ...


@dataclass(frozen=True)
class _HiddenState:
    locations: tuple[tuple[ObjectName, ContainerName], ...]
    open_containers: tuple[ContainerName, ...]
    latent_mode: int
    latent_key: int
    drift_counter: int


class RelationalWorld:
    """A persistent relational world with partial, noisy observations.

    Objects, containers, and relations are hidden.  Actions can change the
    world, and ``wait`` introduces deterministic pseudo-random drift.  The
    latent key is a hidden causal variable: it changes which inspection signal
    is produced, but is never returned as a value.

    There is deliberately no ``reset`` or ``query`` method.  A fresh world is
    created by the experiment harness, not by the agent during an episode.
    """

    OBJECTS = ("amber", "cobalt", "relay")
    CONTAINERS = ("atrium", "bunker", "courtyard")
    ACTIONS = ("wait", "inspect", "move", "open", "probe")

    def __init__(self, seed: int, *, latent_key: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._time = 0
        key = (
            latent_key
            if latent_key is not None
            else self._rng.randrange(0, 2**16)
        )
        if not 0 <= key < 2**16:
            raise ValueError("latent_key must be a 16-bit non-negative integer")
        locations = tuple(
            (name, self._rng.choice(self.CONTAINERS)) for name in self.OBJECTS
        )
        self._state = _HiddenState(
            locations=locations,
            open_containers=(),
            latent_mode=self._rng.randrange(0, 3),
            latent_key=key,
            drift_counter=0,
        )

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        """Advance time and return only an observation of the consequence."""

        if not isinstance(action, Action):
            raise TypeError("action must be an Action")
        if action.name not in self.ACTIONS:
            raise ValueError(f"unknown action: {action.name}")

        self._time += 1
        if action.name == "wait":
            payload = self._wait()
        elif action.name == "inspect":
            payload = self._inspect(action.argument)
        elif action.name == "move":
            payload = self._move(action.argument)
        elif action.name == "open":
            payload = self._open(action.argument)
        else:
            payload = self._probe(action.argument)
        return Observation(self._time, action.name, payload)

    def _replace(self, **changes: object) -> None:
        self._state = _HiddenState(
            locations=changes.get("locations", self._state.locations),
            open_containers=changes.get(
                "open_containers", self._state.open_containers
            ),
            latent_mode=changes.get("latent_mode", self._state.latent_mode),
            latent_key=changes.get("latent_key", self._state.latent_key),
            drift_counter=changes.get(
                "drift_counter", self._state.drift_counter
            ),
        )

    def _wait(self) -> dict[str, object]:
        # Drift affects the hidden relation but emits only a consequence bit.
        drifted = self._rng.random() < 0.35
        locations = list(self._state.locations)
        if drifted:
            object_name, old_container = self._rng.choice(locations)
            choices = [c for c in self.CONTAINERS if c != old_container]
            new_container = self._rng.choice(choices)
            locations = [
                (name, new_container if name == object_name else container)
                for name, container in locations
            ]
        self._replace(
            locations=tuple(sorted(locations)),
            drift_counter=self._state.drift_counter + int(drifted),
        )
        return {"event": "tick", "drift_observed": drifted}

    def _inspect(self, container: str) -> dict[str, object]:
        if container not in self.CONTAINERS:
            return {"event": "inspection_rejected", "accepted": False}
        count = sum(value == container for _, value in self._state.locations)
        # The signal is deliberately lossy.  It is a consequence, not a state
        # dump.  The hidden key changes the partition of observable signals.
        signal = (count + self._state.latent_key + self._state.latent_mode) % 5
        return {
            "event": "inspection_signal",
            "accepted": True,
            "container": container,
            "signal": signal,
        }

    def _move(self, argument: str) -> dict[str, object]:
        try:
            object_name, destination = argument.split(":", 1)
        except ValueError:
            return {"event": "move_rejected", "accepted": False}
        if (
            object_name not in self.OBJECTS
            or destination not in self.CONTAINERS
        ):
            return {"event": "move_rejected", "accepted": False}
        if destination not in self._state.open_containers:
            return {"event": "move_rejected", "accepted": False}
        locations = tuple(
            sorted(
                (
                    name,
                    destination if name == object_name else container,
                )
                for name, container in self._state.locations
            )
        )
        self._replace(locations=locations)
        return {"event": "move_committed", "accepted": True}

    def _open(self, container: str) -> dict[str, object]:
        if container not in self.CONTAINERS:
            return {"event": "open_rejected", "accepted": False}
        if container in self._state.open_containers:
            return {"event": "open_noop", "accepted": True}
        self._replace(
            open_containers=tuple(
                sorted((*self._state.open_containers, container))
            )
        )
        return {"event": "open_committed", "accepted": True}

    def _probe(self, argument: str) -> dict[str, object]:
        # A probe reveals one consequence bit, never the latent key itself.
        try:
            probe = int(argument)
        except ValueError:
            return {"event": "probe_rejected", "accepted": False}
        if not 0 <= probe < 16:
            return {"event": "probe_rejected", "accepted": False}
        bit = ((self._state.latent_key >> probe) & 1) == 1
        return {"event": "probe_signal", "accepted": True, "value": bit}

    def _audit_hidden_state(self) -> _HiddenState:
        """Private evaluator hook; never part of the agent-facing protocol."""

        return self._state

    def _audit_state_digest(self) -> str:
        state = self._audit_hidden_state()
        encoded = json.dumps(
            {
                "locations": state.locations,
                "open_containers": state.open_containers,
                "latent_mode": state.latent_mode,
                "latent_key": state.latent_key,
                "drift_counter": state.drift_counter,
            },
            sort_keys=True,
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _audit_prediction_distribution(self, action: Action) -> dict[str, float]:
        """Evaluator-only one-step distribution from the complete state."""

        from forward_model import observation_token
        import copy

        if action.name == "wait":
            observations = []
            for drift, probability in ((False, 0.65), (True, 0.35)):
                observations.append(
                    (
                        observation_token(
                            Observation(
                                self._time + 1,
                                action.name,
                                {"event": "tick", "drift_observed": drift},
                            )
                        ),
                        probability,
                    )
                )
            return dict(observations)
        clone = copy.deepcopy(self)
        return {observation_token(clone.step(action)): 1.0}

    def _audit_transition_branches(
        self, action: Action
    ) -> tuple[tuple[float, Observation, "RelationalWorld"], ...]:
        """Evaluator-only exact state-transition branches.

        This is used only by the finite-prior Bayesian ceiling.  The agent
        never receives hidden states or branch transitions.
        """

        import copy

        if action.name != "wait":
            clone = copy.deepcopy(self)
            return ((1.0, clone.step(action), clone),)

        branches = [(0.65, False, self._state.locations)]
        for object_name, old_container in self._state.locations:
            choices = [
                container
                for container in self.CONTAINERS
                if container != old_container
            ]
            for new_container in choices:
                locations = tuple(
                    sorted(
                        (
                            name,
                            new_container if name == object_name else container,
                        )
                        for name, container in self._state.locations
                    )
                )
                branches.append((0.35 / 6, True, locations))

        result = []
        for probability, drifted, locations in branches:
            clone = copy.deepcopy(self)
            clone._time += 1
            clone._state = _HiddenState(
                locations=locations,
                open_containers=self._state.open_containers,
                latent_mode=self._state.latent_mode,
                latent_key=self._state.latent_key,
                drift_counter=self._state.drift_counter + int(drifted),
            )
            result.append(
                (
                    probability,
                    Observation(
                        clone._time,
                        action.name,
                        {"event": "tick", "drift_observed": drifted},
                    ),
                    clone,
                )
            )
        return tuple(result)

    @staticmethod
    def random_action(rng: random.Random) -> Action:
        name = rng.choice(RelationalWorld.ACTIONS)
        if name in {"inspect", "open"}:
            argument = rng.choice(RelationalWorld.CONTAINERS)
        elif name == "move":
            argument = (
                f"{rng.choice(RelationalWorld.OBJECTS)}:"
                f"{rng.choice(RelationalWorld.CONTAINERS)}"
            )
        elif name == "probe":
            argument = str(rng.randrange(16))
        else:
            argument = ""
        return Action(name, argument)


@dataclass(frozen=True)
class _NumericState:
    position: int
    velocity: int
    friction: int
    latent_mode: int
    latent_key: int


class NumericDynamicsWorld:
    """A second world with hidden inertia, friction, and stochastic drift."""

    ACTIONS = ("wait", "push_left", "push_right", "measure")

    def __init__(self, seed: int, *, latent_key: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._time = 0
        key = (
            latent_key
            if latent_key is not None
            else self._rng.randrange(0, 2**16)
        )
        self._state = _NumericState(
            position=self._rng.randrange(-3, 4),
            velocity=self._rng.randrange(-2, 3),
            friction=self._rng.randrange(0, 2),
            latent_mode=self._rng.randrange(0, 3),
            latent_key=key,
        )

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action):
            raise TypeError("action must be an Action")
        if action.name not in self.ACTIONS:
            raise ValueError(f"unknown action: {action.name}")
        self._time += 1
        acceleration = {
            "wait": 0,
            "push_left": -1,
            "push_right": 1,
            "measure": 0,
        }[action.name]
        state = self._state
        noise = self._rng.choice((-1, 0, 0, 0, 1))
        velocity = max(-6, min(6, state.velocity + acceleration))
        if state.friction and velocity:
            velocity -= 1 if velocity > 0 else -1
        position = state.position + velocity + noise
        self._state = _NumericState(
            position=position,
            velocity=velocity,
            friction=state.friction,
            latent_mode=state.latent_mode,
            latent_key=state.latent_key,
        )
        band = -1 if position < -3 else 1 if position > 3 else 0
        velocity_band = -1 if velocity < 0 else 1 if velocity > 0 else 0
        # The observation is a coarse consequence; exact position, velocity,
        # friction, and latent key remain hidden.
        return Observation(
            self._time,
            action.name,
            {
                "event": "motion",
                "accepted": True,
                "position_band": band,
                "velocity_band": velocity_band,
                "noise": noise,
            },
        )

    def _audit_hidden_state(self) -> _NumericState:
        return self._state

    def _audit_state_digest(self) -> str:
        encoded = json.dumps(
            {
                "position": self._state.position,
                "velocity": self._state.velocity,
                "friction": self._state.friction,
                "latent_mode": self._state.latent_mode,
                "latent_key": self._state.latent_key,
            },
            sort_keys=True,
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _audit_prediction_distribution(self, action: Action) -> dict[str, float]:
        from forward_model import observation_token

        state = self._state
        acceleration = {
            "wait": 0,
            "push_left": -1,
            "push_right": 1,
            "measure": 0,
        }[action.name]
        velocity = max(-6, min(6, state.velocity + acceleration))
        if state.friction and velocity:
            velocity -= 1 if velocity > 0 else -1
        result: dict[str, float] = {}
        for noise, probability in ((-1, 0.2), (0, 0.6), (1, 0.2)):
            position = state.position + velocity + noise
            band = -1 if position < -3 else 1 if position > 3 else 0
            velocity_band = -1 if velocity < 0 else 1 if velocity > 0 else 0
            token = observation_token(
                Observation(
                    self._time + 1,
                    action.name,
                    {
                        "event": "motion",
                        "accepted": True,
                        "position_band": band,
                        "velocity_band": velocity_band,
                        "noise": noise,
                    },
                )
            )
            result[token] = result.get(token, 0.0) + probability
        return result

    def _audit_transition_branches(
        self, action: Action
    ) -> tuple[tuple[float, Observation, "NumericDynamicsWorld"], ...]:
        """Evaluator-only exact branches for the stochastic transition."""

        import copy

        state = self._state
        acceleration = {
            "wait": 0,
            "push_left": -1,
            "push_right": 1,
            "measure": 0,
        }[action.name]
        velocity = max(-6, min(6, state.velocity + acceleration))
        if state.friction and velocity:
            velocity -= 1 if velocity > 0 else -1

        result = []
        for noise, probability in ((-1, 0.2), (0, 0.6), (1, 0.2)):
            position = state.position + velocity + noise
            band = -1 if position < -3 else 1 if position > 3 else 0
            velocity_band = -1 if velocity < 0 else 1 if velocity > 0 else 0
            clone = copy.deepcopy(self)
            clone._time += 1
            clone._state = _NumericState(
                position=position,
                velocity=velocity,
                friction=state.friction,
                latent_mode=state.latent_mode,
                latent_key=state.latent_key,
            )
            result.append(
                (
                    probability,
                    Observation(
                        clone._time,
                        action.name,
                        {
                            "event": "motion",
                            "accepted": True,
                            "position_band": band,
                            "velocity_band": velocity_band,
                            "noise": noise,
                        },
                    ),
                    clone,
                )
            )
        return tuple(result)

    @staticmethod
    def random_action(rng: random.Random) -> Action:
        return Action(rng.choice(NumericDynamicsWorld.ACTIONS))


@dataclass(frozen=True)
class _ProtocolState:
    connected: bool
    sequence: int
    buffer_size: int
    protocol_mode: int
    latent_key: int


class ProtocolWorld:
    """A third mechanics: an undocumented stateful text protocol."""

    ACTIONS = ("connect", "send", "flush", "wait")
    MESSAGES = ("PING", "DATA", "CLOSE")

    def __init__(self, seed: int, *, latent_key: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._time = 0
        key = (
            latent_key
            if latent_key is not None
            else self._rng.randrange(0, 2**16)
        )
        self._state = _ProtocolState(
            connected=False,
            sequence=self._rng.randrange(0, 3),
            buffer_size=0,
            protocol_mode=self._rng.randrange(0, 2),
            latent_key=key,
        )

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action):
            raise TypeError("action must be an Action")
        if action.name not in self.ACTIONS:
            raise ValueError(f"unknown action: {action.name}")
        self._time += 1
        state = self._state
        if action.name == "connect":
            connected = not state.connected
            self._state = _ProtocolState(
                connected=connected,
                sequence=state.sequence + int(connected),
                buffer_size=state.buffer_size,
                protocol_mode=state.protocol_mode,
                latent_key=state.latent_key,
            )
            return Observation(
                self._time,
                action.name,
                {"event": "handshake", "status": "ok" if connected else "closed"},
            )
        if action.name == "send":
            accepted = state.connected and action.argument in self.MESSAGES
            buffer_size = (
                state.buffer_size + int(accepted)
                if accepted
                else state.buffer_size
            )
            self._state = _ProtocolState(
                connected=state.connected,
                sequence=state.sequence + int(accepted),
                buffer_size=buffer_size,
                protocol_mode=state.protocol_mode,
                latent_key=state.latent_key,
            )
            return Observation(
                self._time,
                action.name,
                {
                    "event": "frame",
                    "status": "accepted" if accepted else "rejected",
                    "buffer_band": min(buffer_size, 2),
                },
            )
        if action.name == "flush":
            status = (
                "ack"
                if state.connected and state.buffer_size > 0
                else "empty"
            )
            code = (state.sequence + state.protocol_mode) % 3
            self._state = _ProtocolState(
                connected=state.connected,
                sequence=state.sequence,
                buffer_size=0,
                protocol_mode=state.protocol_mode,
                latent_key=state.latent_key,
            )
            return Observation(
                self._time,
                action.name,
                {"event": "response", "status": status, "protocol_code": code},
            )
        timed_out = state.connected and self._rng.random() < 0.2
        self._state = _ProtocolState(
            connected=False if timed_out else state.connected,
            sequence=state.sequence,
            buffer_size=state.buffer_size,
            protocol_mode=state.protocol_mode,
            latent_key=state.latent_key,
        )
        return Observation(
            self._time,
            action.name,
            {"event": "timeout" if timed_out else "idle", "status": "ok"},
        )

    def _audit_hidden_state(self) -> _ProtocolState:
        return self._state

    def _audit_state_digest(self) -> str:
        encoded = json.dumps(
            {
                "connected": self._state.connected,
                "sequence": self._state.sequence,
                "buffer_size": self._state.buffer_size,
                "protocol_mode": self._state.protocol_mode,
                "latent_key": self._state.latent_key,
            },
            sort_keys=True,
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _audit_prediction_distribution(self, action: Action) -> dict[str, float]:
        from forward_model import observation_token
        import copy

        if action.name != "wait":
            clone = copy.deepcopy(self)
            return {observation_token(clone.step(action)): 1.0}
        result: dict[str, float] = {}
        for timed_out, probability in ((False, 0.8), (True, 0.2)):
            token = observation_token(
                Observation(
                    self._time + 1,
                    action.name,
                    {
                        "event": "timeout" if timed_out else "idle",
                        "status": "ok",
                    },
                )
            )
            result[token] = probability
        return result

    def _audit_transition_branches(
        self, action: Action
    ) -> tuple[tuple[float, Observation, "ProtocolWorld"], ...]:
        """Evaluator-only exact branches for the protocol transition."""

        import copy

        if action.name != "wait":
            clone = copy.deepcopy(self)
            return ((1.0, clone.step(action), clone),)

        state = self._state
        result = []
        for timed_out, probability in ((False, 0.8), (True, 0.2)):
            clone = copy.deepcopy(self)
            clone._time += 1
            clone._state = _ProtocolState(
                connected=False if timed_out else state.connected,
                sequence=state.sequence,
                buffer_size=state.buffer_size,
                protocol_mode=state.protocol_mode,
                latent_key=state.latent_key,
            )
            result.append(
                (
                    probability,
                    Observation(
                        clone._time,
                        action.name,
                        {
                            "event": "timeout" if timed_out else "idle",
                            "status": "ok",
                        },
                    ),
                    clone,
                )
            )
        return tuple(result)

    @staticmethod
    def random_action(rng: random.Random) -> Action:
        name = rng.choice(ProtocolWorld.ACTIONS)
        argument = rng.choice(ProtocolWorld.MESSAGES) if name == "send" else ""
        return Action(name, argument)


@dataclass(frozen=True)
class Trajectory:
    actions: tuple[Action, ...]
    observations: tuple[Observation, ...]
    hidden_state_digest: str
    latent_key: int

    def public_history(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "action": action.to_dict(),
                "observation": observation.to_dict(),
            }
            for action, observation in zip(self.actions, self.observations)
        )


class RandomAgent:
    """A deliberately weak baseline used only to audit environment difficulty."""

    def __init__(
        self,
        seed: int,
        action_factory: Callable[[random.Random], Action] | None = None,
    ) -> None:
        self._rng = random.Random(seed)
        self._action_factory = action_factory

    def next_action(self) -> Action:
        if self._action_factory is not None:
            return self._action_factory(self._rng)
        name = self._rng.choice(RelationalWorld.ACTIONS)
        if name in {"inspect", "open"}:
            argument = self._rng.choice(RelationalWorld.CONTAINERS)
        elif name == "move":
            argument = (
                f"{self._rng.choice(RelationalWorld.OBJECTS)}:"
                f"{self._rng.choice(RelationalWorld.CONTAINERS)}"
            )
        elif name == "probe":
            argument = str(self._rng.randrange(16))
        else:
            argument = ""
        return Action(name, argument)


def run_random_episode(
    world: World, *, agent_seed: int, steps: int
) -> Trajectory:
    if not 1 <= steps <= 10_000:
        raise ValueError("steps must be between 1 and 10000")
    factory = getattr(world, "random_action", None)
    agent = RandomAgent(agent_seed, action_factory=factory)
    actions: list[Action] = []
    observations: list[Observation] = []
    for _ in range(steps):
        action = agent.next_action()
        actions.append(action)
        observations.append(world.step(action))
    hidden = world._audit_hidden_state()
    return Trajectory(
        tuple(actions),
        tuple(observations),
        world._audit_state_digest(),
        getattr(hidden, "latent_key", 0),
    )


def run_action_episode(world: World, actions: Iterable[Action]) -> Trajectory:
    """Replay an evaluator-owned action sequence without exposing state."""

    action_list = tuple(actions)
    if not action_list:
        raise ValueError("actions must not be empty")
    observations = tuple(world.step(action) for action in action_list)
    hidden = world._audit_hidden_state()
    return Trajectory(
        action_list,
        observations,
        world._audit_state_digest(),
        getattr(hidden, "latent_key", 0),
    )


class MajorityStateDecoder:
    """A separate, intentionally transparent decoder baseline.

    It is trained on public histories and hidden-state labels available only to
    the evaluator.  It cannot inspect the world.  With unique latent keys the
    optimal empirical fallback is the training-set majority, making the audit
    explicit rather than relying on a visual claim.
    """

    def __init__(self) -> None:
        self._majority_digest: str | None = None
        self._majority_key: int | None = None

    def fit(self, trajectories: Iterable[Trajectory]) -> None:
        traces = tuple(trajectories)
        if not traces:
            raise ValueError("at least one trajectory is required")
        self._majority_digest = _majority(
            trace.hidden_state_digest for trace in traces
        )
        self._majority_key = _majority(trace.latent_key for trace in traces)

    def predict_state_digest(self, _history: object) -> str:
        if self._majority_digest is None:
            raise RuntimeError("decoder is not fitted")
        return self._majority_digest

    def predict_latent_key(self, _history: object) -> int:
        if self._majority_key is None:
            raise RuntimeError("decoder is not fitted")
        return self._majority_key


def _majority(values: Iterable[object]):
    counts: dict[object, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return max(counts, key=lambda value: (counts[value], repr(value)))