"""Exact execution plan and process-local policies for the extension."""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from itertools import product
from unittest.mock import patch

import numpy as np

import model.InfoSourceSamplingLearning as model
from paper_b import structural_designs as structure
from paper_b.experiments import run_v6_pilot as native
from paper_b.experiments import v62_policies as frozen


CHECKPOINTS = (0, 1, 2, 3, 6, 11, 26, 51, 100, 200, 400)
SEED_STREAM = "numpy-PCG64/SeedSequence([0x50425345,1,seed,citizen,audit])"
POLICIES = ("adaptive", "frozen", "neutral", "random_adaptive", "random_frozen")
RANDOM = frozenset(POLICIES[3:])


@dataclass(frozen=True)
class Cell:
    suite: str
    level: str
    policy: str
    block: str
    h: float | None = None
    prior_shift: int = 3
    jammer_mean: int = 4
    epsilon: float = .05
    archive_variant: str | None = None

    @property
    def native_mode(self):
        return "frozen" if self.policy == "frozen" else "adaptive"

    @property
    def full(self):
        return self.block in ("focal_replay", "random_controls")

    @property
    def id(self):
        level = f"h{int(round(self.h * 100)):02d}" if self.suite == "H" else self.level
        return (f"{self.suite}_{level}_{self.policy}_m{self.prior_shift}"
                f"_d{self.jammer_mean}_e{int(round(self.epsilon * 100)):02d}")

    def archive_key(self, seed):
        if self.archive_variant is not None:
            return frozen_job_key(seed, (self.archive_variant, self.suite,
                                         self.level, self.native_mode))
        return None


def frozen_job_key(seed, native_cell):
    return "__".join(map(str, (seed, *native_cell)))


def cells():
    result = []
    for suite, level, policy in product(("H", "G"), ("low", "high"), POLICIES):
        variant = {"adaptive": "baseline", "frozen": "baseline",
                   "neutral": "neutral"}.get(policy)
        result.append(Cell(suite, level, policy,
                           "focal_replay" if variant else "random_controls",
                           h={"low": .50, "high": .90}[level] if suite == "H" else None,
                           archive_variant=variant))
    for level, h in (("low", .50), ("high", .90)):
        result.append(Cell("H", level, "adaptive", "epsilon_replay", h=h,
                           epsilon=.35, archive_variant="epsilon35"))
    for policy in ("adaptive", "neutral"):
        for h in (.60, .70, .80):
            result.append(Cell("H", "high", policy, "sweep_h", h=h))
        for level, h in (("low", .50), ("high", .90)):
            for shift in (0, 1, 2):
                result.append(Cell("H", level, policy, "sweep_m", h=h, prior_shift=shift))
            for mean in (2, 6, 8):
                result.append(Cell("H", level, policy, "sweep_mu", h=h, jammer_mean=mean))
            if policy == "adaptive":
                for eps in (.10, .20, .50):
                    result.append(Cell("H", level, policy, "sweep_epsilon", h=h, epsilon=eps))
    if len(result) != 58 or len({c.id for c in result}) != 58:
        raise RuntimeError("Extension cell inventory mismatch")
    return result


def plan(manifest):
    seeds = tuple(manifest["seeds"])
    if (manifest["design_id"] != "7e2e4f6724e3" or manifest["horizon"] != 400
            or seeds != frozen.SEEDS):
        raise ValueError("Expected the archived Study 2 design, horizon and seed cohort")
    grid = {tuple(c) for c in manifest["grid"]}
    if grid != set(frozen.cells()):
        raise ValueError("Archived Study 2 cell grid differs from the frozen runner")
    ordered = sorted(cells(), key=lambda c: (
        {"focal_replay": 0, "epsilon_replay": 1, "random_controls": 2}.get(c.block, 3), c.id))
    runs = []
    for cell in ordered:
        if cell.archive_variant is not None and (
            cell.archive_variant, cell.suite, cell.level, cell.native_mode
        ) not in grid:
            raise ValueError(f"Missing Study 2 anchor: {cell.id}")
        for seed in seeds:
            runs.append(dict(config=asdict(cell), key=f"{seed}__{cell.id}", seed=seed,
                             archive_key=cell.archive_key(seed), full_history=cell.full))
    if (len(runs), len({r["key"] for r in runs}), sum(bool(r["archive_key"]) for r in runs),
            sum(r["full_history"] for r in runs)) != (5800, 5800, 1400, 2000):
        raise RuntimeError("Extension execution inventory mismatch")
    return runs


def permutation(seed, citizen, ordinal, n):
    sequence = np.random.SeedSequence([0x50425345, 1, seed, citizen, ordinal])
    return np.random.Generator(np.random.PCG64(sequence)).permutation(n)


def slot_map(seed, suite, level, cfg, gateways, h=None):
    """Reconstruct peer slot order before the native source-ID sort."""
    actual = cfg["structural_source_map"]
    ordered = {}
    for ego, sources in actual.items():
        if suite == "H":
            peers = structure._homophilous_peers_for_ego(
                seed=seed, ego=ego, group_ids=cfg["fixed_group_ids"],
                peer_degree=2, same_group_probability=h)
        elif ego in gateways:
            peers = structure._ranked(seed=seed, ego=ego, salt=4302,
                                      candidates=(p for p in actual if p not in gateways))[:2]
        else:
            native_gateways = structure._ranked(seed=seed, ego=ego, salt=4301,
                                                candidates=gateways)
            peers = (native_gateways[:2] if level == "high" else [
                native_gateways[0],
                structure._ranked(seed=seed, ego=ego, salt=4302,
                                  candidates=(p for p in actual if p not in gateways and p != ego))[0],
            ])
        canonical = tuple([p for p in (structure.EXPERT_POS, structure.JAMMER_POS)
                           if p in sources] + list(peers))
        if len(canonical) != len(sources) or set(canonical) != set(sources):
            raise ValueError(f"Native source slot reconstruction failed: {suite}/{level}/{ego}")
        ordered[ego] = canonical
    return ordered


def configuration(seed, cell, horizon):
    cfg, env, regime, gateways = native.config_for(
        seed, cell.suite, cell.level, "high" if cell.suite == "H" else "flat", horizon)
    if cell.suite == "H" and cell.h != {"low": .50, "high": .90}[cell.level]:
        cfg["structural_source_map"] = structure.exp4_homophily_source_maps(
            seed=seed, n_citizens=native.N, group_ids=cfg["fixed_group_ids"],
            peer_degree=2, low_homophily=.50, high_homophily=cell.h)[cell.level]
    if cell.suite == "H" and cell.prior_shift != 3:
        cfg["mu_theta"] = structure.exp4_initial_beliefs(
            seed=seed, n_citizens=native.N, group_ids=cfg["fixed_group_ids"],
            segregation="high", high_group_shift=float(cell.prior_shift), residual_sd=1.)
    cfg["epsilon"] = cell.epsilon
    return cfg, env, regime, gateways


class RandomOrder:
    def __init__(self, seed, slots, frozen_order):
        self.seed = seed
        self.slots = slots
        self.frozen = frozen_order
        self.orders = {}
        self.ordinals = {}

    def complete_audit(self, citizen):
        if citizen.theta_or_delta != 1:
            return
        pos = int(citizen.pos)
        ordinal = self.ordinals.get(pos, -1) + 1
        self.ordinals[pos] = ordinal
        if ordinal and self.frozen:
            return
        by_pos = {int(source.pos): source for source in citizen.info_source}
        slots = self.slots[pos]
        if set(by_pos) != set(slots):
            raise ValueError("Eligible source set differs from the paired slot map")
        self.orders[pos] = [by_pos[slots[i]] for i in permutation(self.seed, pos, ordinal, len(slots))]

    @contextmanager
    def install(self):
        rank = model.Citizen._behavioral_ranking
        commit = model.Citizen.commit_pending_update

        def order(citizen):
            result = self.orders.get(int(citizen.pos))
            return list(result) if result is not None else rank(citizen)

        def after_commit(citizen):
            commit(citizen)
            self.complete_audit(citizen)

        with patch.object(model.Citizen, "_behavioral_ranking", order), patch.object(
            model.Citizen, "commit_pending_update", after_commit
        ):
            yield


@contextmanager
def policy_scope(cell, cfg, seed, slots):
    """Keep native source methods for every replay and all unchanged mechanisms."""
    order = RandomOrder(seed, slots, cell.policy == "random_frozen") if cell.policy in RANDOM else None
    original_emit = model.DisruptiveJammer.mu_out

    def emit(jammer, n_req, requester):
        if jammer.model.period > 0 and jammer.model.jammer_regime == "fixed_biased":
            return list(jammer.model.rng.normal(cell.jammer_mean, 1., int(n_req))) if n_req > 0 else []
        return original_emit(jammer, n_req, requester)

    with ExitStack() as stack:
        if cell.policy == "neutral":
            stack.enter_context(frozen.scope("neutral"))
        if order is not None:
            stack.enter_context(order.install())
        stack.enter_context(patch.object(native, "config_for", lambda *args: cfg))
        stack.enter_context(patch.object(model, "MIN_SD", 1e-8))
        stack.enter_context(patch.object(model, "MIN_VAR", 1e-8 ** 2))
        if cell.jammer_mean != 4:
            stack.enter_context(patch.object(model.DisruptiveJammer, "mu_out", emit))
        yield order
