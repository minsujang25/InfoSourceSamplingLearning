"""Passive path accounting and audit-event observation."""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import math
from unittest.mock import patch

import numpy as np

import model.InfoSourceSamplingLearning as native
from paper_b.extension_v8.design import CHECKPOINTS, RANDOM
from paper_b.experiments.v62_observer import source_class


ORIGINS = ("prior", "expert_direct", "expert_relayed", "jammer_direct", "jammer_relayed")
MASS_FIELDS = tuple(f"{tag}_{name}" for tag in ("c", "z") for name in ORIGINS) + ("innovation", "gamma")
CITIZEN_FIELDS = ("period", "citizen", "group", "role", "audit", "audit_ordinal",
                  "mu_pre", "sd_pre", "mu_post", "sd_post", "q_jammer", "Q_jammer") + MASS_FIELDS
SOURCE_FIELDS = ("period", "citizen", "source", "slot", "source_class", "sample_position",
                 "snapshot_mu", "snapshot_sd", "position_gap", "delta_pre", "delta_post",
                 "score_pre", "score_post", "latent_pre", "latent_post", "behavior_pre",
                 "behavior_post", "substantive_probability", "sampling_probability",
                 "requested", "delivered", "mean_delivered", "assigned_precision")
EVENT_FIELDS = ("citizen", "audit_period", "audit_ordinal", "latent_pre", "latent_post",
                "behavior_pre", "behavior_post", "score_pre", "score_post",
                "eligible_periods", "expected_requests_sum", "first_eligible_period",
                "first_period_requests", "end_reason", "no_eligible_period")
GROUP_FIELDS = ("completed_periods", "group_type", "group", "n", "mu", "sd", "mse",
                "q_jammer", "Q_jammer", "jammer_expected", "jammer_realized",
                "jammer_rank_one", "jammer_expected_n", "jammer_rank_n") + MASS_FIELDS


def close(x, expected):
    return math.isfinite(x) and abs(x - expected) <= 1e-10 + 1e-10 * abs(expected)


def checked(ok, message):
    if not ok:
        raise ArithmeticError(message)


@dataclass(frozen=True)
class State:
    c: tuple
    z: tuple
    innovation: float
    direct_precision: float = 0.
    Q_jammer: float = 0.
    Q_total: float = 0.
    floored: bool = False

    @staticmethod
    def prior(mu):
        return State((1., 0., 0., 0., 0.), (mu, 0., 0., 0., 0.), 0.)

    def fields(self):
        return (*self.c, *self.z, self.innovation, self.c[3] + self.c[4])


@dataclass(frozen=True)
class Delivery:
    kind: str
    q: float
    mean: float
    snapshot: float
    peer: State | None = None


def relayed(weights):
    return (weights[0], 0., weights[1] + weights[2], 0., weights[3] + weights[4])


def advance(pre, phi, deliveries, stored_phi):
    """Inputs are the actual source precisions, in native source iteration order."""
    if not deliveries:
        return pre
    raw_phi = phi
    for source in deliveries:
        raw_phi += source.q
    carry = phi / raw_phi
    c = [x * carry for x in pre.c]
    z = [x * carry for x in pre.z]
    innovation = pre.innovation * carry
    jammer_q = 0.
    for source in deliveries:
        w = source.q / raw_phi
        innovation += w * (source.mean - source.snapshot)
        if source.kind == "peer":
            for i, (cw, zw) in enumerate(zip(relayed(source.peer.c), relayed(source.peer.z))):
                c[i] += w * cw
                z[i] += w * zw
            innovation += w * source.peer.innovation
        else:
            index = {"expert": 1, "jammer": 3}[source.kind]
            c[index] += w
            z[index] += w * source.snapshot
            if index == 3:
                jammer_q += source.q
    adjusted_q = (pre.direct_precision + jammer_q) * (stored_phi / raw_phi)
    return State(tuple(c), tuple(z), innovation, adjusted_q,
                 pre.Q_jammer + jammer_q, pre.Q_total + math.fsum(x.q for x in deliveries),
                 pre.floored or not close(raw_phi, stored_phi))


def ranks(order):
    return {src: i for i, src in enumerate(order, start=1)}


class Feedback:
    """Source/period rows and audit intervals, with censoring kept explicit."""

    def __init__(self, sink, policy, random_order):
        self.sink = sink
        self.policy = policy
        self.random_order = random_order
        self.ordinals = {}
        self.open_audits = {}

    def finish_audit(self, pos, reason):
        event = self.open_audits.pop(pos, None)
        if event is not None:
            self.sink("audit", (*event, reason, event[-4] == 0))

    def step(self, citizen, state, pos, role, before, source_rows):
        period = int(citizen.model.period) - 1
        audit = citizen.theta_or_delta == 1
        ordinal = self.ordinals.get(pos, -1)
        if audit:
            self.finish_audit(pos, "next_audit")
            ordinal += 1
            self.ordinals[pos] = ordinal
        after = ranks(citizen._behavioral_ranking()) if self.policy != "neutral" else {}
        if self.random_order is not None and pos not in self.random_order.orders:
            after = {}
        j = citizen.model.jammer
        for row in source_rows:
            src, slot, category, sample_position, snapshot, snapshot_sd, delta, lpre, bpre, prob, actual_p, n, delivered, mean, q = row
            post_delta = float(citizen.mu_delta[src])
            lpost = citizen.credibility_ranked_sources.index(src) + 1
            self.sink("source", (
                period, pos, int(src.pos), slot, category, sample_position, snapshot, snapshot_sd,
                before[0] - snapshot, delta, post_delta, abs(delta), abs(post_delta),
                lpre, lpost, bpre, after.get(src), prob, actual_p, n, delivered, mean, q,
            ))
            if src != j:
                continue
            if audit:
                self.open_audits[pos] = [pos, period, ordinal, lpre, lpost, bpre, after.get(src),
                                         abs(delta), abs(post_delta), 0, 0., None, None]
            elif pos in self.open_audits:
                event = self.open_audits[pos]
                event[-4] += 1
                event[-3] += citizen.model.credit * prob
                if event[-2] is None:
                    event[-2:] = [period, n]
        self.sink("citizen", (
            period, pos, int(citizen.group_id), role, audit, ordinal, *before[:2],
            float(citizen.mu_theta), float(citizen.sd_theta), before[2], state.Q_jammer, *state.fields(),
        ))

    def finish(self):
        for pos in tuple(self.open_audits):
            self.finish_audit(pos, "horizon")


class Observer:
    """Only observer-owned state is written between the native staging and commit."""

    def __init__(self, cell, gateways, slots, sink, random_order=None, feedback=True):
        self.cell = cell
        self.gateways = gateways
        self.slots = slots
        self.sink = sink
        self.random_order = random_order
        self.feedback = Feedback(sink, cell.policy, random_order) if cell.full and feedback else None
        self.current = {}
        self.initial = {}
        self.initial_phi = {}
        self.pending = {}
        self.records = {}
        self.checkpoints = []
        self.maxima = dict(mean=0., mass=0., direct_identity=0., signed_jammer=0.)
        self.floor_periods = 0
        self.periods = 0

    def role(self, pos):
        return ("gateway" if pos in self.gateways else "ordinary") if self.gateways is not None else "citizen"

    def states(self, network, h):
        if h in CHECKPOINTS or h == network.max_steps:
            self.checkpoints.extend(self.citizen_row(c, h) for c in network.citizens)

    def citizen_row(self, c, h):
        pos = int(c.pos)
        state = self.current[pos]
        return dict(h=h, citizen=pos, group=int(c.group_id), role=self.role(pos),
                    mu=float(c.mu_theta), sd=float(c.sd_theta), Q_jammer=state.Q_jammer,
                    **dict(zip(MASS_FIELDS, state.fields())))

    def prime(self, network):
        for c in network.citizens:
            self.current[c.pos] = State.prior(float(c.mu_theta))
            self.initial_phi[c.pos] = 1. / max(float(c.sd_theta) ** 2, native.MIN_VAR)
        self.initial = dict(self.current)
        self.states(network, 0)

    def record(self, citizen):
        network = citizen.model
        t, pos = int(network.period), int(citizen.pos)
        checked(pos not in self.pending, "Duplicate citizen update")
        p = self.current[pos]
        phi = 1. / max(float(citizen.sd_theta) ** 2, native.MIN_VAR)
        stored_phi = 1. / max(float(citizen._pending_sd_theta) ** 2, native.MIN_VAR)
        delivery = []
        source_rows = []
        by_source = citizen._pending_evidence_precision
        j = network.jammer
        audit = citizen.theta_or_delta == 1
        checked(not audit or not by_source, "An audit supplied substantive precision")
        checked(set(by_source).issubset(citizen._sample_order), "Unmapped assigned precision")
        detailed = self.feedback is not None
        behavioral = ranks(citizen._behavioral_ranking()) if self.cell.policy != "neutral" else {}
        has_policy = self.random_order is None or pos in self.random_order.orders
        if not has_policy:
            behavioral = {}
        if detailed:
            latent = ranks(citizen.credibility_ranked_sources)
            slots = {source: i for i, source in enumerate(self.slots[pos], 1)}
        for index, (source, messages, n) in enumerate(zip(
            citizen._sample_order, citizen.sampled_msgs, citizen.num_request
        ), 1):
            q = float(by_source.get(source, 0.))
            if not detailed and q == 0.:
                continue
            checked(math.isfinite(q) and q >= 0. and (not q or len(messages) > 0),
                    "Assigned precision without a delivered batch")
            kind, category = source_class(source, citizen, self.gateways)
            stale = kind == "peer" and network.peer_signal_mode == "stale" and t >= 1
            snapshot = float(source._initial_peer_signal_mu if stale else source._message_mu)
            sd = float(source._initial_peer_signal_sd if stale else source._message_sd)
            if kind == "jammer" and t == 0 and network.initial_audit_mode == "centroid":
                intel = source.citizen_intel
                snapshot = float(intel["centroids"][intel["membership"][citizen.unique_id]])
            if kind == "jammer" and t > 0 and network.jammer_regime == "fixed_biased":
                snapshot = float(self.cell.jammer_mean)
            mean = float(np.asarray(messages, dtype=float).mean()) if len(messages) else None
            if q:
                peer = (self.initial if stale else self.current)[source.pos] if kind == "peer" else None
                delivery.append(Delivery(kind, q, mean, snapshot, peer))
            if detailed:
                source_rows.append((source, slots[int(source.pos)], category, index, snapshot, sd,
                                    float(citizen.mu_delta[source]), latent[source], behavioral.get(source),
                                    float(citizen.substantive_reliance_probabilities[source]) if has_policy else None,
                                    float(citizen.sampling_probabilities[source]),
                                    int(n), len(messages), mean, q))
        s = advance(p, phi, delivery, stored_phi)
        actual = float(citizen._pending_mu_theta)
        reconstructed = math.fsum((*s.z, s.innovation))
        mass_error = abs(math.fsum(s.c) - 1.)
        direct = (s.direct_precision / stored_phi if s.floored else
                  s.Q_jammer / (self.initial_phi[pos] + s.Q_total))
        checked(all(math.isfinite(x) and x >= -1e-12 for x in s.c) and mass_error <= 1e-10,
                f"Invalid provenance mass at {t}/{pos}")
        checked(close(reconstructed, actual) and close(s.c[3], direct),
                f"Provenance reconstruction failed at {t}/{pos}")
        self.maxima["mass"] = max(self.maxima["mass"], mass_error)
        self.maxima["mean"] = max(self.maxima["mean"], abs(reconstructed - actual))
        self.maxima["direct_identity"] = max(self.maxima["direct_identity"], abs(s.c[3] - direct))
        if network.jammer_regime == "fixed_biased":
            for i in (3, 4):
                expected = self.cell.jammer_mean * s.c[i]
                checked(close(s.z[i], expected), "Signed Jammer accounting mismatch")
                self.maxima["signed_jammer"] = max(self.maxima["signed_jammer"], abs(s.z[i] - expected))
        self.floor_periods += int(bool(delivery) and 1. / stored_phi == native.MIN_VAR)
        qi = float(by_source.get(j, 0.))
        requests = sum(n for src, n in zip(citizen._sample_order, citizen.num_request) if src == j)
        self.pending[pos] = s
        self.records[pos] = ((float(citizen.mu_theta), float(citizen.sd_theta), qi), source_rows,
                             citizen.substantive_reliance_probabilities.get(j) if has_policy else None,
                             requests)

    def complete(self, network):
        checked(len(self.pending) == len(self.current), "Incomplete synchronous pending buffer")
        self.current, self.pending = self.pending, {}
        h = int(network.period)
        self.periods += len(self.current)
        groups = defaultdict(list)
        for citizen in network.citizens:
            pos = int(citizen.pos)
            s = self.current[pos]
            role = self.role(pos)
            before, source_rows, probability, requests = self.records[pos]
            if self.feedback is not None:
                self.feedback.step(citizen, s, pos, role, before, source_rows)
            rank = None
            if self.cell.policy != "neutral" and probability is not None:
                rank = float(citizen._behavioral_ranking()[0] == network.jammer)
            mu, sd = float(citizen.mu_theta), float(citizen.sd_theta)
            row = (mu, sd, (mu - network.state_of_the_world) ** 2, before[2], s.Q_jammer,
                   probability, requests / network.credit, rank, *s.fields())
            groups["population", "all"].append(row)
            group = ("role", role) if self.gateways is not None else ("assigned", str(citizen.group_id))
            groups[group].append(row)
        for (kind, key), records in groups.items():
            cols = list(zip(*records))
            counts = [sum(x is not None for x in col) for col in cols]
            means = [math.fsum(x for x in col if x is not None) / n if n else None
                     for col, n in zip(cols, counts)]
            self.sink("groups", (h, kind, key, len(records), *means[:8],
                                 counts[5], counts[7], *means[8:]))
        self.states(network, h)
        self.records.clear()

    def finish(self, output, horizon):
        if self.feedback is not None:
            self.feedback.finish()
        checked(self.periods == horizon * len(self.slots), "Incomplete observer trajectory")
        terminal = {row["citizen"]: dict(row) for row in self.checkpoints if row["h"] == horizon}
        checked(set(terminal) == set(self.slots), "Incomplete terminal coverage")
        weights = {x["citizen_pos"]: x for x in output["channel_citizens"]}
        for x in output["beliefs"]:
            pos = x["citizen_pos"]
            row = terminal[pos]
            checked(row["mu"] == x["terminal_mu_theta"] and row["sd"] == x["terminal_sd_theta"]
                    and close(row["Q_jammer"], weights[pos]["Q_jammer"]), "Terminal native mismatch")
            row["W_jammer"] = weights[pos]["W_jammer"]
            row["Q_immediate"] = {k: v for k, v in weights[pos].items() if k.startswith("Q_")}
        return dict(terminal=list(terminal.values()), checkpoints=self.checkpoints,
                    validation=dict(maxima=self.maxima, citizen_periods=self.periods,
                                    floor_periods=self.floor_periods))


@contextmanager
def install(observer, trace=None, legacy=None):
    """Attach independent consumers to native pending updates and period boundaries."""
    compute, step = native.Citizen.compute_pending_update, native.InfoSampleModel.step

    def observed(citizen):
        compute(citizen)
        if trace is not None:
            trace.pending(citizen)
        if legacy is not None:
            legacy.record(citizen)
        if observer is not None:
            observer.record(citizen)

    def period(network):
        if observer is not None and network.period == 0:
            observer.prime(network)
        step(network)
        if trace is not None:
            trace.committed(network)
        if observer is not None:
            observer.complete(network)

    with patch.object(native.Citizen, "compute_pending_update", observed), patch.object(
        native.InfoSampleModel, "step", period
    ):
        yield
