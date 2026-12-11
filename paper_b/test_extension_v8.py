"""Deterministic and short stochastic validation of the extension."""
from collections import Counter, defaultdict
from itertools import permutations
from types import SimpleNamespace
import unittest

import numpy as np

from model.InfoSourceSamplingLearning import recursive_rank_probabilities
from paper_b.experiments import v62_policies
from paper_b.extension_v8.design import (RandomOrder, cells, configuration, permutation,
                                         plan, slot_map)
from paper_b.extension_v8.observers import Delivery, Feedback, State, advance
from paper_b.extension_v8.runtime import run


class DesignTests(unittest.TestCase):
    def test_plan_cardinality(self):
        result = plan(dict(design_id="7e2e4f6724e3", horizon=400,
                           seeds=v62_policies.SEEDS, grid=v62_policies.cells()))
        blocks = Counter(x["config"]["block"] for x in result)
        self.assertEqual(blocks, dict(focal_replay=1200, epsilon_replay=200,
                                      random_controls=800, sweep_h=600, sweep_m=1200,
                                      sweep_mu=1200, sweep_epsilon=600))
        self.assertEqual(sum(x["archive_key"] is not None for x in result), 1400)
        self.assertEqual(sum(x["full_history"] for x in result), 2000)
        self.assertEqual(len({x["key"] for x in result}), 5800)

    def test_native_slot_mapping(self):
        selected = {(x.suite, x.level): x for x in cells() if x.policy == "adaptive" and x.full}
        for seed in v62_policies.SEEDS:
            pairs = {}
            for (suite, level), cell in selected.items():
                cfg, _, _, gateways = configuration(seed, cell, 400)
                slots = slot_map(seed, suite, level, cfg, gateways, cell.h)
                pairs[suite, level] = cfg, gateways, slots
            lo, g, a = pairs["G", "low"]
            hi, gt, b = pairs["G", "high"]
            self.assertEqual(g, gt)
            self.assertEqual(lo["mu_theta"], hi["mu_theta"])
            self.assertEqual(len(g), 10)
            for citizen in a:
                if citizen in g:
                    self.assertEqual(a[citizen], b[citizen])
                    self.assertEqual(a[citizen][:2], (0, 1))
                else:
                    self.assertEqual(a[citizen][:2], b[citizen][:2])
                    self.assertIn(a[citizen][1], g)
                    self.assertNotIn(a[citizen][2], g)
                    self.assertIn(b[citizen][2], g)

    def test_rank_probabilities_and_keyed_permutations(self):
        for n in (1, 3, 4):
            for epsilon in (0., .05, .35, .5):
                p = recursive_rank_probabilities(n, epsilon)
                matched = p[permutation(31001, 2, 0, n)]
                np.testing.assert_array_equal(np.sort(p), np.sort(matched))
                for statistic in (lambda a: sum(a*a),
                                  lambda a: -sum(v*np.log(v) for v in a if v),
                                  lambda a: sum(1.-(1.-a)**20)):
                    self.assertAlmostEqual(statistic(p), statistic(matched), places=14)
            found = {tuple(permutation(31001, i, 0, n)) for i in range(2, 602)}
            self.assertEqual(found, set(permutations(range(n))))
        a = permutation(31001, 99, 0, 4)
        np.testing.assert_array_equal(a, permutation(31001, 99, 0, 4))
        np.testing.assert_array_equal(recursive_rank_probabilities(4, .5),
                                      [.5, .25, .125, .125])

    def test_audit_order_lifetime(self):
        source = [SimpleNamespace(pos=i) for i in (0, 1, 49, 23)]
        c = SimpleNamespace(theta_or_delta=0, pos=19, info_source=source)
        slots = {19: (0, 1, 49, 23)}
        adaptive = RandomOrder(31001, slots, False)
        frozen = RandomOrder(31001, slots, True)
        for policy in (adaptive, frozen):
            policy.complete_audit(c)
            self.assertEqual(policy.orders, {})
        for ordinal in range(7):
            c.theta_or_delta = 1
            for policy in (adaptive, frozen):
                policy.complete_audit(c)
                target = 0 if policy.frozen else ordinal
                expected = [slots[19][j] for j in permutation(31001, 19, target, 4)]
                self.assertEqual(expected, [s.pos for s in policy.orders[19]])
            c.theta_or_delta = 0
            adaptive.complete_audit(c)
            self.assertEqual(adaptive.ordinals[19], ordinal)

    def test_focal_first_audit_and_neutral_behavior_rank(self):
        tested = [x for x in cells() if x.suite == "G" and x.level == "high" and x.full]
        results = {}
        for cell in tested:
            rows = defaultdict(list)
            out, obs, _, _ = run(31001, cell, 5, sink=lambda name, row: rows[name].append(row))
            results[cell.policy] = rows
            self.assertEqual(obs["validation"]["citizen_periods"], 500)
            self.assertEqual(len(obs["terminal"]), 100)
            self.assertEqual(len(rows["citizen"]), 500)
            self.assertEqual(len(rows["source"]), 1550)
            for row in rows["source"]:
                if cell.policy == "neutral":
                    self.assertEqual(row[15:17], (None, None))
            # Initial audit closes either at the next audit or at the horizon.
            self.assertEqual(sum(e[2] == 0 for e in rows["audit"]), 100)
            self.assertTrue(all(e[-1] == (e[9] == 0) for e in rows["audit"]))
        baseline = [r for r in results["adaptive"]["source"] if r[0] == 0]
        for policy, rows in results.items():
            first = [r for r in rows["source"] if r[0] == 0]
            common = (*range(15), *range(18, 23))
            self.assertEqual([tuple(row[i] for i in common) for row in first],
                             [tuple(row[i] for i in common) for row in baseline], policy)
        a, f = ([r[16] for r in results[p]["source"] if r[0] == 0]
                for p in ("random_adaptive", "random_frozen"))
        self.assertEqual(a, f)


class AccountingTests(unittest.TestCase):
    def test_prior_audit_muted_no_delivery_and_null(self):
        state = State.prior(1.5)
        self.assertIs(advance(state, 1., [], 1.), state)
        state2 = advance(state, 1., [Delivery("expert", 1., -.25, 0.)], 2.)
        self.assertEqual(state2.c, (.5, .5, 0., 0., 0.))
        self.assertAlmostEqual(sum(state2.z) + state2.innovation, .625)
        self.assertEqual(state2.Q_jammer, 0.)

    def test_two_hops_cycle_stale_and_innovation(self):
        a, b, c = map(State.prior, (0., 1., 2.))
        a1 = advance(a, 1., [Delivery("jammer", 1., 5., 4.)], 2.)
        b1 = advance(b, 1., [Delivery("peer", 1., 0., 0., a)], 2.)
        self.assertEqual(b1.c[4], 0.)  # period-start a, before a1
        b2 = advance(b1, 2., [Delivery("peer", 2., 3., 2.5, a1)], 4.)
        self.assertEqual((b2.c[3], b2.c[4], b2.z[4], b2.innovation), (0., .25, 1., .5))
        c3 = advance(c, 1., [Delivery("peer", 1., 1.75, 1.75, b2)], 2.)
        self.assertEqual(c3.c[4], .125)
        cycle = advance(a1, 2., [Delivery("peer", 2., 1.875, 1.875, c3)], 4.)
        self.assertEqual(cycle.c[4], .0625)
        stale = advance(b1, 2., [Delivery("peer", 2., .1, 0., a)], 4.)
        self.assertEqual(stale.c[4], 0.)
        self.assertAlmostEqual(stale.innovation, .05)

    def test_floor_and_assigned_cap(self):
        initial = State.prior(0.)
        floored = advance(initial, 1., [Delivery("jammer", 3., 4., 4.)], 2.)
        self.assertTrue(floored.floored)
        self.assertEqual((floored.c[3], floored.direct_precision, floored.Q_jammer),
                         (.75, 1.5, 3.))
        # Delivery.q is the actual cap-adjusted assigned precision.
        capped = advance(floored, 2., [Delivery("expert", 1., 1., 0.)], 3.)
        self.assertEqual(capped.c[3], .5)
        self.assertEqual(capped.Q_total, 4.)
        self.assertAlmostEqual(sum(capped.z) + capped.innovation, 7/3)

    def test_audit_without_substantive_risk_period(self):
        rows = []
        feedback = Feedback(lambda n, r: rows.append((n, r)), "neutral", None)
        feedback.open_audits[2] = [2, 0, 0, 2, 2, None, None, 0., 0., 0, 0., None, None]
        feedback.finish()
        self.assertEqual(rows[0][1][-4:], (None, None, "horizon", True))


if __name__ == "__main__":
    unittest.main()
