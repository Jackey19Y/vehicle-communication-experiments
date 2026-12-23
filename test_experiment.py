import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import CASES, Chain, Car, GAP, V, simulate, Case

cases = {c.key:c for c in CASES}
def run(key, seed=42):
    return simulate(cases[key], seed, record=True)

class TestNetwork(unittest.TestCase):
    def test_complete_loss_matches_off(self):
        off, log, t0 = run("off")
        out, failed, t1 = run("outage")
        self.assertFalse(log)
        self.assertEqual(t0, t1)
        self.assertEqual(len(failed), 5)
        self.assertEqual(out["datagrams"], 0)
        self.assertEqual(off["C_delay_s"], 1.6)

    def test_no_shortcut(self):
        r, log, _ = run("one")
        self.assertEqual({p["link"] for p in log}, {"A-B"})
        self.assertEqual(r["C_source"], "local")
        self.assertEqual(r["C_delay_s"], 1.10)

    def test_relay_timing(self):
        r, log, _ = run("relay")
        self.assertEqual(len(log), 10)
        self.assertEqual(r["C_first_rx_s"], .10)
        self.assertEqual(r["C_delay_s"], .35)
        self.assertTrue(all(p["age_ms"]==100 and p["bytes"]==10 for p in log if p["link"]=="B-C"))

    def test_ttl(self):
        r, log, _ = run("late")
        self.assertEqual(r["expired"],5)
        self.assertEqual(r["C_source"],"local")
        self.assertTrue(all(p["age_ms"]==400 for p in log if p["link"]=="B-C"))
        boundary = simulate(Case("edge", "edge", 2, 3, 3), 42)[0]
        self.assertEqual(boundary["C_first_rx_s"],.30)

    def test_old_and_duplicate(self):
        with ExitStack() as stack:
            chain = Chain(cases["one"], 42, stack)
            cars = [Car(0),Car(-22.5)]
            for seq in (2,1,2):
                chain.send(0, 20, seq, 20)
            chain.deliver(21,cars)
            self.assertEqual([p["status"] for p in chain.log],["accepted","old","old"])

    def test_distance_closed_form(self):
        for c in CASES:
            r, _, trace = simulate(c, 42, record=True)
            self.assertAlmostEqual(r["AB_min_m"], GAP-V*r["B_delay_s"])
            self.assertAlmostEqual(r["BC_min_m"], GAP-V*(r["C_delay_s"]-r["B_delay_s"]))
            self.assertTrue(all(row[k]>=0 for row in trace for k in ("A_v_mps","B_v_mps","C_v_mps")))
            self.assertEqual(trace[-1]["C_v_mps"],0)

    def test_reproducible_and_paired(self):
        self.assertEqual(run("lossy"),run("lossy"))
        for seed in range(42,62):
            single, log, _ = run("single", seed)
            multi, burst, _ = run("lossy",seed)
            self.assertEqual(log, [e for e in burst if e["seq"]==0])
            if single["C_source"]=="V2V":
                self.assertEqual(multi["C_source"],"V2V")

    def test_fast_local(self):
        r = simulate(cases["relay"], 42, local=5)[0]
        self.assertEqual((r["B_source"],r["B_delay_s"]),("local", .25))
        self.assertEqual(r["C_delay_s"],.35)

if __name__ == "__main__":
    unittest.main(verbosity=2)
