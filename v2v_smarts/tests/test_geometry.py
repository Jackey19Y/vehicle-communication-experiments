import unittest
from types import SimpleNamespace as Obj

from geometry import brake, measure, bind, LANE


def car(x, v=18):
    ego = Obj(position=(x,100), lane_id=LANE, speed=v, bounding_box=Obj(length=4.5), id=str(x))
    events = Obj(collisions=(), off_road=False, off_route=False, on_shoulder=False)
    return Obj(ego_vehicle_state=ego, events=events, elapsed_sim_time=.1)


class Geometry(unittest.TestCase):
    def test_position_binding_and_initial_checks(self):
        obs = dict(x=car(42.5), y=car(20), z=car(65))
        roles = bind(obs)
        self.assertEqual(roles, dict(A="z", B="x", C="y"))
        self.assertEqual(measure(obs, roles, 0)[1], [])
        obs["x"] = car(43, 17.6)
        obs["x"].ego_vehicle_state.lane_id = "gneE3_2"
        self.assertEqual(set(measure(obs, roles, 0)[1]),
                         {"B:initial_speed","B:off_lane","AB:gap","BC:gap"})
        del obs["x"]
        self.assertIn("B:missing", measure(obs, roles, 1)[1])

    def test_stop_limit(self):
        for v in (0., 1e-12, .01, .22, .30, 18.):
            self.assertGreaterEqual(v+brake(v)*.05, -1e-12)
            self.assertAlmostEqual(brake(v), -min(6.,20*v))

    def test_offline_first_interval(self):
        from metrics import onset
        def scan(v):
            return onset([dict(tick=t,C_v_mps=x) for t,x in enumerate(v)],"C")
        self.assertEqual(scan([18,18,17.7,17.4]),2)
        self.assertIsNone(scan([18,17.7,17.7,17.4]))
