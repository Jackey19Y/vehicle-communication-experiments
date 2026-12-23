import unittest
from contextlib import ExitStack
from types import SimpleNamespace as Obj

from geometry import LANE
from policy import Driver, visible
from network import Network, PACKET


class Control(unittest.TestCase):
    def net(self, key):
        stack = ExitStack()
        self.addCleanup(stack.close)
        return Network(key,42,stack)

    def test_visibility(self):
        def vehicle(id,x,v=18,lane=LANE):
            return Obj(id=id,position=(x,100),lane_id=lane,speed=v)
        def drive(x,v):
            obs = Obj(ego_vehicle_state=vehicle("C",20),
                      neighborhood_vehicle_states=[vehicle("A",x,v),vehicle("D",21,0,"other"),
                                                   vehicle("back",12),vehicle("B",42)])
            d = Driver()
            lead = visible(obs,"B",hide_others=True)
            self.assertEqual(lead,("B",18.))
            if x > 42:
                self.assertIsNone(visible(obs,"A"))
            result = [d.act(t,18,lead,[]) for t in range(30)]
            obs.neighborhood_vehicle_states = [vehicle("A",x,v)]
            self.assertIsNone(visible(obs,"B"))
            return result
        self.assertEqual(drive(62,18),drive(95,0))
        self.assertEqual(drive(62,18),drive(22,0))

    def test_relay(self):
        n = self.net("relay")
        n.send(0,20,0,20)
        self.assertFalse(n.deliver(20)["B"])
        self.assertTrue(n.deliver(21)["B"])
        self.assertEqual(n.log[1]["send_tick"],21)
        d = Driver()
        for t in range(22,28):
            inbox = n.deliver(t)["C"]
            if t == 22:
                self.assertEqual(inbox[0]["age_ms"],100)
            d.act(t,18,None,inbox)
        self.assertEqual(d.started,27)
        self.assertEqual(PACKET.size,10)
        self.assertEqual(n.log[0]["raw_hex"][:-2],n.log[1]["raw_hex"][:-2])

    def test_boundary(self):
        for key,status in (("delay250","accepted"),("late","expired")):
            n = self.net(key)
            n.send(0,20,0,20)
            n.deliver(21)
            n.deliver(26)
            n.deliver(27)
            self.assertEqual(n.log[-1]["status"],status)
            self.assertEqual(n.log[-1]["age_ms"],300 if key=="delay250" else 350)

    def test_duplicate_order(self):
        n = self.net("relay")
        for seq in (2,1,2):
            n.send(0,20,seq,20)
        self.assertEqual(len(n.deliver(21)["B"]),1)
        self.assertEqual([p["status"] for p in n.log[:3]],["accepted","out_of_order","duplicate"])
        self.assertEqual(len(n.deliver(22)["C"]),1)

    def test_fallback(self):
        for key in ("off","outage"):
            n = self.net(key)
            d = Driver()
            n.send(0,0,0,0)
            for t in range(17):
                d.act(t,18,("A",18-.3*t),n.deliver(t)["B"])
                if t<2:
                    self.assertIsNone(d.confirm)
            self.assertEqual((d.confirm,d.started,d.source),(2,16,"local"))
            self.assertFalse(any(p["datagram"] for p in n.log))

    def test_fixed_samples_and_no_shortcut(self):
        self.assertEqual(self.net("single").table,self.net("lossy").table)
        n = self.net("one")
        n.send(0,20,0,20)
        n.deliver(21)
        self.assertEqual(len(n.log),1)
        self.assertEqual(n.deliver(22)["C"],[])

    def test_priority(self):
        d = Driver()
        d.schedule(11,"V2V",{"seq":0})
        d.schedule(12,"V2V",{"seq":1})
        self.assertEqual((d.due,d.packet["seq"]),(11,0))
        d.schedule(11,"local")
        self.assertEqual((d.source,d.packet),("local",None))
