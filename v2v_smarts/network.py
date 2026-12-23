"""Real local datagrams, with loss before transmission and logical-time delivery."""
import heapq
import random
import socket
import struct
from typing import NamedTuple

PACKET = struct.Struct("!BBBHIB")


class Case(NamedTuple):
    hops: int
    delays: tuple = (1,1)
    loss: float = 0.
    samples: int = 5


CASES = dict(cruise=Case(2), off=Case(0), one=Case(1), relay=Case(2),
             outage=Case(2,loss=1.), late=Case(2,(1,6)),
             single=Case(2,(),.3,1), lossy=Case(2,(),.3),
             delay150=Case(2,(1,3)), delay250=Case(2,(1,5)))


def channel(case, seed, edge, seq):
    rng = random.Random(f"{seed}:{edge}:{seq}")
    return rng.random(), case.delays[edge] if case.delays else rng.randint(1,3)


class Network:
    def __init__(self, key, seed, stack):
        self.case = CASES[key]
        self.samples = self.case.samples
        self.links, self.queue, self.log = [], [], []
        self.last = [-1, -1]
        self.table = {(edge, seq):channel(self.case, seed, edge, seq)
                      for edge in range(2) for seq in range(5)}
        for _ in range(self.case.hops):
            pair = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            for s in pair:
                stack.enter_context(s)
                s.settimeout(1)
            self.links.append(pair)

    def send(self, edge, now, seq, sample):
        if edge >= len(self.links):
            return
        data = PACKET.pack(1,1,0,seq,sample,edge+1)
        u, delay = self.table[edge,seq]
        p = dict(link=("A-B","B-C")[edge], origin="A", seq=seq, sample_tick=sample,
                 send_tick=now, loss_draw=u, delay_tick=delay, received_tick=None,
                 age_ms=None, bytes=len(data), datagram=0, status="lost", used_tick=None,
                 raw_hex=data.hex())
        self.log.append(p)
        if u < self.case.loss:
            return
        tx, rx = self.links[edge]
        if tx.send(data) != len(data):
            raise IOError("short datagram")
        raw = rx.recv(128)
        if raw != data:
            raise IOError("corrupted datagram")
        p.update(datagram=1, status="queued")
        heapq.heappush(self.queue, (now+delay,len(self.log),edge,raw,p))

    def deliver(self, now):
        inbox = {r:[] for r in "ABC"}
        while self.queue and self.queue[0][0] <= now:
            _, _, edge, raw, p = heapq.heappop(self.queue)
            version, kind, origin, seq, sample, hops = PACKET.unpack(raw)
            p.update(received_tick=now, age_ms=50*(now-sample))
            if (version,kind,origin,hops) != (1,1,0,edge+1) or sample > now:
                p["status"] = "invalid"
            elif now-sample > 6:
                p["status"] = "expired"
            elif seq <= self.last[edge]:
                p["status"] = "duplicate" if seq == self.last[edge] else "out_of_order"
            else:
                p["status"] = "accepted"
                self.last[edge] = seq
                inbox["BC"[edge]].append(p)
                if edge == 0:
                    self.send(1,now,seq,sample)
        return inbox
