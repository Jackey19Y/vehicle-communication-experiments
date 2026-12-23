"""Three-car brake alerts, simulated clock and real local datagrams. Python 3.12."""
import argparse
import csv
import heapq
import random
import socket
import struct
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

DT, EVENT, END = 0.05, 20, 140       # seconds per tick, event tick, last tick
V, DECEL, GAP, LENGTH = 18., 6., 18., 4.5
LOCAL, ACT, TTL = 16, 5, 6           # ticks
BRAKE = 1
# version, event type, origin, sequence, original sample tick, hop count
PACKET = struct.Struct("!BBBHIB")

@dataclass(frozen=True)
class Case:
    key: str
    title: str
    hops: int
    lo: int = 1
    hi: int = 1
    loss: float = 0.
    samples: int = 5

CASES = (
    Case("off", "无通信", 0),
    Case("one", "仅 A → B", 1),
    Case("relay", "两跳转发", 2),
    Case("single", "弱网单发", 2, 1, 3, .30, 1),
    Case("lossy", "弱网连发", 2, 1, 3, .30),
    Case("late", "第二跳过期", 2, 4, 4),
    Case("outage", "全部丢包", 2, 1, 1, 1.),
)

@dataclass
class Car:
    x: float
    v: float = V
    due: int = END + 1
    source: str = ""
    started: int | None = None
    last_seq: int = -1

    def request(self, tick, source):
        if self.started is None and tick < self.due:
            self.due, self.source = tick, source

    def move(self, braking):
        a = -DECEL if braking else 0.
        duration = min(DT, self.v / DECEL) if braking else DT
        self.x += self.v * duration + .5 * a * duration**2
        self.v = max(0., self.v + a * duration)
        if self.v < 1e-9:
            self.v = 0.

def seconds(t):
    return round(t * DT, 3)

class Chain:
    """Only A→B and B→C exist. Loss precedes send, delay precedes application."""
    def __init__(self, case, seed, stack):
        self.case = case
        self.rng = [random.Random(seed * 2 + i) for i in range(2)]
        self.links = []
        for _ in range(case.hops):
            pair = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            for s in pair:
                stack.enter_context(s)
                s.settimeout(1)
            self.links.append(pair)
        self.queue, self.log = [], []

    def send(self, edge, now, seq, sample):
        if edge >= self.case.hops:
            return
        raw = PACKET.pack(1, BRAKE, 0, seq, sample, edge + 1)
        row = dict(link=("A-B", "B-C")[edge], seq=seq, sample_s=seconds(sample),
                   send_s=seconds(now), arrival_s="", age_ms="", bytes=len(raw),
                   status="lost")
        self.log.append(row)
        rng = self.rng[edge]
        if rng.random() < self.case.loss:
            return
        tx, rx = self.links[edge]
        if tx.send(raw) != len(raw):
            raise IOError("short datagram")
        received = rx.recv(128)
        if received != raw:
            raise IOError("unexpected datagram")
        tick = now + rng.randint(self.case.lo, self.case.hi)
        row.update(arrival_s=seconds(tick), age_ms=round((tick-sample)*DT*1000),
                   status="queued")
        heapq.heappush(self.queue, (tick, len(self.log), edge, received, row))

    def deliver(self, now, cars):
        while self.queue and self.queue[0][0] <= now:
            _, _, edge, raw, row = heapq.heappop(self.queue)
            version, kind, origin, seq, sample, hops = PACKET.unpack(raw)
            car = cars[edge+1]
            if (version, kind, origin, hops) != (1, BRAKE, 0, edge+1) or sample > now:
                row["status"] = "invalid"
            elif now - sample > TTL:
                row["status"] = "expired"
            elif seq <= car.last_seq:
                row["status"] = "old"
            else:
                row["status"] = "accepted"
                car.last_seq = seq
                car.request(now + ACT, "V2V")
                if edge == 0:
                    self.send(1, now, seq, sample)  # preserve A's timestamp

def simulate(case, seed, local=LOCAL, record=False):
    cars = [Car(-(GAP + LENGTH)*i) for i in range(3)]
    cars[0].request(EVENT, "event")
    history, trace = [], []
    mins = [GAP, GAP]
    with ExitStack() as stack:
        net = Chain(case, seed, stack)
        for tick in range(END + 1):
            # Perception sees only the predecessor's delayed brake state.
            if tick >= local:
                for i in (1, 2):
                    if history[tick-local][i-1]:
                        cars[i].request(tick, "local")
            if tick in range(EVENT, EVENT+2*case.samples, 2):
                net.send(0, tick, (tick-EVENT)//2, tick)
            net.deliver(tick, cars)
            for car in cars:
                if tick == car.due:
                    car.started = tick
            braking = tuple(c.started is not None and c.v > 0 for c in cars)
            history.append(braking)
            gaps = [cars[i].x-cars[i+1].x-LENGTH for i in range(2)]
            mins = [min(m, g) for m, g in zip(mins, gaps)]
            if record:
                row = dict(time_s=seconds(tick))
                for name, car, on in zip("ABC", cars, braking):
                    row.update({name+"_x_m":round(car.x,4), name+"_v_mps":round(car.v,4),
                                name+"_brake":int(on)})
                row.update(AB_gap_m=round(gaps[0],4), BC_gap_m=round(gaps[1],4))
                trace.append(row)
            if tick < END:
                for car, on in zip(cars, braking):
                    car.move(on)
        if net.queue or any(c.v > 0 for c in cars):
            raise RuntimeError("extend the simulation horizon")
    accepted = [r for r in net.log if r["link"]=="B-C" and r["status"]=="accepted"]
    result = dict(case=case.key, seed=seed, local_s=seconds(local),
                  B_delay_s=seconds(cars[1].started-EVENT), C_delay_s=seconds(cars[2].started-EVENT),
                  B_source=cars[1].source, C_source=cars[2].source,
                  C_first_rx_s=round(accepted[0]["arrival_s"]-seconds(EVENT),3) if accepted else "",
                  AB_min_m=round(mins[0],4), BC_min_m=round(mins[1],4),
                  attempts=len(net.log), datagrams=sum(r["status"]!="lost" for r in net.log),
                  expired=sum(r["status"]=="expired" for r in net.log))
    return result, net.log, trace

def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    if args.runs < 1 or args.seed < 0:
        parser.error("runs must be positive and seed nonnegative")
    args.out.mkdir(exist_ok=True, parents=True)
    trials, packets, traces, summary = [], [], [], []
    for case in CASES:
        group = []
        for seed in range(args.seed, args.seed + args.runs):
            result, log, trace = simulate(case, seed, record=seed==args.seed)
            group.append(result)
            packets.extend(dict(case=case.key,seed=seed,**r) for r in log)
            if seed == args.seed:
                traces.extend(dict(case=case.key,seed=seed,**r) for r in trace)
        trials.extend(group)
        metrics = {k:round(mean(r[k] for r in group),4) for k in
                   ("B_delay_s","C_delay_s","AB_min_m","BC_min_m","attempts","datagrams","expired")}
        count = sum(r["C_source"]=="V2V" for r in group)
        valid = sum(r["C_first_rx_s"]!="" for r in group)
        summary.append(dict(case=case.key, runs=args.runs, C_received=valid, C_used=count, **metrics))
        print(f"{case.title:8}   C采用 {count:3}/{args.runs}   C制动延迟 {metrics['C_delay_s']:.3f} s   B-C最小净距均值 {metrics['BC_min_m']:.2f} m")
    sensitivity = [simulate(case, args.seed, local)[0] for local in (5, 8, 12, 16)
                   for case in (CASES[0], CASES[2])]
    for name, rows in (("trials", trials), ("summary",summary), ("packets",packets),
                       ("trajectories",traces), ("sensitivity",sensitivity)):
        save(args.out / (name+".csv"), rows)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from report import write_report
    write_report(args.out, args.seed, CASES, summary, sensitivity)
    print("结果目录", args.out)

if __name__ == "__main__":
    main()
