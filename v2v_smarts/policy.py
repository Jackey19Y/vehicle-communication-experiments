"""Controllers get only own speed, one filtered lead sample and their own inbox."""
from geometry import DT, brake


def visible(obs, allowed_id, *, hide_others=False):
    ego = obs.ego_vehicle_state
    front = min((n for n in obs.neighborhood_vehicle_states
                 if (not hide_others or n.id == allowed_id)
                 and n.lane_id == ego.lane_id and n.position[0] > ego.position[0]),
                key=lambda n: n.position[0], default=None)
    if front is not None and front.id == allowed_id:
        return (front.id, float(front.speed))
    return None


class Driver:
    def __init__(self):
        self.last = self.confirm = self.due = self.started = self.packet = None
        self.source = ""
        self.count = 0

    def schedule(self, due, source, packet=None):
        if self.started is not None:
            return
        if self.due is None or due < self.due or (due == self.due and source == "local"):
            self.due, self.source, self.packet = due, source, packet

    def act(self, t, v, lead, inbox):
        acc = None
        if lead and self.last and self.last[0] == t-1 and self.last[1] == lead[0]:
            acc = (lead[1]-self.last[2])/DT
        self.last = (t, *lead) if lead else None
        self.count = self.count+1 if acc is not None and acc <= -2 else 0
        if self.count == 2 and self.confirm is None:
            self.confirm = t
            self.schedule(t+14, "local")
        for packet in inbox:
            self.schedule(t+5, "V2V", packet)
        if t == self.due:
            self.started = t
        return (brake(v) if self.started is not None else 0., 0.), acc


class Leader(Driver):
    def __init__(self, cruise=False):
        super().__init__()
        if not cruise:
            self.schedule(20, "event")

    def sample(self, t, samples):
        if self.due is not None and t in range(self.due, self.due+2*samples, 2):
            return (t-self.due)//2
        return None
