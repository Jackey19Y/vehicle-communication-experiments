"""Semi-synthetic targets and idealized cooperative perception for S2-S6."""
import math
import random
from shapely.geometry import LineString
from joint import ORIGIN, box

TURN = [541,443,444,434,437]
TYPES = {2313:2,2320:2,2401:3,100:1,101:1}
LINKS = {'C':(), 'D':('v2v',), 'E':('v2i',), 'F':('v2v','v2i')}


def actor(x,y,h,v,w,l):
    return (* (ORIGIN+[x,y]),h,v,w,l)


def setup(name,v,d):
    down = -math.pi/2
    if name=='S2':
        return {2401:actor(-.6,d-14,down,4,.65,1.8)}
    if name=='S3':
        return {2401:actor(7*d/v,0,math.pi,7,.7,1.9)}
    if name=='S4':
        return {2313:actor(-1.8*d/v,0,0,1.8,.6,.6),100:actor(-3,5,down,0,2.4,5)}
    if name=='S5':
        return {2401:actor(-13,d/2-1,down,4,.65,1.8)}
    if name=='S6':
        return {2313:actor(4,0,math.pi,1.4,.6,.6),2320:actor(-6,-1.6,0,1.2,.6,.6),
                2401:actor(-3,d-10,down,4,.65,1.8),101:actor(3.2,d-5,down,8,1.85,4.5)}
    raise ValueError(name)


class Sensors:
    def __init__(self,mode,seed,delay,loss,reach):
        self.reach = reach
        self.links = LINKS.get(mode,())
        self.random = {k:random.Random(seed+i*1000) for i,k in enumerate(('v2v','v2i'))}
        self.delay = delay//50
        self.loss = loss
        self.queue = []
        self.last = None
        self.log = []
        self.sources = {}

    def sense(self,tick,ego,world):
        seen = {k:s for k,s in world.items() if math.dist(ego[:2],s[:2])<=self.reach}
        if 100 in world:
            p = world[2313]
            van = world[100]
            if LineString([ego[:2],p[:2]]).intersects(box(van)):
                seen.pop(2313,None)
            for link in self.links:
                origin = (van[0],van[1]-van[5]/2) if link=='v2v' else ORIGIN
                if math.dist(p[:2],origin) > (18 if link=='v2v' else 50):
                    continue
                ok = self.random[link].random()>=self.loss
                arrival = tick+self.delay
                self.log.append([link,tick,arrival,ok,p])
                if ok:
                    self.queue.append((arrival,tick,p,link))
            while self.queue and self.queue[0][0]<=tick:
                self.last = self.queue.pop(0)
        self.sources = {k:'local' for k in seen}
        if self.last and 2313 not in seen:
            _,sent,(x,y,h,v,w,l),link = self.last
            age = (tick-sent)*.05
            if age<=.3:
                seen[2313] = (x+age*v*math.cos(h),y+age*v*math.sin(h),h,v,w,l)
                self.sources[2313] = link
        return seen
