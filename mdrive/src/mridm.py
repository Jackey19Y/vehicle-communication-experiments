"""Instantaneous, projected MR-IDM check from Holley et al. arXiv:2305.12014
eqs. 1,2,5,6,9,12,13. Vehicles in front, constant longitudinal speed of
the two stimulus vehicles; no transition rule, lane switching or fitting.
Longitudinal inputs are bumper gaps. Lateral offsets are center to center.
"""
from math import sqrt, hypot, tanh

def effective_gap(ds,dt,zeta,width=1.9):
    if ds<=0 or width<=0 or dt<0 or zeta<0:
        raise ValueError("require positive gap and width, nonnegative lateral and zeta")
    d1=hypot(ds,zeta*dt+width/2)
    d2=hypot(ds,zeta*dt-width/2)
    return width*.5*sqrt(((d1+d2)**2-width**2)/(width**2-(d1-d2)**2))

def accel(s,v,vl,al=0.,a=1.5,b=2.,T=1.4,s0=2.,v0=31.,cool=.99):
    want=s0+v*T+v*(v-vl)/(2*sqrt(a*b))
    idm=a*(1.-(v/v0)**4-(want/s)**2)
    al=min(al,a)
    if vl*(v-vl)<=-2*s*al:
        cah=v*v*al/(vl*vl-2*s*al)
    else:
        cah=al-max(0.,v-vl)**2/(2*s)
    if idm>=cah:
        return idm
    return (1.-cool)*idm+cool*(cah+b*tanh((idm-cah)/b))

def brake(ds,dt,v,vl,zeta=1.,**kw):
    return -accel(effective_gap(ds,dt,zeta),v,vl,**kw)
