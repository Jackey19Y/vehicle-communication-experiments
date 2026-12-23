// Outward interval arithmetic for the discrete two-stage Q1 experiment.
// Build without fast math or FP contraction. Inputs are exact integers or ratios.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
using std::min;
using std::max;
static_assert(std::numeric_limits<double>::is_iec559);

struct I {
    double l, h;
    I(int n=0) : l(n), h(n) {}
    I(double a, double b) : l(a), h(b) { assert(l<=h); }
};
double up(double x) { return x + (std::abs(x)*0x1p-51 + 1e-60); }
double dn(double x) { return -up(-x); }
I operator+(I a,I b) { return {dn(a.l+b.l),up(a.h+b.h)}; }
I operator-(I a,I b) { return {dn(a.l-b.h),up(a.h-b.l)}; }
I operator*(I a,I b) {
    double x=a.l*b.l, y=a.l*b.h, z=a.h*b.l, w=a.h*b.h;
    return {dn(min(min(x,y),min(z,w))),up(max(max(x,y),max(z,w)))};
}
I operator/(I a,I b) {
    assert(b.l>0);
    return a*I(dn(1/b.h),up(1/b.l));
}
I sq(I a) { return a*a; }
I root(I a) {
    assert(a.l>0);
    return {dn(std::sqrt(a.l)),up(std::sqrt(a.h))};
}
I hull(I a,I b) { return {min(a.l,b.l),max(a.h,b.h)}; }
I pos(I a) { return {max(a.l,0.),max(a.h,0.)}; }
I neg(I a) { return {min(a.l,0.),min(a.h,0.)}; }

// tanh(r/2), r <= 0. Compute exp(-r) by scaling and squaring.
// For x in [0,1/4], tail from degree 13 <= 2*(1/4)^13/13! < 5e-18.
I half_tanh(I r) {
    if (r.l==0) return 0;
    I x=(0-r)/64;
    assert(x.h<=0.25);
    I e=1;
    for(int k=12;k>0;--k) e=1+x*e/k;
    e=e+I(0,5e-18);
    for(int k=0;k<6;++k) e=sq(e);
    auto f=[](double t) { I a(t,t); return (1-a)/(1+a); };
    return {f(e.h).l,f(e.l).h};
}

// Center value and partial derivatives on the whole box. Each coordinate
// is normalized to [-1,1]. Form joint differences before taking ranges.
struct Jet {
    I c, g[3];
    I range() const {
        I out=c;
        for(auto a:g) out=out+I(-1,1)*a;
        return out;
    }
};
Jet operator+(Jet a,Jet b) {
    a.c=a.c+b.c;
    for(int k=0;k<3;k++) a.g[k]=a.g[k]+b.g[k];
    return a;
}
Jet operator-(Jet a,Jet b) {
    a.c=a.c-b.c;
    for(int k=0;k<3;k++) a.g[k]=a.g[k]-b.g[k];
    return a;
}
Jet operator*(Jet a,I b) {
    a.c=a.c*b;
    for(auto &v:a.g) v=v*b;
    return a;
}
Jet variable(int k,I center,I radius) {
    Jet a{center,{}};
    a.g[k]=radius;
    return a;
}
struct Acc { I value, dv, dx, dy; };
const I coef=2*root(3), cool=I(99)/100, W=I(19)/10, A=I(3)/2, dt=I(1)/20;

Acc actor(I v,I gap,I y,I z,I T,I vl,I al,bool ego,bool deriv) {
    assert(gap.l>0 && v.l>0 && vl.l>0);
    I s=gap, sg=1, sy=0;
    if(ego) {
        I r=sq(y*z)-sq(W)/4, p=gap+r/gap, h=root(sq(p)+sq(W));
        s=(p+h)/2;
        I f=(1+p/h)/2;
        sg=f*(1-r/sq(gap));
        sy=f*2*y*sq(z)/gap;
    }
    I dv=v-vl, want=2+v*T+v*dv/coef;
    I idm=A*(1-sq(sq(v/31))-sq(want/s));
    I cah, cv, cs;
    // Constant speed gives the same zero correction on the rational side.
    // The other two branches must remain separated from their switch.
    if(al.h<0) {
        assert((vl*dv+2*s*al).h<0);
        I den=sq(vl)-2*s*al;
        cah=sq(v)*al/den;
        cv=2*al*v/den;
        cs=2*sq(al*v/den);
    } else {
        if(al.l>0) assert((vl*dv+2*s*al).l>0);
        else assert(al.l==0 && al.h==0);
        I u=pos(dv);
        cah=al-sq(u)/(2*s);
        cv=(0-u)/s;
        cs=sq(u/s)/2;
    }
    I r=neg(idm-cah), t=half_tanh(r);
    I val=idm+cool*(2*t-r);
    if(!deriv) return {val,0,0,0};
    I iv=0-A*(4*sq(v/31)*v/sq(I(31))+2*want*(T+(2*v-vl)/coef)/sq(s));
    I is=2*A*sq(want/s)/s, f=cool*sq(t);
    I ds=is+f*(cs-is);
    return {val,iv+f*(cv-iv),0-ds*sg,ds*sy};
}

struct State { Jet x, v; };
struct Path { Jet d, c1, c2; };
Jet lateral(Path path,int i,bool press) {
    if(i>=40) {
        I u=I(i-40)/40;
        return {I(29)/10-(press ? I(11)/10*sq(u)*(3-2*u) : I(0)),{}};
    }
    I u=I(i%20)/20;
    Jet c=i<20 ? path.c1 : path.c2;
    Jet f=Jet{sq(u)*(3-2*u),{}}+c*(16*sq(u)*sq(1-u));
    Jet start{I(36)/10,{}}, width=path.d;
    if(i>=20) {
        start=start-path.d;
        width=Jet{I(7)/10,{}}-path.d;
    }
    Jet shift{width.c*f.c,{}};
    I w=width.range(), b=f.range();
    for(int k=0;k<3;k++) shift.g[k]=width.g[k]*b+f.g[k]*w;
    return start-shift;
}

State step(State state,Path path,int i,bool press,I z,I T) {
    Jet x=state.x, v=state.v;
    Jet y=lateral(path,i,press);
    I t=I(i)/20, past=I(max(0,i-40))/20;
    I ae=i<40 ? I(0) : I(-13)/10, al=i<40 ? I(0) : I(16)/10;
    I X=12+16*t+ae*sq(past)/2, L=65+16*t+al*sq(past)/2;
    I ve=16+ae*past, vl=16+al*past;
    I avl=i<40 ? I(0) : A;
    I a=actor(v.c,X-x.c,y.c,z,T,ve,ae,true,false).value;
    I b=actor(v.c,L-x.c,0,z,T,vl,avl,false,false).value;
    Jet next{v.c+dt*I(min(a.l,b.l),min(a.h,b.h)),{}};
    I V=v.range(), P=x.range();
    Acc e=actor(V,X-P,y.range(),z,T,ve,ae,true,true);
    Acc l=actor(V,L-P,0,z,T,vl,avl,false,true);
    for(int k=0;k<3;k++) {
        auto grad=[&](Acc p) {
            return (1+dt*p.dv)*v.g[k]+dt*(p.dx*x.g[k]+p.dy*y.g[k]);
        };
        next.g[k]=e.value.h<l.value.l ? grad(e) :
                  l.value.h<e.value.l ? grad(l) : hull(grad(e),grad(l));
    }
    return {x+(v+next)*(dt/2),next};
}
struct Output { Jet mu[4], q; };
Output roll(Path path,I z,I T,I inside) {
    State state{{0,{}},{16,{}}};
    Output out;
    for(int i=0;i<40;i++) {
        state=step(state,path,i,false,z,T);
        if(i%10==9) out.mu[i/10]=state.v;
    }
    auto end=[&](bool press) {
        State s=state;
        for(int i=40;i<80;i++) {
            // Exactly y < 2.9 m for these discrete paths.
            I gain=press && i>40 ? inside : z;
            s=step(s,path,i,press,gain,T);
        }
        return s.x;
    };
    out.q=end(false)-end(true);
    return out;
}

// Endpoints in millionths. Return bounds for the four whitened differences
// and paired gap. Each call uses one fixed pair across the entire input box.
extern "C" void enclose(const int *box,const int *theta,double *out) {
    auto part=[&](int k) {
        int a=box[2*k], b=box[2*k+1];
        assert(a<=b);
        return variable(k,I(a+b)/2000000,I(b-a)/2000000);
    };
    Path path{part(0),part(1),part(2)};
    auto val=[&](int k) {return I(theta[k])/1000000;};
    Output lo=roll(path,val(0),val(1),val(4)), hi=roll(path,val(2),val(3),val(5));
    for(int j=0;j<5;j++) {
        I diff=j==4 ? (hi.q-lo.q).range() : (hi.mu[j]-lo.mu[j]).range()*10;
        out[2*j]=diff.l;
        out[2*j+1]=diff.h;
    }
}
