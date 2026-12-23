// Reuse the interval arithmetic and MR-IDM field without changing the q check.
#include "wide.cpp"

I ease(I u) { return sq(u)*u*(10-u*(15-6*u)); }
I offset(int path, int i) {
    I total=path==3 ? I(4)/10 : I(1)/2;
    if(i>=40) {
        I start=I(36)/10-total;
        return start-(start-I(18)/10)*ease(I(i-40)/40);
    }
    if(path==0) return I(36)/10-ease(I(i)/40)/2;
    I first=path==1 ? total : path==2 ? I(0) : I(1)/4;
    I shift=i<20 ? first*ease(I(i)/20)
                 : first+(total-first)*ease(I(i-20)/20);
    return I(36)/10-shift;
}

I at_min(I a,I b) { return {min(a.l,b.l),min(a.h,b.h)}; }

// At fixed v, both partial derivatives of the IDM/CAH blend lie in [0,1].
I blend_corner(double i, double c) {
    I a(i,i), b(c,c), r=neg(a-b);
    return a+cool*(2*half_tanh(r)-r);
}

I fixed_v(I v,I gap,I y,I z,I T,I vl,I al,bool ego) {
    I s=gap;
    if(ego) {
        I r=sq(y*z)-sq(W)/4;
        double m=(gap.l+gap.h)/2;
        I mid(m,m);
        I p=mid+r/mid+(gap-mid)*(1-r/sq(gap));
        s=(p+root(sq(p)+sq(W)))/2;
    }
    I u=v-vl;
    I idm=A*(1-sq(sq(v/31))-sq((2+v*T+v*u/coef)/s));
    // actor() checks the CAH switch on the full input box.
    I cah=al.h<0 ? sq(v)*al/(sq(vl)-2*s*al) : al-sq(pos(u))/(2*s);
    return {blend_corner(idm.l,cah.l).l,blend_corner(idm.h,cah.h).h};
}

I speed(I v,I g,I y,I z,I T,I vl,I al,bool ego) {
    double m=(v.l+v.h)/2;
    I mid(m,m);
    I f=fixed_v(mid,g,y,z,T,vl,al,ego);
    I dv=actor(v,g,y,z,T,vl,al,ego,true).dv;
    return mid+dt*f+(1+dt*dv)*(v-mid);
}

void propagate(int path,I z,I T,double *out,bool point) {
    I x=0,v=16,G=100,s=0;
    for(int i=0;i<=80;++i) {
        I t=I(i)/20, r=I(max(i-40,0))/20;
        I ae=i<40 ? I(0) : I(-13)/10, al=i<40 ? I(0) : I(16)/10;
        I ge=12+16*t+ae*sq(r)/2-x;
        if(i>=40) G=at_min(G,ge);
        if(i==80) break;
        I gl=65+16*t+al*sq(r)/2-x;
        I a=speed(v,ge,offset(path,i),z,T,16+ae*r,ae,true);
        I b=speed(v,gl,0,z,T,16+al*r,i<40?I(0):A,false);
        I next=at_min(a,b);
        x=x+(v+next)/40;
        v=next;
        if(i==9 || i==19 || i==29) {
            s=s-v*((i+1)/10)/6;
            if(point) {
                out[4+2*(i/10)]=v.l;
                out[5+2*(i/10)]=v.h;
            }
        }
    }
    out[0]=s.l; out[1]=s.h; out[2]=G.l; out[3]=G.h;
}

extern "C" void gap_cell(int path,int iz,int it,int nz,int nt,double *out) {
    propagate(path,3+4*I(iz,iz+1)/nz,I(13)/10+I(it,it+1)/(5*nt),out,false);
}

extern "C" void gap_point(int path,int z100,int T100,double *out) {
    propagate(path,I(z100)/100,I(T100)/100,out,true);
}
