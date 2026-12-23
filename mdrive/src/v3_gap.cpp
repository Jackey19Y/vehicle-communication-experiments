// Centered enclosures for the V3 discrete MR-IDM experiment.
#include "wide.cpp"
#include <thread>
#include <vector>
#include <atomic>
#include <array>
namespace v3 {
template<class F> void batch(int n,F job) {
    std::atomic<int> index{0};
    auto work=[&]{
        for(;;){
            int i=index.fetch_add(16);
            if(i>=n) break;
            for(int j=i;j<min(n,i+16);j++) job(j);
        }
    };
    std::vector<std::thread> pool;
    if(n>64) for(int i=1;i<8;i++) pool.emplace_back(work);
    work();
    for(auto &t:pool) t.join();
}
I exact(double x){return {x,x};}
I decimal(double x){return {dn(x),up(x)};}
I lesser(I a,I b){return {min(a.l,b.l),min(a.h,b.h)};}
I larger(I a,I b){return {max(a.l,b.l),max(a.h,b.h)};}
I ease(I x){return sq(x)*x*(10-x*(15-6*x));}
void put(double *p,I v){p[0]=v.l;p[1]=v.h;}
struct J {
    I c, g[2];
    I range() const {return c+I(-1,1)*g[0]+I(-1,1)*g[1];}
};
J constant(I x){return {x,{}};}
J variable2(int k,I m,I r){J j=constant(m);j.g[k]=r;return j;}
J operator+(J a,J b){return {a.c+b.c,{a.g[0]+b.g[0],a.g[1]+b.g[1]}};}
J operator-(J a,J b){return {a.c-b.c,{a.g[0]-b.g[0],a.g[1]-b.g[1]}};}
J operator*(J a,I b){return {a.c*b,{a.g[0]*b,a.g[1]*b}};}
struct F {I f,v,x,y,z,t;};
F force(I v,I gap,I y,I z,I T,I vl,I a,bool ego,bool derivatives){
    assert(v.l>0 && gap.l>0 && vl.l>0);
    I s=gap,sg=1,sy=0,sz=0;
    if(ego){
        I r=sq(z*y)-sq(W)/4, p=gap+r/gap, h=root(sq(p)+sq(W));
        s=(p+h)/2;
        I f=(1+p/h)/2;
        sg=f*(1-r/sq(gap)); sy=f*2*y*sq(z)/gap; sz=f*2*z*sq(y)/gap;
    }
    I u=v-vl,want=2+v*T+v*u/coef;
    I idm=A*(1-sq(sq(v/31))-sq(want/s));
    I cah=0,cv=0,cs=0;
    I sw=u*vl+2*s*a;
    bool rational=a.h<0 && sw.l<=0;
    bool piece=a.l>=0 || sw.h>=0;
    if(a.l>0 && sw.l<=0){
        // Positive a and the positive-part formula need not meet at sw=0.
        assert(sw.h<0 && "positive CAH jump: subdivide before continuing");
        rational=true;piece=false;
    }
    if(rational){
        I den=larger(sq(vl)-2*s*a,vl*v);
        cah=sq(v)*a/den;cv=2*a*v/den;cs=2*sq(a*v/den);
    }
    if(piece){
        I du=pos(u);
        auto add=[&](I old,I val){return rational?hull(old,val):val;};
        cah=add(cah,a-sq(du)/(2*s));cv=add(cv,(0-du)/s);cs=add(cs,sq(du/s)/2);
    }
    I r=neg(idm-cah),h=half_tanh(r),value=idm+cool*(2*h-r);
    if(!derivatives) return {value,0,0,0,0,0};
    I f=cool*sq(h),iv=0-A*(4*sq(v/31)*v/sq(I(31))+2*want*(T+(2*v-vl)/coef)/sq(s));
    I is=2*A*sq(want/s)/s,ds=is+f*(cs-is);
    return {value,iv+f*(cv-iv),0-ds*sg,ds*sy,ds*sz,(f-1)*2*A*want*v/sq(s)};
}
struct Input { I g,l,v,e,b,y; };
Input init(const double *p) {
    if(!p) return {12,65,16,16,16,I(36)/10};
    return {decimal(p[0]),decimal(p[1]),decimal(p[2]),decimal(p[3]),decimal(p[4]),decimal(p[5])};
}
struct Run {J obs[3],gap[41]; I G=100; int j=0;};
Run model(int path,J z,J T,J d,J total,Input in){
    J x=constant(0),v=constant(in.v);
    Run out;
    I Z=z.range(),H=T.range();
    for(int i=0;i<=80;i++){
        I t=I(i)/20,r=I(max(0,i-40))/20;
        I ae=i<40?I(0):I(-13)/10,al=i<40?I(0):I(16)/10;
        I X=in.g+in.e*t+ae*sq(r)/2,L=in.l+in.b*t+al*sq(r)/2;
        I ve=in.e+ae*r,vl=in.b+al*r,ca=i<40?I(0):A;
        if(i>=40){
            J gap=constant(X)-x;
            out.gap[i-40]=gap;
            if(gap.c.h<out.gap[out.j].c.h)out.j=i-40;
            out.G=lesser(out.G,gap.range());
            if(i==80)break;
        }
        J y=constant(in.y);
        if(i>=40){
            I u=ease(r/2);
            y=(y-total)*(1-u)+constant(I(18)/10*u);
        }else if(path==0)y=y-total*ease(t/2);
        else if(i<20)y=y-d*ease(t);
        else y=y-d-(total-d)*ease(t-1);
        I a=force(v.c,X-x.c,y.c,z.c,T.c,ve,ae,true,false).f;
        I b=force(v.c,L-x.c,0,z.c,T.c,vl,ca,false,false).f;
        I V=v.range(),P=x.range();
        F e=force(V,X-P,y.range(),Z,H,ve,ae,true,true);
        F l=force(V,L-P,0,Z,H,vl,ca,false,true);
        J vn=constant(v.c+dt*lesser(a,b));
        for(int k=0;k<2;k++){
            auto grad=[&](F q){
                return (1+dt*q.v)*v.g[k]+dt*(q.x*x.g[k]+q.y*y.g[k]+q.z*z.g[k]+q.t*T.g[k]);
            };
            vn.g[k]=e.f.h<l.f.l?grad(e):l.f.h<e.f.l?grad(l):hull(grad(e),grad(l));
        }
        x=x+(v+vn)*(dt/2);v=vn;
        if(i==9||i==19||i==29)out.obs[i/10]=v;
    }
    return out;
}
Run base(int k,J z,J T,Input in){
    return model(k,z,T,constant(k==1?I(1)/2:k>=3?I(1)/4:I(0)),
                 constant(k==3?I(2)/5:I(1)/2),in);
}
J stat(const Run &r){
    return (constant(0)-r.obs[0]-r.obs[1]*2-r.obs[2]*3)*(I(1)/6);
}
void write(double *p,const Run &r){
    put(p,stat(r).range());put(p+2,r.G);
    for(int j=0;j<3;j++)put(p+4+2*j,r.obs[j].range());
}
extern "C" void v3_param_grid(int nz,int nt,int paths,const double *ic,double *out){
    Input in=init(ic);
    batch(nz*nt*paths,[&](int i){
        int j=i%(nz*nt);
        J z=variable2(0,3+I(4*(j/nt)+2)/nz,I(2)/nz);
        J T=variable2(1,I(13)/10+I(2*(j%nt)+1)/(10*nt),I(1)/(10*nt));
        write(out+10*i,base(i/(nz*nt),z,T,in));
    });
}
extern "C" void v3_point_eval(int n,const double *rows,const double *ic,double *out){
    Input in=init(ic);
    batch(n,[&](int i){
        auto p=rows+5*i;
        auto val=[&](int j){return constant(decimal(p[j]));};
        write(out+10*i,model(int(p[0]),val(1),val(2),val(3),val(4),in));
    });
}
} // namespace v3
