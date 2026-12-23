#include "v3_gap.cpp"
namespace v3 {
// Coordinates are first displacement and final cumulative displacement.
Run action(const double *p,double z,double t){
    auto axis=[&](int k){
        I a=decimal(p[2*k]),b=decimal(p[2*k+1]);
        return variable2(k,(a+b)/2,(b-a)/2);
    };
    return model(1,constant(decimal(z)),constant(decimal(t)),axis(0),axis(1),init(nullptr));
}
extern "C" void action_grid(int n,const double *p,double *out){
    batch(n,[&](int i){
        auto a=p+6*i;
        write(out+10*i,action(a,a[4],a[5]));
    });
}
extern "C" void joint(int n,const double *p,double *out){
    batch(n,[&](int i){
        auto a=p+8*i;
        Run l=action(a,a[4],a[5]),h=action(a,a[6],a[7]);
        I D=0,g=100;
        for(int k=0;k<3;k++) D=D+sq((h.obs[k]-l.obs[k]).range()*10);
        for(auto &v:h.gap)g=lesser(g,(v-l.gap[l.j]).range());
        auto x=out+4*i;
        x[0]=up(std::sqrt(max(0.,D.h)));x[1]=g.l;x[2]=l.G.h;x[3]=h.G.l;
    });
}
} // namespace
