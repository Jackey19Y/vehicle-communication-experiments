#include "v3_gap.cpp"
namespace v3 {
I backward_acc(I v,I gap,I y,I z,I T,bool ego){
    I s=gap;
    if(ego){
        I m=exact((gap.l+gap.h)/2),r=sq(y*z)-sq(W)/4;
        I p=m+r/m+(gap-m)*(1-r/sq(gap));
        s=(p+root(sq(p)+sq(W)))/2;
    }
    I h=A*(1-sq(sq(v/31))-sq((2+v*T+v*(v-16)/coef)/s));
    I c=0-sq(pos(v-16))/(2*s);
    auto mix=[](double i,double j){
        I r=neg(exact(i)-exact(j));
        return exact(i)+cool*(2*half_tanh(r)-r);
    };
    return {mix(h.l,c.l).l,mix(h.h,c.h).h};
}
// Solve the inverse trapezoid on a box. Inclusion and contraction check
// guarantee a unique local preimage for every trajectory in this box.
extern "C" void past(int n,const double *rows,int side,double *out){
    batch(n,[&](int j){
        auto p=rows+4*j;
        I z=hull(decimal(p[0]),decimal(p[1])),T=hull(decimal(p[2]),decimal(p[3]));
        I x=0,v=16;
        for(int i=1;i<=40;i++){
            auto step=[&](I u,bool check){
                I pos=x-(v+u)/40;
                I g=12-I(4*i)/5-pos,h=65-I(4*i)/5-pos,y=I(side)/10;
                if(check)for(F f:{force(u,g,y,z,T,16,0,true,true),
                                   force(u,h,0,z,T,16,0,false,true)}){
                    I b=(f.v-f.x/40)*dt;
                    assert(b.l>-.95 && b.h<.95);
                }
                return v-dt*lesser(backward_acc(u,g,y,z,T,true),
                                   backward_acc(u,h,0,z,T,false));
            };
            I u=v;
            for(int k=0;k<6;k++) u=step(u,false);
            for(int k=0;;k++){
                assert(k<15);
                I extra=exact(1e-13)+exact(.001)*(exact(u.h)-exact(u.l));
                I box=u+I(-1,1)*extra;
                I test=step(box,true);
                if(test.l>=box.l && test.h<=box.h){u=test;break;}
                u=test;
            }
            x=x-(v+u)/40; v=u;
            if(i%10==0)put(out+8*j+2*(4-i/10),v);
        }
    });
}
} // namespace
