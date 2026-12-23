#include "v3_action.cpp"
#include <cmath>
// Product-grid trapezoids, standard-deviation units. For a feedback arm,
// maximize over continuations AFTER integrating the last two coordinates.
extern "C" double marginal(const double *p,double lambda,double dx){
    using Four=std::array<double,4>;
    std::vector<Four> pdf[5][3];
    for(int k=0;k<5;k++)for(int j=0;j<3;j++){
        Four m;
        for(int l=0;l<4;l++)m[l]=p[(k*4+l)*3+j]*10;
        auto range=std::minmax_element(m.begin(),m.end());
        double start=*range.first-7;
        int count=int(std::ceil((*range.second+7-start)/dx));
        for(int i=0;i<=count;i++){
            Four f;
            for(int l=0;l<4;l++){
                double z=start+i*dx-m[l];
                f[l]=std::exp(-.5*z*z)*.3989422804014327;
            }
            pdf[k][j].push_back(f);
        }
    }
    auto plane=[&](int k,Four a){
        double s=0;
        for(auto &b:pdf[k][1]){
            double u=a[0]*b[0],v=a[1]*b[1],w=a[2]*b[2],x=a[3]*b[3];
            for(auto &c:pdf[k][2])
                s+=max(0.,(v*c[1]+x*c[3])-lambda*(u*c[0]+w*c[2]));
        }
        return s;
    };
    double best=0;
    for(int k=0;k<4;k++){
        double sum=0;
        for(auto &a:pdf[k][0]){
            double f=plane(k,a);
            sum+=k==3?max(f,plane(4,a)):f;
        }
        best=max(best,sum*.5*dx*dx*dx);
    }
    return best+.05*lambda;
}
