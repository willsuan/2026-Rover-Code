#include "sweep.hpp"
#include <iostream>
#include <vector>

using namespace corridor;

void require(bool ok) {
    if (!ok) throw std::runtime_error("corridor test failed");
}

int main() {
    std::array<float,4> plane{1.f,2.f,3.f,4.f};
    require(bilinear<2,2>(plane.data(),0.5,0.5)==2.5f);
    require(bilinear<2,2>(plane.data(),1.5,1.5)==1.f);
    require(bilinear<2,2>(plane.data(),-0.5,0.0)==0.5f);
    require(bilinear<2,2>(plane.data(),-5.0,0.)==0.f);
    require(bilinear<2,2>(plane.data(),0.,2.)==0.f);
    require(bilinear<2,2>(plane.data(),0.,1.)==3.f);
    require(bilinear<2,2>(plane.data(),0.5/32.,0.)==1.f);
    require(bilinear<2,2>(plane.data(),1.5/32.,0.)==1.f+2.f/32.f);
    require(bilinear<2,2>(plane.data(),std::numeric_limits<double>::infinity(),1.)==0.f);

    std::vector<float> ground(kHeight*kWidth,1.f);
    std::vector<float> ranges(kRangeHeight*kRangeWidth,2.f);
    Footprint layout{};
    std::array<double,8> poses{1.025,.025,1.,0.,1.025,.025,1.,0.};
    const auto evaluate=[&](bool edge) {
        return (edge?sweep<true>:sweep<false>)(poses.data(),2,layout,ranges.data(),ground.data());
    };
    auto a=evaluate(false);
    require(a.link==2.f && a.wheel==2.f && a.exposure==1. && a.pressure==0.f);
    ranges[(kMargin+24)*kRangeWidth+kMargin+12]=0.f;
    auto b=evaluate(false), c=evaluate(true);
    require(b.wheel==2.f && c.wheel < 1.f && c.link==b.link);
    ranges[(kMargin+24)*kRangeWidth+kMargin+10]=0.f;
    auto d=evaluate(false);
    require(d.wheel==0.f && d.link==0.f && d.pressure==1.f);
    poses[1]=51.;
    auto e=evaluate(true);
    require(e.exposure==.5);
    poses[2]=0.;
    try {
        evaluate(false);
        return 1;
    } catch (const std::invalid_argument&) {}
    std::cout<<"Footprint tests passed\n";
}
