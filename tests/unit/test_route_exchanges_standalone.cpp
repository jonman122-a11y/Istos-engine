#include "placement/route_exchanges.hpp"
#include <cassert>
#include <iostream>
#include <limits>
int main() {
    using namespace qe::placement;
    std::vector<Exchange> p;
    std::vector<uint8_t> live{1,1,1,1, 0,1,0,1, 0,1,0,1};
    std::vector<uint32_t> b{1,1,1,1, 3,3,4,5, 1,1,1,1};
    std::vector<double> r{0.,0.,0.,0., .6,.1,1.,0., .8,0.,.5,.49};
    assert(route_exchanges(4,live,b,r,64,32,p) && p.size()==2);
    assert(p[0].evict==5 && p[0].promote==4 && p[0].net_bytes==45.);
    assert(p[1].evict==9 && p[1].promote==8);
    assert(route_exchanges(4,live,b,r,1,32,p) && p.size()==1);
    assert(route_exchanges(4,live,b,r,64,1,p) && p.empty());
    assert(route_exchanges(4,live,b,r,0,32,p) && p.empty());
    assert(route_exchanges(4,std::vector<uint8_t>(12,1),b,r,64,32,p) && p.empty());
    assert(!route_exchanges(4,{},b,r,64,32,p));
    r[4]=std::numeric_limits<double>::quiet_NaN();
    assert(!route_exchanges(4,live,b,r,64,32,p) && p.empty());
    std::cout << "Bounded exchange tests passed\n";
}
