#include "placement/route_map.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace qe::placement;
    const Histogram base{1,1,1,1, 1,1,1,1};
    const Histogram a{4,0,0,0, 0,0,0,4}, b{0,0,4,0, 0,4,0,0};
    const Histogram x{0,4,0,0, 0,0,4,0}, y{0,0,0,4, 4,0,0,0};
    RouteMap map(2,4,1,base);
    RouteForecast q, r;
    assert(map.valid() && map.predict(a,q) && q.learned == q.prompt && !map.size());
    assert(map.observe(a,x) && map.observe(b,y));
    assert(map.predict(a,q) && map.predict(b,r) && map.size() == 2);
    assert(q.matches == 1 && q.learned[1] > q.learned[3] && r.learned[1] < r.learned[3]);
    assert(q.global == r.global && q.confidence > 0 && q.confidence <= .65);
    assert(map.predict(base,q) && map.predict(base,r) && q.learned == r.learned);
    assert(!map.observe(a, {}) && !map.observe({}, x) && map.size() == 2);
    assert(!map.observe(a, {1,1,1,1, 1,1,1,0}));
    assert(!map.predict({},q) && q.learned.empty());
    assert(!RouteMap(2,4,2,a).valid() && !RouteMap(0,4,1,{}).valid());
    assert(!RouteMap(2,4,2,{1,1,1,0, 1,1,1,0}).valid());
    assert(!RouteMap(2,4,1,Histogram(8,0)).valid());
    for (int i = 0; i < 32; ++i) assert(map.observe(b,y));
    assert(map.size() == 32 && map.predict(a,q) && !q.matches && q.learned == q.pooled);
    map.clear();
    assert(!map.size() && map.predict(a,q) && q.learned == q.prompt);
    std::cout << "Route map tests passed\n";
}
