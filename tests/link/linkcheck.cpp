// Link check for the vendored Strata routine library: built with /WHOLEARCHIVE over the vendored static
// libraries, so every object file is linked and every external reference inside the vendored subset must
// resolve. It runs no GPU code; executing it only prints the line below.
#include <cstdio>

int main() {
    std::printf("qe_vendor_linkcheck: vendored Strata subset linked whole\n");
    return 0;
}
