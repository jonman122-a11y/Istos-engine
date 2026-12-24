// Numbers for the inputs in half precision that products of a few words read: a 32nd of the value. Cards may cut a number off when they
// shorten it (AMD does), so it is rounded to one of its values first. A large number stays at the largest. What is no number, or infinite,
// must arrive as no number: clamp() may make a number of it, and then nobody learns that the state is broken. Found by its bits.
uint shorter(vec2 v) {
    uint h = packHalf2x16(uintBitsToFloat((floatBitsToUint(clamp(v / 32.0, -65504.0, 65504.0)) + 0x1000u) & 0xffffe000u));
    bvec2 broken = equal(floatBitsToUint(v) & 0x7f800000u, uvec2(0x7f800000u));
    if (broken.x) h = (h & 0xffff0000u) | 0x7e00u;
    if (broken.y) h = (h & 0x0000ffffu) | 0x7e000000u;
    return h;
}
