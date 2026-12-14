// Test-only TVM10 unpacker. One thread per packet and coded column.
// The host has validated the record. Output is raw half bits before scaling.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
kernel void unpack(device const uint * words [[buffer(0)]],
                   device const ushort * tables [[buffer(1)]],
                   device ushort * out [[buffer(2)]],
                   constant uint * args [[buffer(3)]],
                   uint id [[thread_position_in_grid]]) {
    device const uchar * bytes = (device const uchar *) words;
#else
static void unpack(const uint32_t * words, const uint16_t * tables, uint16_t * out,
                   const unsigned * args, unsigned id) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(words);
#endif
    const unsigned k = args[0], v = args[1], b = args[2], per_block = args[3];
    const unsigned packet = id / k, col = id % k;
    const unsigned start = args[4] / 4 + id * b;
    unsigned state = 0;
    if (packet % per_block == 0) {
        const unsigned first = ((packet / per_block) * k + col) * (10 - b);
        for (unsigned bit = first; bit < first + 10 - b; ++bit)
            state = (state << 1) | ((bytes[args[5] + bit / 8] >> (7 - bit % 8)) & 1u);
    } else {
        state = words[start - k * b + b - 1];
    }
    for (unsigned step = 0; step < 32; ++step) {
        const unsigned bit = step * b, i = start + bit / 32, shift = bit % 32;
        unsigned bits = words[i] << shift;
        if (shift + b > 32) bits |= words[i + 1] >> (32 - shift);
        state = ((state << b) | (bits >> (32 - b))) & 1023u;
        for (unsigned j = 0; j < v; ++j)
            out[(id * 32 + step) * v + j] = tables[args[6] + state * v + j];
    }
}
