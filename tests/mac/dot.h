// Compile the arithmetic from f5t.metal directly as C++ for a portable check.
// This exercises packet boundaries and table lookup, not GPU synchronization.
namespace shader {
using uint = unsigned;
using ulong = unsigned long;
using uchar = unsigned char;
using half = _Float16;
using std::fma;
#define thread
#define device
#define FOR_UNROLL(x) for (x)
#include "dot.inc"
#undef FOR_UNROLL
#undef device
#undef thread

static void compare_dot(const uint32_t * words, const f5vb_bank::RecHdr & header,
                        const f5vb_bank::RecSec & section, const std::vector<uint16_t> & raw) {
    f5t_header h;
    f5t_section s;
    static_assert(sizeof(h) == sizeof(header) && sizeof(s) == sizeof(section));
    memcpy(&h, &header, sizeof(h));
    memcpy(&s, &section, sizeof(s));
    static half table[TVM10_TABLE_HALVES];
    memcpy(table, tvm10_table_half, sizeof(table));
    std::vector<float> x(s.k);
    for (unsigned j = 0; j < s.k; ++j) x[j] = (int(j % 23) - 11) / 16.f;
    for (unsigned r = 0; r < h.m; r += 8) for (unsigned t = 0; t < 128; ++t) {
        float acc[8] = {}, expected[8] = {};
        switch (s.cls) {
#define DOT(C,V,B) case C: f5t_dot<V,B>((const uchar *)words,h,s,x.data(),r,t,acc,table); break
            DOT(1,4,2); DOT(2,4,4); DOT(3,4,6); DOT(4,2,4); DOT(5,2,5); DOT(6,2,6);
#undef DOT
            default: throw std::runtime_error("unknown TVM10 class");
        }
        const unsigned stride = 32*s.V;
        for (unsigned j = t; j < s.k; j += 128) for (unsigned k = 0; k < 8; ++k) {
            half w;
            memcpy(&w, &raw[((r/stride)*s.k+j)*stride + r%stride+k], sizeof(w));
            expected[k] = std::fma(float(w), x[j], expected[k]);
        }
        for (unsigned k = 0; k < 8; ++k)
            if (acc[k] != expected[k]) throw std::runtime_error("shader dot mismatch");
    }
}
}
