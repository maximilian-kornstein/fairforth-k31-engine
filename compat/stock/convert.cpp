// Restore one TVM10 matrix in its original coordinates before upstream GGML packing.
#include "ggml.h"
#include "llama-f5vb-bank.h"
#include "tables.h"

namespace {
using namespace f5vb_bank;

template<typename T>
T read_at(const uint8_t * p) {
    T value;
    memcpy(&value, p, sizeof value);
    return value;
}

const float * lookup() {
    static const auto table = [] {
        std::array<float, TVM10_TABLE_HALVES> a;
        ggml_fp16_to_fp32_row(tvm10_table_half, a.data(), a.size());
        return a;
    }();
    return table.data();
}

uint32_t bit(const uint8_t * data, size_t i) {
    return (data[i/8] >> (7 - i%8)) & 1;
}

const char * restore(const uint8_t * src, size_t len, bool down, float * dest) {
    const int rows = down ? 3584 : 3072, cols = down ? 3072 : 3584;
    if (auto err = check_record(src, len, rows, cols, 0, 0, down ? 1 : 0)) return err;
    auto h = read_at<RecHdr>(src);
    if (h.version != 3 || !(h.flags & 128) || h.L != 10) return "expected built-in TVM10";
    const int m = h.m, d = h.d, w = d & -d, q = d/w;
    const float gain = h.flags & 4 ? read_at<float>(src + 52) : 1;
    std::vector<float> y(m*d);
    for (unsigned i = 0; i < h.nsec; ++i) {
        auto s = read_at<RecSec>(src + h.off_sec + i*sizeof(RecSec));
        const int v = s.V, b = s.B;
        if (s.cls > 6 || TVM10_V[s.cls] != v || TVM10_B[s.cls] != b || h.block % (32*v))
            return "invalid TVM10 class or block";
        const float * lut = lookup() + TVM10_OFF[s.cls];
        std::vector<int> state(s.k);
        for (int p = 0; p < m/(32*v); ++p) {
            const int row = p*32*v;
            for (unsigned j = 0; j < s.k; ++j) {
                const unsigned col = read_at<uint32_t>(src + s.off_cols + j*4);
                const float scale = read_at<float>(src + h.off_scale + col*4);
                int st = state[j];
                if (row % h.block == 0) {
                    st = 0;
                    size_t start = (row/h.block*s.k + j)*(10-b);
                    for (int k = 0; k < 10-b; ++k) st = st*2 + bit(src+s.off_seed, start+k);
                }
                auto path = src + s.off_path + (p*s.k+j)*b*4;
                for (int t = 0; t < 32; ++t) {
                    for (int k = t*b; k < (t+1)*b; ++k) {
                        uint32_t word = read_at<uint32_t>(path + k/32*4);
                        st = ((st << 1) | ((word >> (31-k%32)) & 1)) & 1023;
                    }
                    for (int a = 0; a < v; ++a)
                        y[(row+t*v+a)*d+col] = lut[st*v+a]*scale*gain;
                }
                state[j] = st;
            }
        }
    }
    // Inverse mixer, Walsh-Hadamard transform, then signed normalization.
    std::vector<float> signs(d), mix(q*q), row(d);
    for (int j = 0; j < d; ++j) signs[j] = (bit(src+h.off_signs, j) ? -1.f : 1.f)/std::sqrt(float(w));
    if (q > 1) memcpy(mix.data(), src+h.off_mix, q*q*4);
    else mix[0] = 1;
    std::vector<int> kept;
    const bool compact = m != rows || d != cols;
    for (int j = 0; j < 3072; ++j)
        if (!compact || (src[h.rsv[1]+16+j/8] >> (j%8) & 1)) kept.push_back(j);
    if (int(kept.size()) != (down ? d : m)) return "mask width mismatch";
    std::fill_n(dest, rows*cols, 0.f);
    for (int r = 0; r < m; ++r) {
        std::fill(row.begin(), row.end(), 0.f);
        for (int j = 0; j < q; ++j)
            for (int i = 0; i < q; ++i)
                for (int k = 0; k < w; ++k)
                    row[j*w+k] += mix[i*q+j]*y[r*d+i*w+k];
        for (int step = 1; step < w; step *= 2)
            for (int j = 0; j < d; j += 2*step)
                for (int k = j; k < j+step; ++k) {
                    float a = row[k], b = row[k+step];
                    row[k] = a+b;
                    row[k+step] = a-b;
                }
        float * output = dest + (down ? r : kept[r])*cols;
        for (int j = 0; j < d; ++j) {
            float val = row[j]*signs[j];
            if (!std::isfinite(val)) return "non-finite coefficient";
            output[down ? kept[j] : j] = val;
        }
    }
    return nullptr;
}
} // namespace

extern "C" const char * transcode(const uint8_t * src, size_t len, int down, int kind,
                                  void * out, size_t capacity, float * reference, float * check) {
    try {
        const int m = down ? 3584 : 3072, d = down ? 3072 : 3584;
        auto type = ggml_type(kind);
        if (type != GGML_TYPE_F16 && type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q4_0 &&
            type != GGML_TYPE_Q2_K && type != GGML_TYPE_Q1_0) return "unsupported type";
        if (ggml_row_size(type, d)*m != capacity) return "wrong output capacity";
        std::vector<float> data;
        if (!reference) {
            data.resize(m*d);
            reference = data.data();
        }
        if (auto err = restore(src, len, down, reference)) return err;
        if (ggml_quantize_chunk(type, reference, out, 0, m, d, nullptr) != capacity)
            return "short quantization";
        if (!ggml_validate_row_data(type, out, capacity)) return "invalid packed data";
        if (check) {
            auto fn = ggml_get_type_traits(type)->to_float;
            if (!fn) return "missing dequantizer";
            fn(out, check, m*d);
        }
        return nullptr;
    } catch (...) {
        return "TVM10 conversion failed";
    }
}
