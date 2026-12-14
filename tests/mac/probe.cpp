#include "llama-f5vb-bank.h"
#include "f5t-tvm10-tables.h"
#include "decode.metal"
#include "dot.h"
#include <fstream>
#include <iostream>
#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "runner.h"
#endif

using namespace f5vb_bank;
static void check(const char * error) {
    if (error) throw std::runtime_error(error);
}

// Independent serial reference. Walk each column across packets, MSB first.
static void compare(const uint32_t * words, const RecHdr & h, const RecSec & s) {
    const auto * bytes = reinterpret_cast<const uint8_t *>(words);
    const unsigned packets = h.m / (32 * s.V);
    const unsigned args[] = {s.k, s.V, s.B, h.block / (32 * s.V), s.off_path, s.off_seed,
                             unsigned(TVM10_OFF[s.cls])};
    std::vector<uint16_t> out(h.m * s.k);
    for (unsigned id = 0; id < packets * s.k; ++id)
        unpack(words, tvm10_table_half, out.data(), args, id);
    for (unsigned col = 0; col < s.k; ++col) {
        unsigned state = 0;
        for (unsigned p = 0; p < packets; ++p) {
            if (p % args[3] == 0) {
                state = 0;
                unsigned bit = ((p / args[3]) * s.k + col) * (h.L - s.B);
                for (unsigned n = 0; n < h.L - s.B; ++n, ++bit)
                    state = 2 * state + ((bytes[s.off_seed + bit / 8] >> (7 - bit % 8)) & 1);
            }
            const unsigned id = p * s.k + col;
            for (unsigned bit = 0; bit < s.B * 32; ++bit) {
                const unsigned w = words[s.off_path / 4 + id * s.B + bit / 32];
                state = (state * 2 + ((w >> (31 - bit % 32)) & 1)) % 1024;
                if ((bit + 1) % s.B) continue;
                for (unsigned j = 0; j < s.V; ++j)
                    if (out[(id * 32 + bit / s.B) * s.V + j] != tvm10_table_half[args[6] + state * s.V + j])
                        check("host unpack mismatch");
            }
        }
    }
    shader::compare_dot(words, h, s, out);
#ifdef __APPLE__
    compare_metal(words, h.used, args, packets * s.k, out);
#endif
}

#include "product.h"

int main(int argc, char ** argv) try {
    if (argc != 2) check("expected fixture directory");
#ifdef TEST_GGML
    auto gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) check("no GPU backend");
#endif
    Bank banks[3];
    const char * names[] = {"gate", "up", "down"};
    const uint64_t sizes[] = {1267709376, 1267709376, 1763212480};
    for (int p = 0; p < 3; ++p) {
        std::ifstream f(std::string(argv[1]) + "/" + names[p], std::ios::binary);
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), {});
        auto & bank = banks[p];
        auto error = parse_bank(data.data(), data.size(), sizes[p], 896, p == 2 ? 3584 : 3072,
                                p == 2 ? 3072 : 3584, bank, p == 2);
        if (!error.empty()) check(error.c_str());
        std::ifstream ff(std::string(argv[1]) + "/full-" + names[p], std::ios::binary);
        std::vector<uint8_t> full((std::istreambuf_iterator<char>(ff)), {});
        std::vector<float> refs[2], input(bank.d);
        for (unsigned j = 0; j < bank.d; ++j) input[j] = (int((j*37)%101)-50)/64.f;
        for (int t = 0; t < 2; ++t) {
            unsigned id = t ? 21 : 0;
            const auto & e = bank.ent[id];
            if (!e.off || e.len % 4 || (t ? e.len != full.size() : e.off + e.len != data.size()))
                check("unexpected record length");
            auto rec = t ? full.data() : data.data() + e.off;
            check(check_record(rec, e.len, bank.m, bank.d, e.m, e.d, p == 2));
            check(check_record_mask(rec, bank, id, 3072));
            RecHdr h;
            memcpy(&h, rec, sizeof h);
            if (h.version != 3 || h.L != 10 || !(h.flags & 128)) check("expected built-in TVM10");
            std::vector<uint32_t> words(e.len / 4);
            memcpy(words.data(), rec, e.len);
            for (unsigned i = 0; i < h.nsec; ++i) {
                RecSec s;
                memcpy(&s, rec + h.off_sec + i * sizeof s, sizeof s);
                compare(words.data(), h, s);
            }
            std::cout << names[p] << " " << h.m << " x " << h.d << " raw values matched";
            refs[t] = reference(words.data(), h, bank.m, input);
            std::cout << "\n";
        }
#ifdef TEST_GGML
        for (int tokens : {1, 2, 45}) product(gpu, bank, data, full, input, refs, tokens);
#endif
    }
#ifdef TEST_GGML
    ggml_backend_free(gpu);
#endif
    unsigned compact = 0;
    for (unsigned i = 0; i < 896; ++i) {
        check(check_expert_units(banks[0], banks[1], banks[2], i, 3072));
        compact += banks[0].ent[i].m == 2560;
    }
    if (compact != 832) check("unexpected compact expert count");
    std::cout << "896 index masks matched across projections, " << compact << " compact experts\n";
#ifdef __APPLE__
    std::cout << "Metal and host unpack passed (no inference)\n";
#else
    std::cout << "Host unpack passed (Metal skipped, no inference)\n";
#endif
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
