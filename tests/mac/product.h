// Independent scalar projection. Use the checked packet unpacker and sum
// in double precision, comparing results with tolerance for parallel reduction.
static std::vector<float> reference(const uint32_t * words, const RecHdr & h, unsigned m,
                                    const std::vector<float> & input) {
    const auto * r = reinterpret_cast<const uint8_t *>(words);
    auto fp = [&](unsigned off) { float v; memcpy(&v, r + off, 4); return v; };
    const unsigned width = h.d & -h.d, q = h.d / width;
    std::vector<float> x(h.d), rotated(h.d);
    for (unsigned i = 0; i < h.d; i++)
        x[i] = (r[h.off_signs + i/8] & (128 >> (i%8))) ? -input[i] : input[i];
    for (unsigned step = 1; step < width; step *= 2)
        for (unsigned i = 0; i < h.d; ++i) if (!(i & step)) {
            float a = x[i], b = x[i+step];
            x[i] = a+b;
            x[i+step] = a-b;
        }
    const float norm = float(1.0 / std::sqrt(double(width)));
    for (unsigned i = 0; i < h.d; ++i) {
        float y = 0;
        for (unsigned j = 0; j < q; ++j)
            y = std::fma(q == 1 ? 1.f : fp(h.off_mix + 4*(i/width*q+j)), x[j*width+i%width]*norm, y);
        rotated[i] = y * (fp(h.off_scale+4*i) * ((h.flags & 4) ? fp(52) : 1.0f));
    }
    std::vector<double> sum(m);
    for (unsigned i = 0; i < h.nsec; ++i) {
        RecSec s;
        memcpy(&s, r+h.off_sec+sizeof(s)*i, sizeof(s));
        const unsigned args[] = {s.k, s.V, s.B, h.block/(32*s.V), s.off_path, s.off_seed,
                                 unsigned(TVM10_OFF[s.cls])};
        std::vector<uint16_t> out(s.k*h.m);
        for (unsigned id = 0; id < s.k*(h.m/(32*s.V)); ++id) {
            unpack(words, tvm10_table_half, out.data(), args, id);
            const float a = rotated[words[s.off_cols/4+id%s.k]];
            for (unsigned j = 0; j < 32*s.V; ++j) {
                _Float16 w;
                memcpy(&w, &out[id*32*s.V+j], 2);
                sum[id/s.k*32*s.V+j] += double(w)*a;
            }
        }
    }
    std::vector<float> result(sum.begin(), sum.end());
    double norm2 = 0;
    for (float y : result) norm2 += double(y)*y;
    if (!std::isfinite(norm2) || norm2 == 0) check("invalid reference");
    std::cout << " reference L2 " << std::sqrt(norm2);
    return result;
}

#ifdef TEST_GGML
#include "ggml-f5vb.h"
#include "ggml-alloc.h"
static void product(ggml_backend_t gpu, const Bank & bank, const std::vector<uint8_t> & prefix,
                    const std::vector<uint8_t> & full, const std::vector<float> & input,
                    const std::vector<float> ref[2], int tokens) {
    // Repack experts 0 and 21 as slots 0 and 1. Slot 2 is deliberately absent.
    const size_t second = prefix.size(), table = second + full.size();
    std::vector<uint8_t> bytes(table + sizeof(tvm10_table_half));
    memcpy(bytes.data(), prefix.data(), prefix.size());
    memcpy(bytes.data()+second, full.data(), full.size());
    memcpy(bytes.data()+table, tvm10_table_half, sizeof(tvm10_table_half));
    memcpy(bytes.data()+96, prefix.data()+64+21*32, 32);
    memcpy(bytes.data()+96, &second, 8);
    memset(bytes.data()+128, 0, 32);
    auto * ctx = ggml_init({4u << 20, nullptr, true});
    auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F5T_C08, bank.d, bank.m, 3);
    weights->op_params[0] = GGML_F5VB_TVM10_LEAF;
    weights->op_params[1] = table/64;
    auto * raw = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, bytes.size());
    auto * buf = ggml_backend_alloc_buffer(gpu, std::max(bytes.size(), ggml_nbytes(weights)));
    if (!buf || ggml_backend_tensor_alloc(buf, raw, ggml_backend_buffer_get_base(buf)) ||
        ggml_backend_tensor_alloc(buf, weights, ggml_backend_buffer_get_base(buf))) check("bank allocation failed");
    ggml_backend_tensor_set(raw, bytes.data(), 0, bytes.size());
    const int nx = bank.d == 3072 ? 3 : 1;
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bank.d, nx, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, tokens);
    auto * y = ggml_mul_mat_id(ctx, weights, x, ids);
    if (!ggml_backend_supports_op(gpu, y)) check("unsupported Metal MUL_MAT_ID");
    auto * work = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!work) check("scratch allocation failed");
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    std::vector<int32_t> routes(3*tokens);
    for (int i = 0; i < 3*tokens; ++i) routes[i] = (i+i/3)%3;
    ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    std::vector<float> inputs;
    for (int i = 0; i < tokens*nx; ++i)
        for (auto a : input) inputs.push_back(i%2 ? -a : a);
    ggml_backend_tensor_set(x, inputs.data(), 0, ggml_nbytes(x));
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) check("graph failed");
    std::vector<float> output(ggml_nelements(y));
    ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
    double err = 0, energy = 0;
    for (int i = 0; i < tokens*3; ++i) for (unsigned j = 0; j < bank.m; ++j) {
        float actual = output[i*bank.m+j];
        bool zero = routes[i] == 2 || (routes[i] == 0 && j >= bank.ent[0].m);
        float expected = zero ? 0 : ref[routes[i]][j]*(((nx == 1 ? i/3 : i)%2) ? -1 : 1);
        if (!std::isfinite(actual) || (zero && actual != 0)) check("invalid output or padding");
        err += std::pow(double(actual)-expected,2);
        energy += double(expected)*expected;
    }
    std::cout << "Metal tokens " << tokens << " relative L2 error " << std::sqrt(err/energy) << "\n";
    if (!(err <= 1e-8 * energy)) check("Metal projection mismatch");
    ggml_backend_buffer_free(work);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
#endif
