// Test the stock CPU routed-expert operation against one complete, exported expert.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstring>

extern "C" int routed(int kind, int down, const void * packed, size_t size,
                      const float * x, float * y) {
    int m = down ? 3584 : 3072, d = down ? 3072 : 3584;
    constexpr int n = 64;
    ggml_cpu_init();
    auto * ctx = ggml_init({64u << 20, nullptr, false});
    if (!ctx) return 1;
    auto * a = ggml_new_tensor_3d(ctx, ggml_type(kind), d, m, 1);
    if (ggml_nbytes(a) != size) {
        ggml_free(ctx);
        return 2;
    }
    auto * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 1, n);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n);
    memcpy(a->data, packed, size);
    memcpy(b->data, x, n*d*sizeof(float));
    memset(ids->data, 0, n*sizeof(int32_t));
    auto * result = ggml_mul_mat_id(ctx, a, b, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    auto status = ggml_graph_compute_with_ctx(ctx, graph, 2);
    if (status == GGML_STATUS_SUCCESS) memcpy(y, result->data, n*m*sizeof(float));
    ggml_free(ctx);
    return status;
}
