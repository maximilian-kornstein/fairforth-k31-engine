// One real TVM10 record replicated into slots, with repeated routes and masked lanes.
#include <cmath>
#include "ggml-alloc.h"
#include "ggml.h"
#include "ggml-cuda.h"
#include "llama-f5vb-bank.h"
#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char ** argv) {
    if (argc != 4) return 2;
    std::ifstream file(argv[1], std::ios::binary);
    std::vector<uint8_t> rec((std::istreambuf_iterator<char>(file)), {});
    using namespace f5vb_bank;
    RecHdr h;
    if (rec.size() < sizeof h) return 3;
    memcpy(&h, rec.data(), sizeof h);
    const bool down = std::string(argv[2]) == "down";
    const int d = h.d, m = h.m, T = std::stoi(argv[3]), R = 16;
    if ((T != 17 && T != 128) || (d != 3584 && m != 3584)) return 4;
    if (auto reason = check_record(rec.data(), rec.size(), down ? 3584 : 3072, down ? 3072 : 3584, m, d, down)) {
        std::cerr << reason << "\n";
        return 5;
    }
    fold_gain(rec.data());
#ifdef CHECK_RECORD_ONLY
    return 0;
#else
    auto gpu = ggml_backend_cuda_init(0);
    if (!gpu) return 6;
    auto ctx = ggml_init({4*1024*1024, nullptr, true});
    auto w = ggml_new_tensor_3d(ctx, GGML_TYPE_F5T_C32, d, m, R);
    auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, down ? R : 1, T);
    auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, R, T);
    auto y = ggml_mul_mat_id(ctx, w, x, ids);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx,gpu);
    if (!buf || rec.size() > w->nb[2]) return 7;
    ggml_backend_buffer_clear(buf,0);
    for (int r=0;r<R;r++) ggml_backend_tensor_set(w,rec.data(),r*w->nb[2],rec.size());
    std::vector<float> input(ggml_nelements(x)), output(ggml_nelements(y));
    for (size_t i=0;i<input.size();i++) input[i]=float(int((i*37)%1009)-504)/512;
    std::vector<int32_t> routes(T*R);
    for (int i=0;i<T*R;i++) routes[i]=(i%7==3) ? -1 : i%11;
    ggml_backend_tensor_set(ids,routes.data(),0,ggml_nbytes(ids));
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    if (ggml_backend_graph_compute(gpu,graph)!=GGML_STATUS_SUCCESS) return 8;
    ggml_backend_tensor_get(y,output.data(),0,ggml_nbytes(y));
    bool any=false;
    for (size_t i=0;i<output.size();i++) {
        if (!std::isfinite(output[i])) return 9;
        any |= output[i]!=0;
    }
    if (!any) return 10;
    std::cout.write((char *)output.data(),ggml_nbytes(y));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
    return std::cout.good()?0:11;
#endif
}
