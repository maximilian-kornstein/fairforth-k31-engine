// Use the upstream loader to check the split directories and expected tensor shapes.
#include "llama.h"

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    auto p = llama_model_default_params();
    p.no_alloc = true;
    p.load_mode = LLAMA_LOAD_MODE_NONE;
    p.lazy_mode = LLAMA_LAZY_MODE_OFF;
    p.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], p);
    if (model) llama_model_free(model);
    llama_backend_free();
    return model ? 0 : 1;
}
