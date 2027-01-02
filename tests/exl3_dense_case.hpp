#pragma once

#include "basalt/kernels/exl3_dense.hpp"

struct DenseNano {
    bool exl3_dense = true;
    int n_embd = 3072, n_ff = 12288, n_vocab = 262144, n_expert = 512, n_used = 10;
    int n_head = 16, head_dim = 256, n_latent = 768, n_ff_exp = 4096;
    float clamp = 16.f;
    struct { int heads = 24, n = 3; } gdp;
};
