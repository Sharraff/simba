#ifndef GPT2_BIN_H
#define GPT2_BIN_H

#include "../models/gpt2.h"

#define GPT2_BIN_MAGIC   0x32425447u /* 'GPT2' little-endian */
#define GPT2_BIN_VERSION 1

/*
 * Binary layout:
 *   gpt2_bin_header
 *   float32 weights in order:
 *     wte [vocab, n_embd]
 *     wpe [n_ctx, n_embd]
 *     ln_f_w [n_embd], ln_f_b [n_embd]
 *     per layer:
 *       ln1_w, ln1_b
 *       attn_w [n_embd, 3*n_embd], attn_b [3*n_embd]
 *       attn_proj_w [n_embd, n_embd], attn_proj_b [n_embd]
 *       ln2_w, ln2_b
 *       mlp_fc_w [n_embd, 4*n_embd], mlp_fc_b [4*n_embd]
 *       mlp_proj_w [4*n_embd, n_embd], mlp_proj_b [n_embd]
 */
typedef struct {
    unsigned int magic;
    unsigned int version;
    int vocab_size;
    int n_ctx;
    int n_embd;
    int n_layer;
    int n_head;
} gpt2_bin_header;

int gpt2_load_weights_bin(struct gpt2_model *m, const char *path);

size_t gpt2_weight_bytes(const struct gpt2_config *cfg);

#endif
