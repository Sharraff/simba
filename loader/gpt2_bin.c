#include "gpt2_bin.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

size_t gpt2_weight_bytes(const struct gpt2_config *cfg)
{
    if (!cfg)
        return 0;

    int V = cfg->vocab_size;
    int T = cfg->n_ctx;
    int C = cfg->n_embd;
    int L = cfg->n_layer;

    size_t n = 0;
    n += (size_t)V * (size_t)C;
    n += (size_t)T * (size_t)C;
    n += 2u * (size_t)C;

    size_t per_layer =
        2u * (size_t)C +
        (size_t)C * (3u * (size_t)C) + (3u * (size_t)C) +
        (size_t)C * (size_t)C + (size_t)C +
        2u * (size_t)C +
        (size_t)C * (4u * (size_t)C) + (4u * (size_t)C) +
        (4u * (size_t)C) * (size_t)C + (size_t)C;

    n += per_layer * (size_t)L;
    return n * sizeof(float);
}

static float *read_floats(FILE *f, size_t count, float *dst)
{
    if (fread(dst, sizeof(float), count, f) != count)
        return NULL;
    return dst;
}

int gpt2_load_weights_bin(struct gpt2_model *m, const char *path)
{
    if (!m || !path)
        return -1;

    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;

    gpt2_bin_header hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1) {
        fclose(f);
        return -1;
    }

    if (hdr.magic != GPT2_BIN_MAGIC || hdr.version != GPT2_BIN_VERSION) {
        fclose(f);
        return -1;
    }

    struct gpt2_config cfg = {
        .vocab_size = hdr.vocab_size,
        .n_ctx = hdr.n_ctx,
        .n_embd = hdr.n_embd,
        .n_layer = hdr.n_layer,
        .n_head = hdr.n_head,
        .ln_eps = 1e-5f,
    };

    if (m->weights.wte) {
        free(m->weights.wte);
        m->weights.wte = NULL;
    }

    if (!m->weights.layers) {
        if (gpt2_model_init(m, &cfg) != 0) {
            fclose(f);
            return -1;
        }
    } else {
        m->config = cfg;
    }

    size_t total_floats = gpt2_weight_bytes(&cfg) / sizeof(float);
    float *blob = malloc(gpt2_weight_bytes(&cfg));
    if (!blob) {
        fclose(f);
        return -1;
    }

    if (read_floats(f, total_floats, blob) == NULL) {
        free(blob);
        fclose(f);
        return -1;
    }
    fclose(f);

    int V = cfg.vocab_size;
    int T = cfg.n_ctx;
    int C = cfg.n_embd;
    int L = cfg.n_layer;
    size_t off = 0;

    m->weights.wte = blob + off;
    off += (size_t)V * (size_t)C;
    m->weights.wpe = blob + off;
    off += (size_t)T * (size_t)C;
    m->weights.ln_f_w = blob + off;
    off += (size_t)C;
    m->weights.ln_f_b = blob + off;
    off += (size_t)C;

    for (int i = 0; i < L; i++) {
        struct gpt2_layer_weights *lw = &m->weights.layers[i];

        lw->ln1_w = blob + off;
        off += (size_t)C;
        lw->ln1_b = blob + off;
        off += (size_t)C;
        lw->attn_w = blob + off;
        off += (size_t)C * (3u * (size_t)C);
        lw->attn_b = blob + off;
        off += 3u * (size_t)C;
        lw->attn_proj_w = blob + off;
        off += (size_t)C * (size_t)C;
        lw->attn_proj_b = blob + off;
        off += (size_t)C;
        lw->ln2_w = blob + off;
        off += (size_t)C;
        lw->ln2_b = blob + off;
        off += (size_t)C;
        lw->mlp_fc_w = blob + off;
        off += (size_t)C * (4u * (size_t)C);
        lw->mlp_fc_b = blob + off;
        off += 4u * (size_t)C;
        lw->mlp_proj_w = blob + off;
        off += (4u * (size_t)C) * (size_t)C;
        lw->mlp_proj_b = blob + off;
        off += (size_t)C;
    }

    m->weights.nbytes = gpt2_weight_bytes(&cfg);
    return 0;
}
