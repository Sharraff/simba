#include "gpt2.h"
#include "gpt2_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../kernels/kernels.h"
#include "../operators/opps.h"

struct gpt2_config gpt2_config_small(void)
{
    struct gpt2_config c;

    c.vocab_size = GPT2_VOCAB_SIZE;
    c.n_ctx = GPT2_N_CTX;
    c.n_embd = GPT2_N_EMBD;
    c.n_layer = GPT2_N_LAYER;
    c.n_head = GPT2_N_HEAD;
    c.ln_eps = 1e-5f;
    return c;
}

static size_t gpt2_scratch_bytes(int seq, int n_embd)
{
    size_t row = (size_t)seq * (size_t)n_embd;
    return row * 13u * sizeof(float);
}

int gpt2_model_init(struct gpt2_model *m, const struct gpt2_config *cfg)
{
    if (!m || !cfg)
        return -1;

    memset(m, 0, sizeof(*m));
    m->config = *cfg;
    m->weights.layers = calloc((size_t)cfg->n_layer, sizeof(struct gpt2_layer_weights));
    if (!m->weights.layers)
        return -1;

    m->scratch_bytes = gpt2_scratch_bytes(cfg->n_ctx, cfg->n_embd);
    m->scratch = malloc(m->scratch_bytes);
    if (!m->scratch) {
        gpt2_model_free(m);
        return -1;
    }

    return 0;
}

void gpt2_model_free(struct gpt2_model *m)
{
    if (!m)
        return;

    free(m->weights.wte);
    free(m->weights.wpe);
    free(m->weights.ln_f_w);
    free(m->weights.ln_f_b);
    free(m->weights.layers);

    if (m->graph)
        free(m->graph);

    free(m->scratch);
    memset(m, 0, sizeof(*m));
}

static void gpt2_embeddings(
    float *out,
    const struct gpt2_model *m,
    const int32_t *ids,
    int seq,
    int pos0
)
{
    int C = m->config.n_embd;
    int V = m->config.vocab_size;

    embedding_lookup_fp32_kernel(out, ids, seq, m->weights.wte, V, C);

    for (int t = 0; t < seq; t++) {
        int pos = pos0 + t;
        const float *pe = m->weights.wpe + (size_t)pos * (size_t)C;
        float *row = out + (size_t)t * (size_t)C;

        for (int d = 0; d < C; d++)
            row[d] += pe[d];
    }
}

int gpt2_forward(
    struct gpt2_model *m,
    struct kv_cache *cache,
    const int32_t *token_ids,
    int n_tokens,
    float *logits_out
)
{
    if (!m || !cache || !token_ids || n_tokens <= 0 || !logits_out)
        return -1;
    if (!m->weights.wte || !m->weights.wpe)
        return -1;

    int C = m->config.n_embd;
    int pos = cache->len;
    if (pos + n_tokens > m->config.n_ctx)
        return -1;

    size_t row = (size_t)n_tokens * (size_t)C;
    size_t stride = row;

    float *act_a = m->scratch;
    float *act_b = m->scratch + row;
    float *block_bufs = m->scratch + 2 * row;
    float *ln_out = m->scratch + 12 * row;

    gpt2_embeddings(act_a, m, token_ids, n_tokens, pos);

    float *cur = act_a;
    float *nxt = act_b;

    for (int l = 0; l < m->config.n_layer; l++) {
        gpt2_block_forward(
            nxt,
            cur,
            &m->weights.layers[l],
            cache,
            l,
            pos,
            n_tokens,
            &m->config,
            block_bufs,
            stride
        );
        float *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    const float *final_h = cur;

    layernorm_fp32_kernel(
        ln_out,
        final_h,
        m->weights.ln_f_w,
        m->weights.ln_f_b,
        n_tokens,
        C,
        m->config.ln_eps
    );

    const float *last = ln_out + ((size_t)n_tokens - 1u) * (size_t)C;
    int V = m->config.vocab_size;

    for (int v = 0; v < V; v++) {
        float sum = 0.f;
        const float *wrow = m->weights.wte + (size_t)v * (size_t)C;

        for (int d = 0; d < C; d++)
            sum += last[d] * wrow[d];

        logits_out[v] = sum;
    }

    return 0;
}

int gpt2_build_graph(
    struct gpt2_model *m,
    const int32_t *token_ids,
    int n_tokens
)
{
    if (!m || !token_ids || n_tokens <= 0 || !m->weights.wte)
        return -1;

    if (m->graph_built && m->graph)
        return 0;

    struct context *ctx = &m->ctx;
    int C = m->config.n_embd;
    int V = m->config.vocab_size;

    int64_t sh_ids[1] = { n_tokens };
    int64_t sh_h[2] = { n_tokens, C };
    int64_t sh_v[2] = { V, C };
    int64_t sh_p[2] = { m->config.n_ctx, C };
    int64_t dim_c[1] = { C };

    struct base_tensor *ids = create_tensor(ctx, TYPE_I32, sh_ids, 1);
    if (!ids)
        return -1;
    memcpy(ids->data, token_ids, (size_t)n_tokens * sizeof(int32_t));

    struct base_tensor *wte = tensor_wrap_buffer(m->weights.wte, TYPE_FP32, sh_v, 2);
    struct base_tensor *wpe = tensor_wrap_buffer(m->weights.wpe, TYPE_FP32, sh_p, 2);
    struct base_tensor *tok = create_tensor(ctx, TYPE_FP32, sh_h, 2);
    struct base_tensor *pos = create_tensor(ctx, TYPE_FP32, sh_h, 2);

    embedding_lookup_fp32_kernel(
        tok->data,
        (const int32_t *)ids->data,
        n_tokens,
        wte->data,
        V,
        C
    );

    for (int t = 0; t < n_tokens; t++) {
        const float *pe = (const float *)wpe->data + (size_t)t * (size_t)C;
        memcpy((float *)pos->data + (size_t)t * (size_t)C, pe, (size_t)C * sizeof(float));
    }

    struct base_tensor *x = tensor_add(ctx, tok, pos);

    for (int l = 0; l < m->config.n_layer; l++)
        x = gpt2_block_graph(ctx, x, &m->weights.layers[l], &m->config, l);

    struct base_tensor *lnfw = tensor_wrap_buffer(m->weights.ln_f_w, TYPE_FP32, dim_c, 1);
    struct base_tensor *lnfb = tensor_wrap_buffer(m->weights.ln_f_b, TYPE_FP32, dim_c, 1);
    struct base_tensor *xn = tensor_layernorm(ctx, x, lnfw, lnfb, m->config.ln_eps);

    int64_t sh_logits[2] = { n_tokens, V };
    struct base_tensor *logits = create_tensor(ctx, TYPE_FP32, sh_logits, 2);
    lm_head_fp32_kernel(
        logits->data,
        xn->data,
        wte->data,
        n_tokens,
        C,
        V
    );

    m->graph = graph_build(ctx, logits);
    m->graph_logits = logits;
    m->graph_built = 1;
    return m->graph ? 0 : -1;
}

int gpt2_run_graph(struct gpt2_model *m)
{
    if (!m || !m->graph_built || !m->graph)
        return -1;

    graph_compute(&m->ctx, m->graph);
    return 0;
}
