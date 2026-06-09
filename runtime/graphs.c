#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../kernels/kernels.h"

#include "tensor_runtime.h"
#include "../dispatch/dispatch.h"

/*

*/

void *arena_alloc(
    struct tensor_allocator *arena,
    size_t size
)
{
    if (!arena)
        return NULL;

    if (arena->offset + size > arena->mem_size)
        return NULL;

    char *base = (char *)arena->mem_buffer;

    void *ptr = base + arena->offset;

    arena->offset += size;

    return ptr;
}

void arena_reset(struct tensor_allocator *arena)
{
    if (!arena)
        return;

    arena->offset = 0;
}

/*
- Memory Planning

Since the entire graph is known beforehand,
we can compute total memory requirements.
*/

size_t graph_plan_memory(struct graph *g)
{
    if (!g)
        return 0;

    size_t total = 0;

    for (int i = 0; i < g->num_nodes; i++) {

        struct base_tensor *t = g->nodes[i].output;

        if (!t)
            continue;

        /*
         * Skip views.
         * Views reuse memory.
         */
        if (t->view_src)
            continue;

        total += t->num_of_bytes;
    }

    return total;
}

int graph_alloc_arena(
    struct context *ctx,
    size_t arena_size
)
{
    if (!ctx)
        return -1;

    ctx->arena.mem_buffer = malloc(arena_size);

    if (!ctx->arena.mem_buffer)
        return -1;

    ctx->arena.mem_size = arena_size;
    ctx->arena.offset = 0;

    return 0;
}

void graph_free_arena(struct context *ctx)
{
    if (!ctx)
        return;

    free(ctx->arena.mem_buffer);

    ctx->arena.mem_buffer = NULL;
    ctx->arena.mem_size = 0;
    ctx->arena.offset = 0;
}

/*
Graph Traversal (DFS)

Performs recursive traversal.
Dependencies are visited before consumers.

This naturally produces topological ordering.
*/

void graph_visit_tensor(
    struct graph *g,
    struct base_tensor *t
)
{
    if (!g || !t)
        return;

    /* Already processed */
    if (t->visited)
        return;

    t->visited = 1;

    /*
     * Visit all dependencies first.
     */
    int num_src = 0;
    for (int i = 0; i < MAX_SRC && t->src[i]; i++) {
        graph_visit_tensor(g, t->src[i]);
        num_src++;
    }

    /*
     * Add current tensor after dependencies.
     * This creates topological order.
     */
    struct graph_node *node = &g->nodes[g->num_nodes++];
    node->op = t->op;
    node->output = t;
    node->num_inputs = 0;
    for (int i = 0; i < num_src; i++) {
        node->inputs[i] = t->src[i];
        node->num_inputs++;
    }
}

/*

Builds a static DAG from a final output tensor.
*/

struct graph *graph_build(
    struct context *ctx,
    struct base_tensor *output
)
{
    (void)ctx;

    if (!output)
        return NULL;

    struct graph *g = calloc(1, sizeof(struct graph));

    if (!g)
        return NULL;

    graph_visit_tensor(g, output);

    return g;
}

/*

*/

void graph_print(struct graph *g)
{
    if (!g)
        return;

    printf("\n==== Graph Execution Order ====\n");

    for (int i = 0; i < g->num_nodes; i++) {

        struct base_tensor *t = g->nodes[i].output;

        printf(
            "[%d] op=%d tensor=%s elements=%lld\n",
            i,
            t->op,
            t->name,
            (long long)t->num_of_elem
        );
    }

    printf("===============================\n\n");
}


/*
- Dispatch Execution
Selects correct kernel based on:
- operation
- datatype
*/

void execute_node(struct graph_node *node)
{
    if (!node)
        return;

    struct base_tensor *t = node->output;

    if (!t)
        return;

    /*
     * Input tensors have no operation.
     */
    if (node->num_inputs == 0)
        return;

    if (t->op == OPP_VIEW || t->op == OPP_RESHAPE)
        return;

    if (node->num_inputs == 1) {
        if ((int)t->dtype < 0 || (int)t->dtype >= DISPATCH_UNARY_SLOTS)
            return;
        struct unary_dispatch_table *tab = dispatch_unary_tables[t->dtype];
        if (!tab)
            return;
        unary_kernel_fn fn = NULL;
        switch (t->op) {
        case OPP_SIGMOID: fn = tab->sigmoid; break;
        case OPP_GELU: fn = tab->gelu; break;
        default: break;
        }
        if (fn)
            fn(t->data, node->inputs[0]->data, t->num_of_elem);
        return;
    }

    if (node->num_inputs == 2 && t->op == OPP_MATMUL) {
        if ((int)t->dtype < 0 || (int)t->dtype >= DISPATCH_MATMUL_SLOTS)
            return;

        matmul_kernel_fn fn = dispatch_matmul_kernels[t->dtype];
        if (!fn || !node->inputs[0]->shape || !node->inputs[1]->shape)
            return;

        int64_t m = node->inputs[0]->shape[0];
        int64_t k = node->inputs[0]->shape[1];
        int64_t n = node->inputs[1]->shape[1];

        fn(
            t->data,
            node->inputs[0]->data,
            node->inputs[1]->data,
            m,
            n,
            k
        );
        return;
    }

    if (node->num_inputs == 2) {
        if ((int)t->dtype < 0 || (int)t->dtype >= DISPATCH_BINARY_SLOTS)
            return;
        struct binary_dispatch_table *table = dispatch_binary_tables[t->dtype];
        if (!table)
            return;

        binary_kernel_fn fn = NULL;
        switch (t->op) {
        case OPP_ADD: fn = table->add; break;
        case OPP_SUB: fn = table->sub; break;
        case OPP_MUL: fn = table->mul; break;
        case OPP_DIV: fn = table->div; break;
        default: break;
        }
        if (fn)
            fn(
                t->data,
                node->inputs[0]->data,
                node->inputs[1]->data,
                t->num_of_elem
            );
        return;
    }

    if (node->num_inputs == 3 && t->op == OPP_LAYERNORM) {
        if ((int)t->dtype < 0 || (int)t->dtype >= DISPATCH_LAYERNORM_SLOTS)
            return;

        layernorm_kernel_fn fn = dispatch_layernorm_kernels[t->dtype];
        if (!fn || !node->inputs[0]->shape)
            return;

        int64_t norm_len = node->inputs[0]->shape[node->inputs[0]->num_dims - 1];
        int64_t outer = node->inputs[0]->num_of_elem / norm_len;
        float eps = t->op_param0 > 0.f ? t->op_param0 : 1e-5f;

        fn(
            t->data,
            node->inputs[0]->data,
            node->inputs[1]->data,
            node->inputs[2]->data,
            outer,
            norm_len,
            eps
        );
        return;
    }

    if (node->num_inputs == 4 && t->op == OPP_ATTENTION) {
        if ((int)t->dtype < 0 || (int)t->dtype >= DISPATCH_ATTENTION_SLOTS)
            return;

        attention_kernel_fn fn = dispatch_attention_kernels[t->dtype];
        if (!fn || !node->inputs[0]->shape || !node->inputs[2]->shape ||
            !node->inputs[3]->shape)
            return;

        int64_t seq = node->inputs[0]->shape[0];
        int64_t d_k = node->inputs[0]->shape[1];
        int64_t d_v = node->inputs[2]->shape[1];
        int64_t d_out = node->inputs[3]->shape[1];
        int causal = t->op_flags & 1;
        float scale = t->op_param0;

        void *workspace = NULL;
        if (t->dtype == TYPE_FP32) {
            size_t ws = attention_fp32_workspace_bytes(seq, d_v);
            workspace = malloc(ws);
            if (!workspace)
                return;
        }

        fn(
            t->data,
            node->inputs[0]->data,
            node->inputs[1]->data,
            node->inputs[2]->data,
            node->inputs[3]->data,
            seq,
            d_k,
            d_v,
            d_out,
            causal,
            scale,
            workspace
        );
        free(workspace);
        return;
    }
}

/*
- Graph Execution


Executes nodes in topological order.

Memory reuse strategy:

- Each tensor tracks reference count.
- Once no downstream nodes need a tensor,
  its memory can be reused.
*/

void graph_compute(
    struct context *ctx,
    struct graph *g
)
{
    if (!ctx || !g)
        return;

    /*
     * Compute total arena size.
     */
    size_t arena_size = graph_plan_memory(g);

    if (graph_alloc_arena(ctx, arena_size) != 0) {
        fprintf(stderr, "Failed to allocate graph arena\n");
        return;
    }

    /*
     * Allocate tensor buffers from arena.
     */
    for (int i = 0; i < g->num_nodes; i++) {

        struct base_tensor *t = g->nodes[i].output;

        if (!t)
            continue;

        if (t->view_src)
            continue;

        if (!t->data) {
            t->data = arena_alloc(
                &ctx->arena,
                t->num_of_bytes
            );
        }
    }

    /*
     * Execute graph.
     */
    for (int i = 0; i < g->num_nodes; i++) {

        execute_node(&g->nodes[i]);

        struct base_tensor *t = g->nodes[i].output;

        /*
         * Decrement references.
         * If no users remain, memory can later be reused.
         */
        for (int j = 0; j < g->nodes[i].num_inputs; j++) {

            struct base_tensor *src = g->nodes[i].inputs[j];

            src->ref_count--;

            //if (src->ref_count <= 0) {
                /*
                 * Future optimization:
                 * return memory block to free-list.
                 */
            //}
        }
    }

    graph_free_arena(ctx);
}