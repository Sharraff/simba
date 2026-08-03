#ifndef TENSOR_RUNTIME_H
#define TENSOR_RUNTIME_H

#define MAX_SRC 8
#define MAX_NODES 4096
#define MAX_GRAPH_NODES 4096

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../operators/opps.h"

struct tensor;
struct graph;
struct context;
struct graph_node;

enum base_type {
  TYPE_FP32 = 0,
  TYPE_FP16 = 1,
  TYPE_BF16 = 2,
  TYPE_FP8 = 3,
  TYPE_I8 = 4,
  TYPE_I16 = 5,
  TYPE_I32 = 6,
  TYPE_I64 = 7,
  TYPE_F64 = 8,
};


struct worker_pool;
struct task;


typedef void (*task_fn)(
  void *arg,
  int thread_idx
);

struct task {
  task_fn fn;

  void *arg;
};


struct worker_pool {

  pthread_t *threads;

  int num_threads;

  struct task *queue;

  int queue_size;

  int head;
  int tail;

  pthread_mutex_t mutex;

  pthread_cond_t work_ready;

  pthread_cond_t work_finished;

  int active_tasks;

  int stop;
};

/**
The graph execution engine allocates one large memory block
and sub-allocates tensor buffers from it.
*/

struct tensor_allocator {
  size_t mem_size;
  size_t offset;
  void *mem_buffer;
};

/**
 - Global runtime state or Runtime context.
 * Can later be extended with thread pools, device backends, allocators.
*/

struct context {
  struct tensor_allocator arena;
  struct worker_pool *pool;
};


/**
Each tensor also acts as a graph node.

A tensor knows:
- which operation produced it
- which tensors are its inputs
- its shape
- memory layout
*/
struct base_tensor {
  enum base_type dtype;
  enum base_opps op;

  int64_t num_of_elem;
  size_t num_of_bytes;

  int num_dims; /* rank; shape[i] and stride[i] valid for i in [0, num_dims) */
  int64_t *shape; /* axis lengths (same order as create_tensor dims) */
  int64_t *stride; /* element strides, row-major contiguous; freed with shape */

  struct base_tensor *src[MAX_SRC];

  struct base_tensor *view_src;
  size_t view_offs;

  int visited;
  int ref_count;

  void *data;

  /* Operation-specific metadata for graph replay (attention, layernorm). */
  int op_flags;
  float op_param0;

  char name[64];
};

struct graph_node {
  enum base_opps op;

  struct base_tensor *inputs[MAX_SRC];
  int num_inputs;

  struct base_tensor *output;
};

struct graph {
  struct graph_node nodes[MAX_NODES];
  int num_nodes;
};

/*
 * Recursively builds a graph from an output tensor.
 * Produces topologically ordered nodes.
 */
struct graph *graph_build(struct context *ctx, struct base_tensor *output);

/*
 * Depth-first traversal used internally.
 */
void graph_visit_tensor(struct graph *g, struct base_tensor *t);

/*
 * Prints graph execution order.
 */
void graph_print(struct graph *g);

/*
 * Executes all nodes in topological order.
 */
void graph_compute(struct context *ctx, struct graph *g);

/*
 * Computes arena size required for graph execution.
 */
size_t graph_plan_memory(struct graph *g);

/*
 * Allocates one large arena for graph execution.
 */
int graph_alloc_arena(struct context *ctx, size_t arena_size);

/*
 * Frees execution arena.
 */
void graph_free_arena(struct context *ctx);

void *arena_alloc(struct tensor_allocator *arena, size_t size);

void arena_reset(struct tensor_allocator *arena);

void execute_node(struct graph_node *node);

// static const size_t tensor_size = sizeof(struct base_tensor);
/* dims[i] are axis lengths; num_dims is the tensor rank (any >= 1). */
struct base_tensor *create_tensor(struct context *ctx, enum base_type type,
                                  const int64_t *dims, int num_dims);

/* 2D matrix: shape [rows, cols]. */
struct base_tensor *create_matrix(struct context *ctx, enum base_type type,
                                  int64_t rows, int64_t cols);

/*
 * Shape given as a list of pairs, e.g. { {2,8}, {5,1}, {4,2}, {8,6} }
 * becomes a tensor of rank 2*num_pairs with dimensions in order:
 * 2, 8, 5, 1, 4, 2, 8, 6.
 */
struct base_tensor *create_tensor_from_dim_pairs(struct context *ctx,
                                                 enum base_type type,
                                                 const int64_t (*dim_pairs)[2],
                                                 int num_pairs);

struct base_tensor *create_tensor_1d(struct context *ctx, enum base_type type,
                                     int64_t *dim0);

struct base_tensor *create_tensor_2d(struct context *ctx, enum base_type type,
                                     int64_t *dim0, int64_t *dim1);

struct base_tensor *create_tensor_3d(struct context *ctx, enum base_type type,
                                     int64_t *dim0, int64_t *dim1,
                                     int64_t *dim2);

void *create_buffer(struct context *ctx, size_t num_of_bytes);

void tensor_destroy(struct base_tensor *t);

/*
 * Zero-copy view into src at elem_offset with a new shape.
 * Element count must fit within the source storage.
 */
struct base_tensor *tensor_view(
    struct context *ctx,
    struct base_tensor *src,
    int64_t elem_offset,
    const int64_t *dims,
    int num_dims
);

/*
 * Zero-copy reshape when total elements are unchanged.
 */
struct base_tensor *tensor_reshape(
    struct context *ctx,
    struct base_tensor *a,
    const int64_t *dims,
    int num_dims
);

/*
 * Wrap an existing buffer (e.g. loaded weights). Does not own data.
 */
struct base_tensor *tensor_wrap_buffer(
    void *data,
    enum base_type type,
    const int64_t *dims,
    int num_dims
);

#endif
