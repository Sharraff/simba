CC = gcc
ARCH := $(shell uname -m)
BUILD := build

BASE_CFLAGS := -Wall -Wextra -std=c11 -g -Iruntime -Idispatch -Ioperators -Ikernels

.PHONY: test_tensor clean

OBJS := \
	$(BUILD)/tensor_runtime.o \
	$(BUILD)/tensor_main.o \
	$(BUILD)/opps.o \
	$(BUILD)/dispatch.o \
	$(BUILD)/graphs.o \
	$(BUILD)/add_fp32.o \
	$(BUILD)/sub_fp32.o \
	$(BUILD)/div_fp32.o \
	$(BUILD)/mul_fp32.o \
	$(BUILD)/unary_fp32.o \
	$(BUILD)/binary_fp16.o \
	$(BUILD)/unary_fp16.o \
	$(BUILD)/binary_bf16.o \
	$(BUILD)/unary_bf16.o \
	$(BUILD)/transpose_2d.o \
	$(BUILD)/matmul_fp32.o \
	$(BUILD)/matmul_fp16.o \
	$(BUILD)/matmul_bf16.o \
	$(BUILD)/matmul_f64.o \
	$(BUILD)/matmul_int.o \
	$(BUILD)/softmax_rows_fp32.o \
	$(BUILD)/layernorm_fp32.o \
	$(BUILD)/layernorm_fp16.o \
	$(BUILD)/layernorm_bf16.o \
	$(BUILD)/attention_fp32.o \
	$(BUILD)/attention_fp16.o \
	$(BUILD)/attention_bf16.o

ifeq ($(ARCH),x86_64)
OBJS += $(BUILD)/binary_fp32_avx2.o $(BUILD)/matmul_fp32_avx2.o
endif

test_tensor: $(OBJS)
	$(CC) $(BASE_CFLAGS) -o $@ $(OBJS) -lm

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/tensor_runtime.o: runtime/tensor_runtime.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/tensor_main.o: runtime/tensor_main.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/opps.o: operators/opps.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/dispatch.o: dispatch/dispatch.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/graphs.o: runtime/graphs.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/add_fp32.o: kernels/fp32/add_fp32.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/sub_fp32.o: kernels/fp32/sub_fp32.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/div_fp32.o: kernels/fp32/div_fp32.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/mul_fp32.o: kernels/fp32/mul_fp32.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/unary_fp32.o: kernels/fp32/unary_fp32.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/binary_fp16.o: kernels/fp16/binary_fp16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/unary_fp16.o: kernels/fp16/unary_fp16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/binary_bf16.o: kernels/bf16/binary_bf16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/unary_bf16.o: kernels/bf16/unary_bf16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/transpose_2d.o: kernels/transpose_2d.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/matmul_fp32.o: kernels/fp32/matmul_fp32.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/matmul_fp16.o: kernels/fp16/matmul_fp16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/matmul_bf16.o: kernels/bf16/matmul_bf16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/matmul_f64.o: kernels/f64/matmul_f64.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/matmul_int.o: kernels/int/matmul_int.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/binary_fp32_avx2.o: kernels/fp32/binary_fp32_avx2.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -mavx2 -mfma -c $< -o $@

$(BUILD)/matmul_fp32_avx2.o: kernels/fp32/matmul_fp32_avx2.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -mavx2 -mfma -c $< -o $@

$(BUILD)/softmax_rows_fp32.o: kernels/fp32/softmax_rows_fp32.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/layernorm_fp32.o: kernels/fp32/layernorm_fp32.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/layernorm_fp16.o: kernels/fp16/layernorm_fp16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/layernorm_bf16.o: kernels/bf16/layernorm_bf16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/attention_fp32.o: kernels/fp32/attention_fp32.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/attention_fp16.o: kernels/fp16/attention_fp16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

$(BUILD)/attention_bf16.o: kernels/bf16/attention_bf16.c | $(BUILD)
	$(CC) $(BASE_CFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD) test_tensor
