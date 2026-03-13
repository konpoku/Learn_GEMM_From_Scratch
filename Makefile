# ============================================================
# GEMM from Scratch — Makefile
# Target GPU: H100  (sm_90)
# ============================================================

NVCC      := nvcc
CXX_STD   := -std=c++17

# H100 architecture; change to sm_80 (A100), sm_86 (RTX 3090), etc. if needed
ARCH      := -arch=sm_90

# Optimisation and debug flags
NVCC_OPT  := -O3 -lineinfo
NVCC_WARN := -Wno-deprecated-gpu-targets

NVCC_FLAGS := $(CXX_STD) $(ARCH) $(NVCC_OPT) $(NVCC_WARN) -Iinclude

# Libraries
LDFLAGS   := -lcublas

# Sources
SRCS := src/main.cu \
        src/kernels/naive.cu \
        src/kernels/user_kernels.cu

TARGET := benchmark

# ============================================================
# Build targets
# ============================================================

.PHONY: all clean run plot help

all: $(TARGET)

$(TARGET): $(SRCS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@ $(LDFLAGS)

# Run the full benchmark and save results to CSV
run: $(TARGET)
	@mkdir -p results
	./$(TARGET) --output results/benchmark.csv

# Run with a custom size list (example: make run-quick)
run-quick: $(TARGET)
	@mkdir -p results
	./$(TARGET) --sizes 256,512,1024,2048 --warmup 2 --runs 5 \
	            --output results/benchmark_quick.csv

# Debug run on a very small matrix (prints matrix values)
run-debug: $(TARGET)
	@mkdir -p results
	./$(TARGET) --sizes 8 --warmup 1 --runs 1 --debug \
	            --output results/benchmark_debug.csv

# Generate the performance plot
plot: results/benchmark.csv
	python3 scripts/plot.py results/benchmark.csv

# Plot a specific CSV
plot-file:
	python3 scripts/plot.py $(CSV)

clean:
	rm -f $(TARGET) results/*.csv results/*.png

help:
	@echo ""
	@echo "  make              Build the benchmark binary"
	@echo "  make run          Full benchmark sweep, save CSV + plot"
	@echo "  make run-quick    Smaller size list, fewer iterations"
	@echo "  make run-debug    Tiny matrix with matrix printing"
	@echo "  make plot         Plot results/benchmark.csv"
	@echo "  make clean        Remove build artefacts"
	@echo ""
	@echo "  Direct usage:"
	@echo "  ./benchmark --sizes 256,512,1024 --warmup 3 --runs 10"
	@echo "              --output results/my_run.csv [--debug] [--verify 256]"
	@echo ""
