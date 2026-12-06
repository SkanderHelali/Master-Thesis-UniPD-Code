# Makefile for the C filter library
#
# Targets:
#   make            — build shared library + benchmark executable
#   make lib        — build shared library only (for ctypes)
#   make benchmark  — build benchmark executable
#   make clean      — remove build artefacts
#   make test       — run Python validation tests
#
# Cross-platform:
#   make CC=aarch64-linux-gnu-gcc   — cross-compile for ARM64 (Pi)

CC       ?= gcc
CFLAGS   ?= -O2 -Wall -Wextra -std=c99 -fPIC -march=native
LDFLAGS  ?= -lm

SRC_DIR  = src
INC_DIR  = include
BUILD_DIR = build

SRCS     = $(SRC_DIR)/filters.c \
           $(SRC_DIR)/wavelet.c \
           $(SRC_DIR)/butterworth.c \
           $(SRC_DIR)/median.c \
           $(SRC_DIR)/savgol.c \
           $(SRC_DIR)/wiener.c \
           $(SRC_DIR)/utils.c \
           $(SRC_DIR)/mem_tracker.c

OBJS     = $(patsubst $(SRC_DIR)/%.c,$(BUILD_DIR)/%.o,$(SRCS))

LIB_NAME = libfilters.so
LIB_PATH = $(BUILD_DIR)/$(LIB_NAME)

BENCH_SRC = benchmark.c
BENCH_BIN = $(BUILD_DIR)/benchmark

# Default target
.PHONY: all lib benchmark clean test

all: lib benchmark

# Shared library
lib: $(LIB_PATH)

$(LIB_PATH): $(OBJS) | $(BUILD_DIR)
	$(CC) -shared -o $@ $(OBJS) $(LDFLAGS)
	@echo "✓ Built $(LIB_PATH)"

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -I$(INC_DIR) -I$(SRC_DIR) -c $< -o $@

# Benchmark executable
benchmark: $(BENCH_BIN)

$(BENCH_BIN): $(BENCH_SRC) $(OBJS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -I$(INC_DIR) -I$(SRC_DIR) -o $@ $(BENCH_SRC) $(OBJS) $(LDFLAGS)
	@echo "✓ Built $(BENCH_BIN)"

# Build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Test
test: lib
	python3 test_validation.py

# Clean
clean:
	rm -rf $(BUILD_DIR)
	@echo "✓ Cleaned"
