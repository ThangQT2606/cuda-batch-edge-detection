# CUDA Batch Edge Detector Makefile (CUDA 11.x / 12.x)
# Override CUDA location if needed: make CUDA_PATH=/opt/cuda

CUDA_PATH ?= /usr/local/cuda
NVCC      ?= $(CUDA_PATH)/bin/nvcc
CXX       ?= g++

SRC_DIR   = src
INC_DIR   = include
BIN_DIR   = bin
BUILD_DIR = build
LIB_DIR   = lib
DATA_DIR  = data

TARGET = $(BIN_DIR)/batchEdgeDetector
OBJS   = $(BUILD_DIR)/batch_edge_detector.o \
         $(BUILD_DIR)/sobel.o \
         $(BUILD_DIR)/image_io.o

INCLUDES  = -I$(INC_DIR) -I$(LIB_DIR) -I$(CUDA_PATH)/include
NVCCFLAGS = -O2 -std=c++14 $(INCLUDES) -Wno-deprecated-gpu-targets
CXXFLAGS  = -O2 -std=c++14 $(INCLUDES)
LDFLAGS   = -L$(CUDA_PATH)/lib64 -lcudart -lnppc -lnppisu -lnppicc -lnppif

all: $(TARGET)

$(TARGET): $(OBJS)
	mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $(OBJS) -o $@ $(LDFLAGS)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu $(wildcard $(INC_DIR)/*.h)
	mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp $(wildcard $(INC_DIR)/*.h)
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET) --input $(DATA_DIR)/input --output $(DATA_DIR)/output --verify

CPPLINT_FILTER = -legal/copyright,-build/header_guard,-build/include_subdir,-build/c++11,-runtime/int

lint:
	cpplint --filter=$(CPPLINT_FILTER) --extensions=cu,cpp,h --recursive $(SRC_DIR) $(INC_DIR)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

help:
	@echo "Available make commands:"
	@echo "  make        - Build the project."
	@echo "  make run    - Build and run on data/input with CPU verification."
	@echo "  make lint   - Check Google C++ style with cpplint (pip install cpplint)."
	@echo "  make clean  - Clean up the build files."
	@echo "  make help   - Display this help message."

.PHONY: all run lint clean help
