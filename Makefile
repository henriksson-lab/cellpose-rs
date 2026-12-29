CARGO_TARGET_DIR ?= /tmp/cellpose-rs-target
CUDA_TARGET_DIR ?= $(CURDIR)/target/cuda13
BENCH_IMAGE ?= demodata/demo_images/img08.png
BENCH_DIR ?=
BENCH_IMAGE_LIST ?=
BENCH_OUT ?= benchmark-results
BENCH_WARMUP ?= 1
BENCH_RUNS ?= 3
BENCH_DIAMETER ?= 30
BENCH_MODEL ?= cpsam_v2
BENCH_DEVICE ?= cuda
BENCH_RUST_BACKEND ?= candle
BENCH_RUST_FEATURES ?= cuda
BENCH_MATRIX_MODELS ?= cpsam_v2,cpdino,cpdino-vitb,cpsam
BENCH_MATRIX_DEVICES ?= cpu,cuda
BENCH_MATRIX_MARKDOWN ?= $(BENCH_OUT)/matrix/README-benchmark.md
BENCH_MATRIX_EXTRA_ARGS ?=
BENCH_MATRIX_TIMEOUT ?= 1800
BENCH_PYTHON ?= python3
BENCH_RUST_EXTRA_ARGS ?=
BENCH_PYTHON_EXTRA_ARGS ?=
BENCH_MASK_OUT_DIR ?=
BENCH_RUST_JSON ?= $(BENCH_OUT)/rust-candle-img00.json
BENCH_PYTHON_JSON ?= $(BENCH_OUT)/python-pytorch-img00.json
BENCH_DEMO5_LIST ?= demodata/demo5_images.txt
BENCH_DEMO5_RUST_JSON ?= $(BENCH_OUT)/rust-candle-demo5-mask-parity.json
BENCH_DEMO5_PYTHON_JSON ?= $(BENCH_OUT)/python-pytorch-demo5-mask-parity.json
BENCH_DEMO5_RUST_MASK_DIR ?= $(BENCH_OUT)/masks/rust-demo5
BENCH_DEMO5_PYTHON_MASK_DIR ?= $(BENCH_OUT)/masks/python-demo5
BENCH_MAX_SPEED_RATIO ?= 2.0
BENCH_MAX_RSS_RATIO ?= 1.25
BENCH_MIN_FOREGROUND_IOU ?=
BENCH_MIN_MEAN_BEST_IOU ?=
CUDA_ROOT ?= /usr/local/cuda-13.4
# cudarc has no 13.4 bindings yet; its 13.0 bindings work with any 13.x toolkit
CUDARC_CUDA_VERSION ?= 13000
export CUDARC_CUDA_VERSION
CUDA_COMPUTE_CAP ?= 75

BENCH_INPUT_ARG = --image-path $(BENCH_IMAGE)
ifneq ($(strip $(BENCH_DIR)),)
BENCH_INPUT_ARG = --dir $(BENCH_DIR)
endif
ifneq ($(strip $(BENCH_IMAGE_LIST)),)
BENCH_INPUT_ARG = --image-list $(BENCH_IMAGE_LIST)
endif
BENCH_MASK_ARG =
ifneq ($(strip $(BENCH_MASK_OUT_DIR)),)
BENCH_MASK_ARG = --mask-output-dir $(BENCH_MASK_OUT_DIR)
endif
BENCH_COMPARE_MASK_ARGS =
ifneq ($(strip $(BENCH_MIN_FOREGROUND_IOU)),)
BENCH_COMPARE_MASK_ARGS += --min-foreground-iou $(BENCH_MIN_FOREGROUND_IOU)
endif
ifneq ($(strip $(BENCH_MIN_MEAN_BEST_IOU)),)
BENCH_COMPARE_MASK_ARGS += --min-mean-best-iou $(BENCH_MIN_MEAN_BEST_IOU)
endif
BENCH_RUST_FEATURE_ARG =
ifneq ($(strip $(BENCH_RUST_FEATURES)),)
BENCH_RUST_FEATURE_ARG = --features $(BENCH_RUST_FEATURES)
endif

.PHONY: all check test test-cuda-inference verify bench-inference-rust bench-inference-python bench-inference-rust-cpu bench-inference-python-cpu bench-inference-matrix check-inference-matrix compare-inference-benchmarks bench-inference-demo5-mask-parity profile-inference-rust-nsys probe-candle-batching loc

all: check

check:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo check --offline --all-targets

test:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline --lib
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline -p cellpose-cli

test-cuda-inference:
	CELLPOSE_RS_CUDA_TESTS=1 CUDA_ROOT=$(CUDA_ROOT) CUDA_COMPUTE_CAP=$(CUDA_COMPUTE_CAP) LD_LIBRARY_PATH=$(CUDA_ROOT)/lib64:$${LD_LIBRARY_PATH:-} PATH=$(CUDA_ROOT)/bin:$$PATH CARGO_TARGET_DIR=$(CUDA_TARGET_DIR) \
		cargo test --features cuda --test integration_cuda -- --nocapture

verify:
	git diff --check
	$(MAKE) check
	$(MAKE) test
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline --test integration_demo_images
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline --test integration_inference --no-run

bench-inference-rust:
	CUDA_ROOT=$(CUDA_ROOT) CUDA_COMPUTE_CAP=$(CUDA_COMPUTE_CAP) LD_LIBRARY_PATH=$(CUDA_ROOT)/lib64:$${LD_LIBRARY_PATH:-} PATH=$(CUDA_ROOT)/bin:$$PATH CARGO_TARGET_DIR=$(CUDA_TARGET_DIR) \
		cargo run --release $(BENCH_RUST_FEATURE_ARG) --example inference_benchmark -- \
		$(BENCH_INPUT_ARG) --pretrained-model $(BENCH_MODEL) --backend $(BENCH_RUST_BACKEND) --device $(BENCH_DEVICE) --diameter $(BENCH_DIAMETER) \
		--warmup $(BENCH_WARMUP) --runs $(BENCH_RUNS) \
		$(BENCH_RUST_EXTRA_ARGS) \
		$(BENCH_MASK_ARG) \
		--output $(BENCH_RUST_JSON)

bench-inference-python:
	$(BENCH_PYTHON) tools/bench_inference.py \
		$(BENCH_INPUT_ARG) --pretrained-model $(BENCH_MODEL) --device $(BENCH_DEVICE) --diameter $(BENCH_DIAMETER) \
		--warmup $(BENCH_WARMUP) --runs $(BENCH_RUNS) \
		$(BENCH_PYTHON_EXTRA_ARGS) \
		$(BENCH_MASK_ARG) \
		--output $(BENCH_PYTHON_JSON)

bench-inference-rust-cpu:
	$(MAKE) bench-inference-rust BENCH_DEVICE=cpu BENCH_RUST_FEATURES= BENCH_RUST_BACKEND=candle

bench-inference-python-cpu:
	$(MAKE) bench-inference-python BENCH_DEVICE=cpu

bench-inference-matrix:
	python3 tools/benchmark_matrix.py \
		$(BENCH_INPUT_ARG) \
		--models $(BENCH_MATRIX_MODELS) \
		--devices $(BENCH_MATRIX_DEVICES) \
		--diameter $(BENCH_DIAMETER) \
		--warmup $(BENCH_WARMUP) \
		--runs $(BENCH_RUNS) \
		--out-dir $(BENCH_OUT)/matrix \
		--markdown $(BENCH_MATRIX_MARKDOWN) \
		--python $(BENCH_PYTHON) \
		--timeout $(BENCH_MATRIX_TIMEOUT) \
		--cuda-root $(CUDA_ROOT) \
		--cuda-compute-cap $(CUDA_COMPUTE_CAP) \
		--only-incomplete \
		$(BENCH_MATRIX_EXTRA_ARGS)

check-inference-matrix:
	python3 tools/benchmark_matrix.py \
		--models $(BENCH_MATRIX_MODELS) \
		--devices $(BENCH_MATRIX_DEVICES) \
		--out-dir $(BENCH_OUT)/matrix \
		--markdown $(BENCH_MATRIX_MARKDOWN) \
		--check-complete

compare-inference-benchmarks:
	python3 tools/compare_benchmarks.py \
		--rust $(BENCH_RUST_JSON) \
		--python $(BENCH_PYTHON_JSON) \
		--max-speed-ratio $(BENCH_MAX_SPEED_RATIO) \
		--max-rss-ratio $(BENCH_MAX_RSS_RATIO) \
		$(BENCH_COMPARE_MASK_ARGS)

bench-inference-demo5-mask-parity:
	$(MAKE) bench-inference-rust \
		BENCH_IMAGE_LIST=$(BENCH_DEMO5_LIST) \
		BENCH_WARMUP=1 \
		BENCH_RUNS=1 \
		BENCH_RUST_EXTRA_ARGS=--no-timing \
		BENCH_MASK_OUT_DIR=$(BENCH_DEMO5_RUST_MASK_DIR) \
		BENCH_RUST_JSON=$(BENCH_DEMO5_RUST_JSON)
	$(MAKE) bench-inference-python \
		BENCH_IMAGE_LIST=$(BENCH_DEMO5_LIST) \
		BENCH_WARMUP=1 \
		BENCH_RUNS=1 \
		BENCH_MASK_OUT_DIR=$(BENCH_DEMO5_PYTHON_MASK_DIR) \
		BENCH_PYTHON_JSON=$(BENCH_DEMO5_PYTHON_JSON)
	$(MAKE) compare-inference-benchmarks \
		BENCH_RUST_JSON=$(BENCH_DEMO5_RUST_JSON) \
		BENCH_PYTHON_JSON=$(BENCH_DEMO5_PYTHON_JSON) \
		BENCH_MIN_FOREGROUND_IOU=1.0 \
		BENCH_MIN_MEAN_BEST_IOU=1.0

profile-inference-rust-nsys:
	mkdir -p $(BENCH_OUT)
	CUDA_ROOT=$(CUDA_ROOT) CUDA_COMPUTE_CAP=$(CUDA_COMPUTE_CAP) TMPDIR=$(CURDIR)/$(BENCH_OUT) LD_LIBRARY_PATH=$(CUDA_ROOT)/lib64:$${LD_LIBRARY_PATH:-} PATH=$(CUDA_ROOT)/bin:$$PATH CARGO_TARGET_DIR=$(CUDA_TARGET_DIR) \
		nsys profile --stats=true --force-overwrite=true \
		-o $(BENCH_OUT)/rust-candle-img00-nsys \
		cargo run --release --features cuda --example inference_benchmark -- \
		--image-path $(BENCH_IMAGE) --use-gpu --diameter $(BENCH_DIAMETER) \
		--warmup 0 --runs 1 --flows-only \
		--output $(BENCH_OUT)/rust-candle-img00-profiled.json

probe-candle-batching:
	CUDA_ROOT=$(CUDA_ROOT) CUDA_COMPUTE_CAP=$(CUDA_COMPUTE_CAP) LD_LIBRARY_PATH=$(CUDA_ROOT)/lib64:$${LD_LIBRARY_PATH:-} PATH=$(CUDA_ROOT)/bin:$$PATH CARGO_TARGET_DIR=$(CUDA_TARGET_DIR) \
		cargo run --release --features cuda --example candle_batch_probe -- --use-gpu --batch 2

loc:
	find src tests cellpose-cli -name '*.rs' | xargs wc -l
