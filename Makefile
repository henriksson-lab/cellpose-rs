CARGO_TARGET_DIR ?= /tmp/cellpose-rs-target
CUDA_TARGET_DIR ?= $(CURDIR)/target/cuda12
BENCH_IMAGE ?= demodata/demo_images/img00.png
BENCH_DIR ?=
BENCH_IMAGE_LIST ?=
BENCH_OUT ?= benchmark-results
BENCH_WARMUP ?= 1
BENCH_RUNS ?= 3
BENCH_DIAMETER ?= 30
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
CUDA_ROOT ?= /usr/local/cuda-12.8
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

.PHONY: all check test test-cuda-inference verify bench-inference-rust bench-inference-python compare-inference-benchmarks bench-inference-demo5-mask-parity profile-inference-rust-nsys probe-candle-batching loc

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
	cargo fmt --check
	git diff --check
	$(MAKE) check
	$(MAKE) test
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline --test integration_demo_images
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline --test integration_inference --no-run

bench-inference-rust:
	CUDA_ROOT=$(CUDA_ROOT) CUDA_COMPUTE_CAP=$(CUDA_COMPUTE_CAP) LD_LIBRARY_PATH=$(CUDA_ROOT)/lib64:$${LD_LIBRARY_PATH:-} PATH=$(CUDA_ROOT)/bin:$$PATH CARGO_TARGET_DIR=$(CUDA_TARGET_DIR) \
		cargo run --release --features cuda --example inference_benchmark -- \
		$(BENCH_INPUT_ARG) --use-gpu --diameter $(BENCH_DIAMETER) \
		--warmup $(BENCH_WARMUP) --runs $(BENCH_RUNS) \
		$(BENCH_RUST_EXTRA_ARGS) \
		$(BENCH_MASK_ARG) \
		--output $(BENCH_RUST_JSON)

bench-inference-python:
	python3 tools/bench_inference.py \
		$(BENCH_INPUT_ARG) --device cuda --diameter $(BENCH_DIAMETER) \
		--warmup $(BENCH_WARMUP) --runs $(BENCH_RUNS) \
		$(BENCH_PYTHON_EXTRA_ARGS) \
		$(BENCH_MASK_ARG) \
		--output $(BENCH_PYTHON_JSON)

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
