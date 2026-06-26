CARGO_TARGET_DIR ?= /tmp/cellpose-rs-target

.PHONY: all check test verify loc

all: check

check:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo check --offline --all-targets

test:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline --lib
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline -p cellpose-cli

verify:
	cargo fmt --check
	git diff --check
	$(MAKE) check
	$(MAKE) test
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline --test integration_demo_images
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --offline --test integration_inference --no-run

loc:
	find src tests cellpose-cli -name '*.rs' | xargs wc -l
