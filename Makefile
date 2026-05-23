SHELL = /bin/bash

image := whisper
revision := debug
fname := "Orwell.m4a"

.PHONY: build run

build:
	docker build -t $(image):$(revision) .

# populate your file instead of Orwell.m4a
run: build
	docker run --rm -it -v $(shell pwd)/data:/app/data -v $(shell pwd)/configs:/app/configs:ro \
	    $(image):$(revision) python src/main.py \
			--audio-file /app/data/$(fname) \
			--config-path /app/configs/whisper_large.json \
			--log-level info
