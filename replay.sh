#!/bin/bash
set -e
run() { python3 optimize_p44.py --log generation.log --ckpt-dir checkpoints "$@"; }
run --n-seg 64 --seeds 16 --T-start 15.2 --out stages/pulse_n64.json
run --n-seg 128 --warm-start stages/pulse_n64.json --out stages/pulse_n128.json
run --n-seg 256 --warm-start stages/pulse_n128.json --step 0.01 --step-min 0.0005 --out stages/pulse_n256.json
run --n-seg 512 --warm-start stages/pulse_n256.json --step 0.01 --step-min 0.00025 --out submission/pulse.json
