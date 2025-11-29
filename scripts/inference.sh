#!/bin/bash
export PYTHONPATH=$PYTHONPATH:$(pwd)

msg=${1:-""}

python -u main.py \
        --cfg configs/transformer.yaml \
        --mode inference \
        --msg "${msg}"
