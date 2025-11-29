#!/bin/bash
export PYTHONPATH=$PYTHONPATH:$(pwd)

msg=${1:-""}

python -u main.py \
        --cfg configs/unet.yaml \
        --mode train \
        --msg "${msg}"
