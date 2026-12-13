#!/usr/bin/env bash
# usage: egl_for_gpu.sh GPU_INDEX  -> prints "CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID"
# EGL device ids follow render-node order (renderD128 = id 0, ...), which is not the CUDA index order on this host.
# MuJoCo asserts the EGL id is listed in CUDA_VISIBLE_DEVICES, so the card to compute on goes first (torch uses it)
# and the EGL id is appended when it differs.
g=$1
bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$g" | tr 'A-Z' 'a-z')
node=$(readlink "/dev/dri/by-path/pci-0000:${bus#*:}-render") || { echo "$g $g"; exit 0; }
e=$(( ${node##*renderD} - 128 ))
if [ "$e" = "$g" ]; then echo "$g $e"; else echo "$g,$e $e"; fi
