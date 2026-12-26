#!/bin/bash
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; .venv/Scripts/python.exe -u $(cat work-rs-data2/shipsdf/test_t0.cmd) > work-rs-data2/shipsdf/test_t0.out 2>&1; tail -n 1 work-rs-data2/shipsdf/test_t0.out | cut -c1-300
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 .venv/Scripts/python.exe analysis/ship_ray_check.py run35=work-rs-data2/shipsdf/run35 t0=work-rs-data2/shipsdf/test_t0 > work-rs-data2/shipsdf/test_t0.check.txt 2>&1 &
sleep 1
