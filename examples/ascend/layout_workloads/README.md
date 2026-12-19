# Ascend SIMT UB layout workload runner

This runner compares four compiler configurations on the same input IR:

| Mode | UB ownership | UB padding |
| --- | --- | --- |
| baseline | off | off |
| ownership | on | off |
| padding | off | on |
| auto | on | on |

The workloads extract stages from existing kernels; they are not benchmarks of
the original end-to-end operators. Run them on an Ascend NPU with a compatible
CANN, PyTorch, torch_npu, and a TileLang build from this branch.
Benchmarking with `--bench` also requires a working CANN `msprof` installation.

For example, check correctness and measure the FP32 GEMM scaling stage:

```bash
python examples/ascend/layout_workloads/run_workloads.py \
  --case gemm_scale --rows 32 --columns 128 --threads 32 --blocks 32 \
  --mode all --bench --rounds 5 --output tmp/gemm-scale-four-modes
```

Use `--case vecadd` for the vector-add stage or `--help` for all cases and
options. Omit `--bench` to perform correctness checks without timing. Each
mode runs in a separate process with the same seeded inputs. Results include
`summary.md`, `summary.csv`, per-mode JSON, and generated TIR and C++ files.
Check each mode's status and correctness before comparing latency.

The modeled UB costs and IR allocation sizes in the reports do not measure
whole-kernel device time. Use the measured latency for performance comparisons.
