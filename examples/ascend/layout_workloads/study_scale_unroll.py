"""Compare serial, expanded, load-first and rolling schedules for the gemm_scale SIMT VF."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median

LANES = 32
GROUPS = 128
BLOCKS = 32
VARIANTS = {
    "serial": (1, "unroll"),
    "unroll2": (2, "unroll"),
    "load-first2": (2, "load-first"),
    "unroll4": (4, "unroll"),
    "load-first4": (4, "load-first"),
    "rolling4": (4, "rolling"),
    "rolling-grouped4": (4, "rolling-grouped"),
}
PASS_CONFIGS = {
    "tirx.disable_vectorize": True,
    "tl.ascend_enable_ub_ownership": False,
    "tl.ascend_enable_ub_padding": False,
}


def make_kernel(factor, schedule):
    import tilelang.ascend.language as T

    chunks = GROUPS // factor
    # Pack the logical (row, column) tile as (column, row) on both sides of
    # DMA. Each warp access covers one contiguous column of 32 float32 values.
    @T.prim_func
    def main(
        A: T.Tensor((BLOCKS, GROUPS, LANES), "float32"),
        C: T.Tensor((BLOCKS, GROUPS, LANES), "float32"),
    ):
        with T.Kernel(BLOCKS) as block:
            work = T.alloc_shared((GROUPS, LANES), "float32")
            T.copy(A[block, :, :], work)
            with T.SimtVF(threads=LANES):
                lane = T.get_thread_binding()
                if schedule == "rolling-grouped":
                    values = T.alloc_local((factor,), "float32")
                    results = T.alloc_local((factor,), "float32")
                    for slot in T.unroll(factor, explicit=True):
                        values[slot] = work[slot, lane]
                    for chunk in T.serial(chunks - 1):
                        for slot in T.unroll(factor, explicit=True):
                            results[slot] = values[slot] * T.float32(1.25)
                        # Keep the current results live while prefetching the next chunk.
                        for slot in T.unroll(factor, explicit=True):
                            values[slot] = work[(chunk + 1) * factor + slot, lane]
                        for slot in T.unroll(factor, explicit=True):
                            work[chunk * factor + slot, lane] = results[slot]
                    for slot in T.unroll(factor, explicit=True):
                        work[(chunks - 1) * factor + slot, lane] = values[slot] * T.float32(1.25)
                elif schedule == "rolling":
                    values = T.alloc_local((factor,), "float32")
                    for slot in T.unroll(factor, explicit=True):
                        values[slot] = work[slot, lane]
                    for chunk in T.serial(chunks - 1):
                        for slot in T.unroll(factor, explicit=True):
                            work[chunk * factor + slot, lane] = values[slot] * T.float32(1.25)
                            # This slot is free once its current value is consumed.
                            values[slot] = work[(chunk + 1) * factor + slot, lane]
                    for slot in T.unroll(factor, explicit=True):
                        work[(chunks - 1) * factor + slot, lane] = values[slot] * T.float32(1.25)
                elif schedule == "load-first":
                    values = T.alloc_local((factor,), "float32")
                    for chunk in T.serial(chunks):
                        for slot in T.unroll(factor, explicit=True):
                            values[slot] = work[chunk * factor + slot, lane]
                        for slot in T.unroll(factor, explicit=True):
                            work[chunk * factor + slot, lane] = values[slot] * T.float32(1.25)
                elif factor > 1:
                    for chunk in T.serial(chunks):
                        for slot in T.unroll(factor, explicit=True):
                            work[chunk * factor + slot, lane] = work[chunk * factor + slot, lane] * T.float32(1.25)
                else:
                    for group in T.serial(GROUPS):
                        work[group, lane] = work[group, lane] * T.float32(1.25)
            T.copy(work, C[block, :, :])

    return main


def run_study(output, variants, source_only, rounds):
    import tilelang

    output.mkdir(parents=True, exist_ok=True)
    tilelang.disable_cache()
    if not source_only:
        import torch
        import torch_npu  # noqa: F401
        from tilelang.profiler import do_bench

        torch.manual_seed(0)
        cpu_input = torch.randn(BLOCKS, GROUPS, LANES)
        expected = cpu_input * 1.25
        data = cpu_input.npu()

    kernels = {}
    results = {}
    for name in variants:
        kernel = make_kernel(*VARIANTS[name])
        if source_only:
            with tilelang.tvm.transform.PassContext(config=PASS_CONFIGS):
                source = tilelang.lower(kernel, target="ascend").kernel_source
        else:
            compiled = tilelang.compile(kernel, target="ascend", out_idx=-1, pass_configs=PASS_CONFIGS)
            kernels[name] = compiled
            source = compiled.get_kernel_source()
        (output / f"{name}.cpp").write_text(source)
        results[name] = {"factor": VARIANTS[name][0], "latency_samples_us": []}
        if not source_only:
            actual = kernels[name](data)
            torch.npu.synchronize()
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
            results[name]["correctness_passed"] = True

    if not source_only and rounds:
        for round_index in range(rounds):
            order = variants if round_index % 2 == 0 else reversed(variants)
            for name in order:
                compiled = kernels[name]
                elapsed_ms = do_bench(lambda: compiled(data), backend="msprof", _n_warmup=10, _n_repeat=30)
                results[name]["latency_samples_us"].append(elapsed_ms * 1000)
        for result in results.values():
            result["latency_us"] = median(result["latency_samples_us"])
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


def summarize_trace(path, core, factor):
    """Summarize one warp's single VF invocation from a normalized npusim CSV."""
    memory = {"LDS": [], "STS": []}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"core_type", "name", "start", "end"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Trace requires columns {sorted(required)}")
        for row in reader:
            name = row["name"].upper().strip()
            opcode = name.removeprefix("SIMT_").split(".")[0]
            if row["core_type"] == core and opcode in memory:
                start, end = int(row["start"]), int(row["end"])
                if end < start:
                    raise ValueError(f"Trace end precedes start: {row}")
                memory[opcode].append((start, end, name))
    loads, stores = (sorted(memory[opcode]) for opcode in ("LDS", "STS"))
    if len(loads) != GROUPS or len(stores) != GROUPS:
        raise ValueError(
            f"Expected {GROUPS} LDS and {GROUPS} STS for one scalar VF, "
            f"found {len(loads)} LDS and {len(stores)} STS. Check VF filtering and ISA widths."
        )
    gaps = [current[0] - previous[0] for previous, current in zip(loads, loads[1:])]
    boundary = gaps[factor - 1 :: factor]
    within = [gap for i, gap in enumerate(gaps, 1) if i % factor]
    # Rank pairing assumes the disassembly confirms LDS and STS each visit
    # groups in the same order. Preserve that check when reviewing each ELF.
    vf_span = max(end for _, end, _ in loads + stores) - loads[0][0]
    return {
        "core": core,
        "lds_mnemonics": dict(Counter(name for _, _, name in loads)),
        "sts_mnemonics": dict(Counter(name for _, _, name in stores)),
        "mean_lds_start_gap_cycles": mean(gaps),
        "median_within_chunk_lds_gap_cycles": median(within) if within else None,
        "median_cross_chunk_lds_gap_cycles": median(boundary),
        "next_lds_before_previous_group_sts": sum(
            load[0] < store[0] for load, store in zip(loads[1:], stores)
        ),
        "next_chunk_lds_before_previous_chunk_last_sts": sum(
            loads[i][0] < stores[i - 1][0] for i in range(factor, GROUPS, factor)
        ),
        "first_lds_to_last_memory_completion_cycles": vf_span,
        "cycles_per_element_in_memory_window": vf_span / (GROUPS * LANES),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="emit source or check correctness and time on an NPU")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    run.add_argument("--source-only", action="store_true")
    run.add_argument("--rounds", type=int, default=3, help="use 0 for a single correctness launch under npusim")
    trace = commands.add_parser("trace", help="summarize one VF invocation from a normalized CSV")
    trace.add_argument("csv", type=Path)
    trace.add_argument("--core", required=True)
    trace.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if args.rounds < 0 or len(set(args.variants)) != len(args.variants):
            parser.error("Select distinct variants and a nonnegative round count")
        run_study(args.output, args.variants, args.source_only, args.rounds)
    else:
        print(json.dumps(summarize_trace(args.csv, args.core, VARIANTS[args.variant][0]), indent=2))


if __name__ == "__main__":
    main()
