"""Source-backed stage extracts with four-mode layout diagnostics."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

from catalog import CASES, MODES, FLASH_CASES, FLASH_KV_WIDTH, FLASH_QK_HEAD_DIM, iteration_count, mode_configs, validate

# Reuse the existing report formats, final-allocation reader and summary writer.
SUPPORT = Path(__file__).resolve().parents[1] / "ub_layout_ablation"
sys.path.insert(0, str(SUPPORT))
from layout_diagnostics import collect_final_ub_allocations, final_ir_fields, plain, summary_fields, candidate_rows
from example_reuse_suite import save_summary


def run_worker(args):
    import torch
    import torch_npu  # noqa: F401
    import tilelang
    from tilelang import tvm
    from tvm import tirx
    from tilelang.instrumentation.session import (
        PassInstrumentationTool, register_pass_instrumentation_tool, unregister_pass_instrumentation_tool,
    )
    from tilelang.profiler import do_bench
    from kernels import make_kernel
    from reference import reference

    source = CASES[args.case]
    directory = args.output / args.case
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{args.mode}.json"
    report = {**asdict(source), "case": args.case, "mode": args.mode,
              "rows": args.rows, "columns": args.columns, "threads": args.threads, "blocks": args.blocks,
              "iterations": iteration_count(args.case, args.columns, args.updates),
              "status": "compiling", "padding_applied": False, "seed": args.seed}
    report["transpose_layout"] = args.transpose_layout
    source_path = Path(__file__).resolve().parents[3] / source.source
    report["source_sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    report["experiment_protocol"] = "identical-ir-pass-switches-v1"
    report["pass_configs"] = mode_configs(args.mode)
    report["grouped_load"] = args.grouped_load
    report["pass_configs"]["tl.ascend_enable_simtvf_grouped_load"] = args.grouped_load == "on"
    report["vectorize"] = args.vectorize
    report["scale_padding_period"] = args.scale_padding_period
    if args.vectorize == "disable":
        report["pass_configs"]["tirx.disable_vectorize"] = True
    if args.vectorize != "default" or args.scale_padding_period:
        report["experiment_protocol"] = f"scale-control-{args.vectorize}-p{args.scale_padding_period}-v1"
        report["model_width_caveat"] = "Model estimates do not establish final ISA widths; inspect device binary."
    if args.scale_padding_period:
        report["manual_padding_scheme"] = f"work: every {args.scale_padding_period} rows +32B (manual)"
    report["baseline_partition"] = "common native layout inference; no mode-specific annotations"
    report["scope"] = "SIMT stage extract, not an end-to-end benchmark of the source kernel"
    report["kernel_factory_sha256"] = hashlib.sha256(Path(__file__).with_name("kernels.py").read_bytes()).hexdigest()
    if args.case == "transpose":
        report.update(scope="complete FP32 batched transpose, native Ascend staging implementation",
                      input_shape=[args.blocks, args.rows, args.columns],
                      output_shape=[args.blocks, args.columns, args.rows],
                      useful_gm_bytes=2 * args.blocks * args.rows * args.columns * 4,
                      explicit_dense_repack=args.transpose_layout == "source4_repack")
        if args.transpose_layout != "native":
            report["experiment_protocol"] = f"manual-transpose-{args.transpose_layout}-v1"
            report["baseline_partition"] = "native loop inference with explicit manual storage reference"
            report["manual_padding_scheme"] = (
                "transposed: every row +32B" if args.transpose_layout == "row32" else
                "padded: every row +4 float32 (16B), explicit dense UB repack before DMA")
            report["source_schedule_reproduced"] = False

    def save():
        path.write_text(json.dumps(report, indent=2))

    save()
    try:
        tilelang.disable_cache()
        torch.manual_seed(args.seed)
        tiles = iteration_count(args.case, args.columns, args.updates)
        if args.case == "flash_decode_qk_column_store":
            # Quantize before computing the CPU reference; otherwise input
            # rounding would be mistaken for a kernel correctness failure.
            a = (torch.randn(args.blocks, args.rows, FLASH_QK_HEAD_DIM) * 0.25).to(torch.bfloat16)
            b = (torch.randn(args.blocks, tiles, FLASH_KV_WIDTH, FLASH_QK_HEAD_DIM) * 0.25).to(torch.bfloat16)
        else:
            a = torch.randn(args.blocks, args.rows, args.columns)
            width = FLASH_KV_WIDTH if args.case in FLASH_CASES else args.columns
            b = torch.randn(args.blocks, tiles, args.rows, width)
        stats = torch.rand(args.blocks, tiles + 1, args.rows)
        stats[:, :-1, :] = stats[:, :-1, :] * 0.4 + 0.5
        stats[:, -1, :] = stats[:, -1, :] + 1
        if args.case == "kda_column_store":
            # Isolate the writeback: only the contiguous row-result vector is
            # transferred in this stage. No reduction work is timed here.
            stats[:, 0, :] = (a * b[:, 0]).sum(-1)
            report["reduction_in_timed_kernel"] = False
        elif args.case == "kda_reduce_column_store":
            report["reduction_in_timed_kernel"] = True
        elif args.case in FLASH_CASES:
            report.update(reduction_in_timed_kernel=True, kv_tile_width=FLASH_KV_WIDTH,
                          kv_output_tiles=tiles, result_ownership="native_reducer_placement_unpinned")
            if args.case == "flash_decode_qk_column_store":
                report.update(logits_producer="Cube_BF16_QK_FP32_accumulation", head_dim=FLASH_QK_HEAD_DIM,
                              mixed_active_aiv=1, input_dtype="bfloat16", output_dtype="float32")
        expected = reference(args.case, a, b, stats)
        inputs = [x.to("npu") for x in (a, b, stats)]
        snapshots = {}

        @tvm.ir.instrument.pass_instrument
        class Capture:
            def run_after_pass(self, mod, info):
                if info.name in ("tl.AscendLayoutInference", "tl.AscendLowerTileOp", "tl.MergeUBAllocations"):
                    snapshots[info.name] = mod

        class CaptureTool(PassInstrumentationTool):
            def create_pass_instrument(self):
                return Capture()

        name = "examples.layout_workloads.capture"
        register_pass_instrumentation_tool(name, CaptureTool)
        try:
            func = make_kernel(args.case, args.rows, args.columns, args.threads, args.blocks, tiles,
                               transpose_layout=args.transpose_layout,
                               scale_padding_period=args.scale_padding_period)
            report["input_ir_structural_hash"] = str(tvm.ir.structural_hash(func, map_free_vars=True))
            (directory / f"{args.mode}.input.tir").write_text(str(func))
            compiled = tilelang.compile(func, target="ascend", out_idx=-1,
                                        pass_configs=report["pass_configs"])
        finally:
            unregister_pass_instrumentation_tool(name)
        kernel_source = compiled.get_kernel_source()
        (directory / f"{args.mode}.cpp").write_text(kernel_source)
        if args.case == "flash_decode_qk_column_store":
            report["cube_gemm_in_source"] = "asc_mmad(" in kernel_source
            if not report["cube_gemm_in_source"]:
                raise RuntimeError("QK producer did not emit the expected Cube GEMM")
        records = []
        loops = []
        inferred = snapshots.get("tl.AscendLayoutInference")
        if inferred is None:
            raise RuntimeError("Missing AscendLayoutInference snapshot; ensure caching is disabled")
        (directory / f"{args.mode}.tir").write_text(str(inferred))
        for func in inferred.functions.values():
            if not isinstance(func, tirx.PrimFunc):
                continue
            if func.attrs is not None and "tl.ascend_layout_diagnostics" in func.attrs:
                records.extend(plain(func.attrs["tl.ascend_layout_diagnostics"]))

            def inspect(node):
                if isinstance(node, tirx.For) and "parallel_loop_layout" in node.annotations:
                    loops.append(str(node.annotations["parallel_loop_layout"]))

            tirx.stmt_functor.post_order_visit(func.body, inspect)
        if not records:
            raise RuntimeError("Missing layout diagnostics; rebuild the TileLang library")
        report["layout_diagnostics"] = records
        if args.case == "flash_decode_qk_column_store" and not any(
                r.get("padding_analysis_version", 0) >= 3 for r in records):
            raise RuntimeError("QK stage requires padding analysis version >=3; rebuild the TileLang library")
        report["loop_layouts"] = loops
        lowered = snapshots.get("tl.AscendLowerTileOp")
        if lowered is not None:
            (directory / f"{args.mode}.lowered.tir").write_text(str(lowered))
        from dma_audit import collect_dma_descriptors
        report["dma_audit"] = collect_dma_descriptors(lowered)
        if args.case in ("transpose", "gemm_scale", "attention_finalize"):
            from column_store_audit import collect_column_store_audit
            buffers = ("transposed", "padded") if args.case == "transpose" else ("work",)
            report["ub_store_audits"] = {
                buffer: collect_column_store_audit(lowered, buffer) for buffer in buffers}
        if args.case in FLASH_CASES:
            from column_store_audit import collect_column_store_audit
            lowered = snapshots.get("tl.AscendLowerTileOp")
            report["column_store_audit"] = collect_column_store_audit(lowered, "scores_out")
            audit = report["column_store_audit"]
            print(f"{args.case}/{args.mode}: column-store audit={audit['status']}; "
                  f"max_active_lanes={audit.get('max_active_lanes', 'unknown')}; "
                  f"conflicting_batches={audit.get('conflicting_batches', 'unknown')}", flush=True)
            if lowered is not None:
                (directory / f"{args.mode}.lowered.tir").write_text(str(lowered))
        report.update(summary_fields(records))
        report["padding_applied"] = (args.transpose_layout != "native" or bool(args.scale_padding_period) or
                                     any("padding_bytes" in b for r in records if r.get("stage") == "final"
                                         for b in r.get("buffers", [])))
        report["padding_policy"] = ("manual_reference" if args.transpose_layout != "native" or args.scale_padding_period else
                                    "rule_based_search" if report["pass_configs"]["tl.ascend_enable_ub_padding"]
                                    else "disabled")
        allocated = snapshots.get("tl.MergeUBAllocations")
        if allocated is not None:
            report["final_ir_ub"] = collect_final_ub_allocations(allocated)
            (directory / f"{args.mode}.allocated.tir").write_text(str(allocated))
        report.update(final_ir_fields(report))
        report["status"] = "compiled"
        save()
        if (args.transpose_layout == "native" and
                not args.scale_padding_period and
                not report["pass_configs"]["tl.ascend_enable_ub_padding"] and report["padding_applied"]):
            raise RuntimeError("Padding was applied despite its optimization switch being disabled")
        actual = compiled(*inputs)
        torch.npu.synchronize()
        torch.testing.assert_close(actual.cpu(), expected,
                                   rtol=0 if args.case == "transpose" else 1e-4,
                                   atol=0 if args.case == "transpose" else 1e-5)
        report["correctness_passed"] = True
        report["status"] = "correctness_passed"
        save()
        print(f"{args.case}/{args.mode}: correctness passed" +
              (" (exact transpose)" if args.case == "transpose" else " (rtol=1e-4, atol=1e-5)"), flush=True)
        if args.bench:
            samples = [do_bench(lambda: compiled(*inputs), backend="msprof", _n_warmup=10, _n_repeat=30) * 1000
                       for _ in range(args.rounds)]
            report.update(latency_us=statistics.median(samples), latency_samples_us=samples, status="measured")
            save()
        if args.profile:
            from profile_workload import capture
            report["profile"] = capture(lambda: compiled(*inputs), directory / f"{args.mode}.profile",
                                        args.profile_repeats)
            save()
        print(f"{args.case}/{args.mode}: {report['status']}; padding={report['padding_applied']}; "
              f"latency_us={report.get('latency_us', 'not_measured')}", flush=True)
    except Exception as error:
        report.update(status="failed", error=str(error))
        save()
        raise


def summarize_reports(args, cases, reports_by_case):
    records, candidates = [], []
    for case, reports in reports_by_case.items():
        baseline = reports.get("baseline", {})
        for mode, report in reports.items():
            # Rebuilding a table must use the archived configuration, not
            # today's CLI defaults. Do not compare incompatible old runs.
            compatible = all(report.get(k) == baseline.get(k) for k in
                             ("rows", "columns", "threads", "blocks", "iterations", "experiment_protocol", "transpose_layout"))
            base = baseline if compatible else {}
            latency = report.get("latency_us", "")
            base_latency = base.get("latency_us")
            config = {"case": case, "columns": report.get("columns", args.columns), "row_stride": 1,
                      "iterations": report.get("iterations", iteration_count(case, args.columns, args.updates)),
                      "blocks": report.get("blocks", args.blocks), "mode": mode}
            candidates.extend({**config, **row} for row in candidate_rows(report.get("layout_diagnostics", [])))
            final = final_ir_fields(report, base)
            path = args.output / case / f"{mode}.json"
            if not args.summarize_only and path.exists():
                report.update(final)
                path.write_text(json.dumps(report, indent=2))
            fields = summary_fields(report.get("layout_diagnostics", []))
            if report.get("manual_padding_scheme"):
                fields["padding_scheme"] = report["manual_padding_scheme"]
            records.append({**config, **fields, **final,
                            "correctness_passed": report.get("correctness_passed", "unknown"),
                            "status": report.get("status", "failed"), "padding_applied": report.get("padding_applied", ""),
                            "latency_us": latency, "speedup_vs_baseline": base_latency / latency if base_latency and latency else "",
                            "report_path": str(path)})
    save_summary(args.output, records, candidates)
    audits = [(case, mode, report["column_store_audit"])
              for case, reports in reports_by_case.items() for mode, report in reports.items()
              if "column_store_audit" in report]
    if audits:
        lines = ["", "## Lowered column-store audit", "",
                 "| case | mode | status | min active lanes | max active lanes | max distinct lines/group | conflicting batches |",
                 "| --- | --- | --- | --- | --- | --- | --- |"]
        for case, mode, audit in audits:
            cells = [case, mode, *(audit.get(k, "unknown") for k in
                      ("status", "min_active_lanes", "max_active_lanes", "max_distinct_lines_per_group", "conflicting_batches"))]
            lines.append("| " + " | ".join(map(str, cells)) + " |")
        lines += ["", "Static scalar TIR store batches after AscendLowerTileOp, not backend ISA or device measurements.",
                  "Unknown audit results are not evidence of conflict. A single active lane per batch does not demonstrate a multi-lane column conflict."]
        with (args.output / "summary.md").open("a") as handle:
            handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--mode", choices=["all", *MODES], default="all")
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--columns", type=int, default=32, help="tile columns; for flash_decode_* cases, number of different KV output tiles")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--updates", type=int, default=4, help="different incoming tiles for attention_update cases; flash_decode_* cases use --columns instead")
    parser.add_argument("--rounds", type=int, default=3, help="independent benchmark batches; report their median")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--transpose-layout", choices=["native", "row32", "source4_repack"], default="native",
                        help="manual references require --case transpose --mode baseline; use a separate output directory")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--profile", action="store_true", help="capture raw NPU PipeUtilization metrics separately from timing")
    parser.add_argument("--profile-repeats", type=int, default=10)
    parser.add_argument("--vectorize", choices=["default", "disable"], default="default",
                        help="backend vectorization control; actual b32/b64 requires ISA verification")
    parser.add_argument("--grouped-load", choices=["on", "off"], default="on",
                        help="enable or disable the SIMT VF grouped-load pass")
    parser.add_argument("--scale-padding-period", type=int, default=0,
                        help="manual +32B every N rows for baseline gemm_scale; 0 keeps native storage")
    parser.add_argument("--summarize-only", action="store_true", help="rebuild tables from existing JSON without compiling or running kernels")
    parser.add_argument("--output", type=Path, default=Path("layout-workload-results"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.expanduser().resolve()
    try:
        selected_cases = CASES if args.case == "all" else (args.case,)
        for case in selected_cases:
            validate(args.rows, args.columns, args.threads, args.blocks, args.updates,
                     case=case, transpose_layout=args.transpose_layout)
        if args.transpose_layout != "native" and (args.case != "transpose" or args.mode != "baseline"):
            raise ValueError("manual transpose references require --case transpose --mode baseline")
        if args.rounds <= 0:
            raise ValueError("rounds must be positive")
        if args.profile_repeats <= 0 or args.scale_padding_period < 0:
            raise ValueError("profile repeats must be positive; padding period must be nonnegative")
        if args.scale_padding_period and (args.case != "gemm_scale" or args.mode != "baseline" or
                                          args.scale_padding_period >= args.rows):
            raise ValueError("manual scale padding requires gemm_scale baseline and period < rows")
        if args.scale_padding_period and (args.rows * args.columns * 4 +
                                         ((args.rows - 1) // args.scale_padding_period) * 32 > 208 * 1024):
            raise ValueError("manual scale padding exceeds UB budget")
    except ValueError as error:
        parser.error(str(error))
    if args.worker:
        if args.summarize_only:
            parser.error("--worker cannot be combined with --summarize-only")
        if args.case == "all" or args.mode == "all":
            parser.error("worker requires one case and mode")
        run_worker(args)
        return
    cases = CASES if args.case == "all" else {args.case: CASES[args.case]}
    modes = MODES if args.mode == "all" else (args.mode,)
    reports_by_case = {}
    failures = 0
    print(f"Summary path: {args.output / 'summary.md'}", flush=True)
    if not args.summarize_only:
        save_summary(args.output, [], [])
    for case, spec in cases.items():
        reports = reports_by_case.setdefault(case, {})
        for mode in modes:
            directory = args.output / case
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{mode}.json"
            if args.summarize_only:
                if not path.exists():
                    continue
            else:
                path.unlink(missing_ok=True)
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--case", case, "--mode", mode,
                       "--rows", str(args.rows), "--columns", str(args.columns), "--threads", str(args.threads),
                       "--blocks", str(args.blocks), "--updates", str(args.updates), "--rounds", str(args.rounds),
                       "--seed", str(args.seed), "--output", str(args.output)]
                cmd += ["--transpose-layout", args.transpose_layout]
                cmd += ["--vectorize", args.vectorize, "--scale-padding-period", str(args.scale_padding_period),
                        "--profile-repeats", str(args.profile_repeats), "--grouped-load", args.grouped_load]
                if args.profile:
                    cmd.append("--profile")
                if args.bench:
                    cmd.append("--bench")
                result = subprocess.run(cmd, check=False)
                failures += int(result.returncode != 0)
            reports[mode] = json.loads(path.read_text()) if path.exists() else {"status": "failed"}
            summarize_reports(args, cases, reports_by_case)
            print(f"Saved {args.output / 'summary.md'} ({case}/{mode})", flush=True)
    if not any(reports_by_case.values()):
        parser.error(f"No per-mode JSON files found under {args.output}")
    (args.output / "cases.json").write_text(json.dumps({name: asdict(case) for name, case in cases.items()}, indent=2))
    print((args.output / "summary.md").read_text())
    if failures:
        raise SystemExit(f"{failures} worker(s) failed; see per-mode JSON and captured tracebacks")


if __name__ == "__main__":
    main()
