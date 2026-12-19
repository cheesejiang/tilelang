"""Write summaries for four-mode layout workload runs."""

import csv

from catalog import MODES
from layout_diagnostics import COST_FIELDS, STORAGE_FIELDS, FINAL_IR_FIELDS


def save_summary(output, records, candidates=()):
    """Persist after every configuration so a later failure loses no timings."""
    output.mkdir(parents=True, exist_ok=True)
    fields = [
        "case",
        "columns",
        "row_stride",
        "iterations",
        "blocks",
        "mode",
        "status",
        "correctness_passed",
        "padding_applied",
        "latency_us",
        "speedup_vs_baseline",
        "padding_scheme",
        "cost_scope",
        *STORAGE_FIELDS,
        *FINAL_IR_FIELDS,
        *COST_FIELDS,
        *(f"unpadded_{key}" for key in COST_FIELDS),
        "unmodeled_costs",
        "report_path",
    ]
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    candidate_fields = list(dict.fromkeys(key for row in candidates for key in row))
    with (output / "candidates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields or ["case", "mode", "status"])
        writer.writeheader()
        writer.writerows(candidates)
    groups = {}
    for row in records:
        key = (row["case"], row["columns"], row["row_stride"], row["iterations"], row["blocks"])
        groups.setdefault(key, {})[row["mode"]] = row
    lines = [
        "| case | columns | row stride | iterations | blocks | baseline (us) | ownership (us) | padding (us) | auto (us) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, modes in groups.items():
        values = []
        for mode in MODES:
            row = modes.get(mode)
            if row is None:
                values.append("—")
            elif row["latency_us"] != "":
                values.append(f"{row['latency_us']:.3f}")
            else:
                values.append(row["status"])
        lines.append("| " + " | ".join(map(str, (*key, *values))) + " |")
    lines.extend(
        [
            "",
            "| case | iterations | mode | correctness | padding scheme | extra UB (B) | estimated extra allocation (B) | final IR UB allocation (B) | final IR extra vs baseline (B) | UB latency (cycles) | service (cycles) | instructions | requests | entries | partial |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in records:
        keys = (
            "case",
            "iterations",
            "mode",
            "padding_scheme",
            "ub_extra_storage_bytes",
            "estimated_ub_extra_allocation_bytes",
            "final_ir_ub_allocation_bytes",
            "final_ir_ub_extra_vs_baseline_bytes",
            *COST_FIELDS,
        )
        verified = row.get("correctness_passed")
        correctness = "passed" if verified is True else "not_passed" if verified is False else "unknown"
        values = [str(row.get(key, "")) for key in keys]
        values.insert(3, correctness)
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "| case | mode | model cost scope |", "| --- | --- | --- |"])
    for row in records:
        lines.append(f"| {row['case']} | {row['mode']} | {row.get('cost_scope', 'unknown')} |")
    lines.extend(
        [
            "",
            "A padding_scored_ops_only scope excludes reducer/unsupported operators; its cycles are not whole-kernel time and excluded costs are not zero.",
            "Estimated allocation values sum per-buffer sizes rounded to 32B without alias reuse; they are not final UB allocation or device measurements.",
            "Final IR allocation is read after MergeUBAllocations (per-function UB totals, module maximum); it is not a device compiler report or runtime measurement. Unknown baseline deltas are not zero.",
            "Costs cover modeled SIMT UB traffic per block; DMA, address computation and synchronization are not modeled.",
            "Unpadded costs retain final ownership and hypothetically remove UB storage layouts; they are not the original ownership cost.",
        ]
    )
    table = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(table)
    return table
