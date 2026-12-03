"""Calibrate ALU parameters separately, then predict VF timing from saved ISA."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

from vf_timing import parse_asm, predict


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_trace(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    required = {'variant', 'core_type', 'pc', 'start', 'end', 'dur', 'name'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f'Trace needs columns {sorted(required)}: {path}')
    for row in rows:
        row['pc'] = int(row['pc'], 16)
        for key in ('start', 'end', 'dur'):
            row[key] = int(row[key])
        if row['end'] < row['start'] or row['end'] - row['start'] != row['dur']:
            raise ValueError(f'Inconsistent trace duration: {row}')
    return rows


def load_isa(data_dir, variants):
    return {v: parse_asm((data_dir / f'{v}_32blk.asm').read_text()) for v in variants}


def calibrate(data_dir, trace_path, core, output):
    variants = ('ownership', 'p8')
    isa = load_isa(data_dir, variants)
    lookup = {(v, i.pc): i for v, ins in isa.items() for i in ins}
    samples = defaultdict(list)
    for row in read_trace(trace_path):
        inst = lookup.get((row['variant'], row['pc']))
        if str(row['core_type']) != str(core) or inst is None:
            continue
        base = inst.opcode.split('.')[0]
        if base not in ('LDS', 'STS'):
            samples[base].append(row['dur'])
    expected = {i.opcode.split('.')[0] for ins in isa.values() for i in ins} - {'LDS', 'STS'}
    if set(samples) != expected:
        raise ValueError(f'Missing ALU/setup calibration: {expected - set(samples)}')
    params = {
        'latencies': {k: statistics.median(v) for k, v in sorted(samples.items())},
        'memory_base': {'LDS': 27, 'STS': 20}, 'memory_issue': 2, 'entry_cycles': 1,
        'frontend_issue': 1, 'stall_bias': 0,
        'write_release_delay': 0, 'store_read_release': 0,
        'entries': {'ownership': 1, 'p8': 16},
        'provenance': {
            'calibration_core': str(core), 'trace_sha256': digest(trace_path),
            'isa_sha256': {v: digest(data_dir / f'{v}_32blk.asm') for v in variants},
            'alu': 'Median per-opcode duration from calibration core only; not a published hardware table.',
            'memory': 'Reference base latency, 2-cycle same-op dispatch floor and supplied UB-model entry counts; no measured memory durations used.',
            'assumptions': ['Single in-order dispatcher; separate LDS/STS dispatch cadence.',
                            'One shared load/store entry publisher; unlimited queue capacity.',
                            'Next-dispatch spacing=max(1, encoded stall+stall_bias); bias=0 is provisional.',
                            'WS releases at completion; RS captures at dispatch (zero extra release delays).',
                            'No queue limit, inter-warp contention or unexplained bubbles.'],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(params, indent=2) + '\n')
    return params


def compare(predictions, trace, parameters):
    groups = defaultdict(list)
    for row in trace:
        if row['variant'] in predictions:
            groups[row['variant'], row['core_type']].append(row)
    comparisons, aligned = [], []
    for (variant, core), rows in sorted(groups.items()):
        prediction = predictions[variant]
        ins = prediction['instructions']
        expected = {r['pc'] for r in ins}
        observed = {}
        for row in rows:
            if row['pc'] not in expected:
                continue
            if row['pc'] in observed:
                raise ValueError(f'Multiple VF instances at {variant}/{core}/{row["pc"]:#x}; split launches/warps first')
            observed[row['pc']] = row
        if set(observed) != expected:
            raise ValueError(f'Incomplete trace for {variant}/{core}: missing {sorted(expected - set(observed))}')
        for item in ins:
            name = observed[item['pc']]['name']
            if not name.startswith('SIMT_' + item['opcode'].split('.')[0]):
                raise ValueError(f'ISA/trace opcode mismatch at {variant}/{core}/{item["pc"]:#x}: {name}')
        first_load = next(r for r in ins if r['opcode'].startswith('LDS.'))
        origin = observed[first_load['pc']]['start']
        measured_span = observed[ins[-1]['pc']]['end'] - origin
        measured_drain = max(r['end'] for r in observed.values()) - origin
        if measured_span <= 0:
            raise ValueError('Nonpositive measured VF span')
        comparisons.append({'variant': variant, 'core': core,
                            'split': ('calibration' if str(core) == parameters.get('provenance', {}).get('calibration_core')
                                      else 'held_out_core_same_program'),
                            'predicted_cycles': prediction['instruction_span'],
                            'observed_cycles': measured_span,
                            'error_percent': 100 * (prediction['instruction_span'] / measured_span - 1),
                            'predicted_drain_cycles': prediction['all_instruction_drain_span'],
                            'observed_drain_cycles': measured_drain})
        for item in ins:
            row = observed[item['pc']]
            aligned.append({'variant': variant, 'core': core, 'pc': hex(item['pc']), 'opcode': item['opcode'],
                            'predicted_start': item['start'] - prediction['first_lds_start'],
                            'observed_start': row['start'] - origin,
                            'predicted_latency': item['end'] - item['start'], 'observed_latency': row['dur'],
                            'predicted_entry_queue_delay': item['entry_queue_delay']})
    return comparisons, aligned


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_prediction(data_dir, parameter_path, output, trace_path=None):
    parameters = json.loads(parameter_path.read_text())
    if not parameters.get('entries'):
        raise ValueError('Provide explicit per-variant entries in the parameter file')
    isa = load_isa(data_dir, parameters['entries'])
    # All predictions are completed and saved BEFORE loading validation data.
    predictions = {v: predict(ins, parameters, parameters['entries'][v]) for v, ins in isa.items()}
    output.mkdir(parents=True, exist_ok=True)
    artifact = {'parameters': parameters, 'parameter_sha256': digest(parameter_path),
                'isa_sha256': {v: digest(data_dir / f'{v}_32blk.asm') for v in isa},
                'predictions': predictions}
    (output / 'predictions.json').write_text(json.dumps(artifact, indent=2) + '\n')
    write_csv(output / 'predicted_instructions.csv',
              [{'variant': v, **r, 'pc': hex(r['pc'])} for v, p in predictions.items() for r in p['instructions']])
    counts = {v: dict(Counter(i.opcode for i in ins)) for v, ins in isa.items()}
    report = {'counts': counts, 'comparison': [], 'validation_status': 'not_requested'}
    if trace_path:
        comparison, aligned = compare(predictions, read_trace(trace_path), parameters)
        report.update(comparison=comparison, validation_status='compared', trace_sha256=digest(trace_path))
        write_csv(output / 'comparison.csv', comparison)
        write_csv(output / 'aligned_instructions.csv', aligned)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# Experimental VF timing prediction', '',
             'Boundary: first LDS dispatch to END completion; drain includes later stores.',
             'Predictions use only ISA and explicit parameters. ALU calibration provenance is in predictions.json.',
             'This is an assumption-based prototype, not an enabled compiler cost model.', '']
    if report['comparison']:
        keys = list(report['comparison'][0])
        lines += ['| ' + ' | '.join(keys) + ' |', '| ' + ' | '.join('---' for _ in keys) + ' |']
        lines += ['| ' + ' | '.join(f'{r[k]:.2f}' if isinstance(r[k], float) else str(r[k]) for k in keys) + ' |'
                  for r in report['comparison']]
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    cal = sub.add_parser('calibrate', help='create explicit ALU parameters from one training core')
    cal.add_argument('--data-dir', type=Path, required=True)
    cal.add_argument('--trace', type=Path)
    cal.add_argument('--core', default='2')
    cal.add_argument('--output', type=Path, required=True)
    pred = sub.add_parser('predict', help='predict from ISA; optionally compare after prediction')
    pred.add_argument('--data-dir', type=Path, required=True)
    pred.add_argument('--parameters', type=Path, required=True)
    pred.add_argument('--trace', type=Path)
    pred.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'calibrate':
            calibrate(args.data_dir, args.trace or args.data_dir / 'instructions.csv', args.core, args.output)
        else:
            run_prediction(args.data_dir, args.parameters, args.output, args.trace)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == '__main__':
    main()
