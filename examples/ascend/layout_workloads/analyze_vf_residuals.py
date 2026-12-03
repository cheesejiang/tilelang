"""Diagnose saved prediction errors; observed timestamps never modify predictions."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics

from estimate_vf_timing import compare, digest, read_trace, write_csv


def histogram(values):
    return {str(k): v for k, v in sorted(Counter(values).items())}


def analyze(artifact, trace, min_gap=8, mad_multiplier=6):
    if not math.isfinite(min_gap) or not math.isfinite(mad_multiplier) or min(min_gap, mad_multiplier) < 0:
        raise ValueError('Gap threshold parameters must be finite and nonnegative')
    predictions, params = artifact['predictions'], artifact['parameters']
    comparisons, aligned = compare(predictions, trace, params)
    if not comparisons:
        raise ValueError('No matching VF traces to analyze')
    groups = defaultdict(list)
    for row in aligned:
        groups[row['variant'], row['core']].append(row)
    by_trace = {(r['variant'], r['core_type'], r['pc']): r for r in trace}
    comparison = {(r['variant'], r['core']): r for r in comparisons}
    summaries, intervals, transitions, stages, replay = [], [], [], [], []
    details = {}
    for (variant, core), rows in sorted(groups.items()):
        indices = [i for i, r in enumerate(rows) if r['opcode'].startswith('LDS.')]
        if len(indices) < 2:
            raise ValueError('Need at least two LDS instructions for interval analysis')
        observed_gaps = [rows[b]['observed_start'] - rows[a]['observed_start']
                         for a, b in zip(indices, indices[1:])]
        median = statistics.median(observed_gaps)
        mad = statistics.median(abs(x - median) for x in observed_gaps)
        threshold = median + max(min_gap, mad_multiplier * mad)
        routine_error = long_error = 0
        local_intervals = []
        for n, (a, b) in enumerate(zip(indices, indices[1:]), 1):
            previous, current = rows[a], rows[b]
            obs = current['observed_start'] - previous['observed_start']
            pred = current['predicted_start'] - previous['predicted_start']
            is_long = obs > threshold
            error = obs - pred
            if is_long:
                long_error += error
            else:
                routine_error += error
            item = {'variant': variant, 'core': core, 'next_load_index': n,
                    'from_pc': previous['pc'], 'to_pc': current['pc'],
                    'observed_gap': obs, 'predicted_gap': pred, 'signed_error': error,
                    'long_gap': is_long, 'long_gap_threshold': threshold}
            intervals.append(item)
            local_intervals.append(item)
        c = comparison[variant, core]
        annotations = {r['pc']: r for r in predictions[variant]['instructions']}
        total_error = c['observed_cycles'] - c['predicted_cycles']
        last = rows[indices[-1]]
        observed_tail = c['observed_cycles'] - last['observed_start']
        predicted_tail = c['predicted_cycles'] - last['predicted_start']
        tail_error = observed_tail - predicted_tail
        if not math.isclose(total_error, routine_error + long_error + tail_error, abs_tol=1e-8):
            raise ValueError('Residual accounting does not telescope')
        summaries.append({'variant': variant, 'core': core, 'total_error_cycles': total_error,
                          'routine_interval_error': routine_error, 'long_interval_error': long_error,
                          'tail_error': tail_error, 'long_interval_count': sum(r['long_gap'] for r in local_intervals),
                          'observed_gap_median': median,
                          'predicted_gap_median': statistics.median(r['predicted_gap'] for r in local_intervals)})
        opcode_error = Counter()
        for previous, current in zip(rows[indices[0]:], rows[indices[0]+1:]):
            error = ((current['observed_start'] - previous['observed_start']) -
                     (current['predicted_start'] - previous['predicted_start']))
            opcode_error[current['opcode'].split('.')[0]] += error
            transitions.append({'variant': variant, 'core': core, 'from_pc': previous['pc'],
                                'to_pc': current['pc'], 'to_opcode': current['opcode'],
                                'signed_interval_error': error,
                                'cumulative_start_error': current['observed_start'] - current['predicted_start']})
        for n, a in enumerate(indices):
            segment = rows[a:indices[n+1] if n+1 < len(indices) else len(rows)]
            load = segment[0]
            computes = [r for r in segment if r['opcode'].startswith('FMUL.')]
            stores = [r for r in segment if r['opcode'].startswith('STS.')]
            if not computes or len(stores) != 1:
                raise ValueError('RMW stage analysis requires one LDS, FMUL(s), one STS before the next LDS')
            store = stores[0]
            item = {'variant': variant, 'core': core, 'iteration': n,
                    'load_pc': load['pc'], 'compute_pc': computes[0]['pc'], 'store_pc': store['pc']}
            item['next_load_waits_for_previous_store'] = ''
            if n+1 < len(indices):
                slot = annotations[int(store['pc'], 16)].get('read_slot')
                next_wait = annotations[int(rows[indices[n+1]]['pc'], 16)].get('wait_mask')
                if slot is not None and next_wait is not None:
                    item['next_load_waits_for_previous_store'] = slot != 7 and bool(next_wait & (1 << slot))
            for prefix in ('predicted', 'observed'):
                load_end = load[prefix + '_start'] + load[prefix + '_latency']
                compute_end = max(r[prefix + '_start'] + r[prefix + '_latency'] for r in computes)
                item[prefix + '_load_end_to_compute'] = computes[0][prefix + '_start'] - load_end
                item[prefix + '_compute_end_to_store'] = store[prefix + '_start'] - compute_end
                item[prefix + '_store_to_next_load'] = (rows[indices[n+1]][prefix + '_start'] - store[prefix + '_start']
                                                        if n+1 < len(indices) else '')
            stages.append(item)
        local_stages = [s for s in stages if (s['variant'], s['core']) == (variant, core)]
        # Conditional diagnostic only: use observed arrivals to test the UB
        # completion rule. This is NOT an independent VF timing prediction.
        publisher = 0
        entries = params['entries'][variant]
        local_replay = []
        for instruction in predictions[variant]['instructions']:
            op = instruction['opcode'].split('.')[0]
            if op not in ('LDS', 'STS'):
                continue
            original = by_trace[variant, core, instruction['pc']]
            service = max(original['start'], publisher)
            publisher = service + entries * params['entry_cycles']
            expected = service - original['start'] + params['memory_base'][op] + (entries-1)*params['entry_cycles']
            item = {'variant': variant, 'core': core, 'pc': hex(instruction['pc']), 'opcode': instruction['opcode'],
                    'observed_dispatch': original['start'], 'observed_latency': original['dur'],
                    'conditional_latency': expected, 'conditional_queue_delay': service-original['start'],
                    'latency_error': original['dur']-expected}
            replay.append(item)
            local_replay.append(item)
        details[f'{variant}/core{core}'] = {
            'long_gap_rule': {'median': median, 'mad': mad, 'threshold': threshold},
            'observed_lds_gap_histogram': histogram(observed_gaps),
            'predicted_lds_gap_histogram': histogram(r['predicted_gap'] for r in local_intervals),
            'stage_histograms': {key: histogram(s[key] for s in local_stages if s[key] != '')
                                 for key in local_stages[0] if key.startswith(('predicted_', 'observed_'))},
            'transition_error_at_opcode': dict(opcode_error),
            'store_to_next_load_by_wait': {
                str(flag): histogram(s['observed_store_to_next_load'] for s in local_stages
                                     if s['next_load_waits_for_previous_store'] == flag)
                for flag in (False, True)
            },
            'conditional_memory_records': len(local_replay),
            'conditional_memory_exact_matches': sum(abs(r['latency_error']) < 1e-8 for r in local_replay),
        }
    return {'summaries': summaries, 'details': details, 'load_intervals': intervals,
            'transitions': transitions, 'rmw_stages': stages, 'conditional_memory_replay': replay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-gap', type=float, default=8)
    parser.add_argument('--mad-multiplier', type=float, default=6)
    args = parser.parse_args()
    try:
        result = analyze(json.loads(args.predictions.read_text()), read_trace(args.trace),
                         args.min_gap, args.mad_multiplier)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    for key in ('summaries', 'load_intervals', 'transitions', 'rmw_stages', 'conditional_memory_replay'):
        write_csv(args.output / f'{key}.csv', result[key])
    meta = {'prediction_sha256': digest(args.predictions), 'trace_sha256': digest(args.trace),
            'summaries': result['summaries'], 'details': result['details']}
    (args.output / 'analysis.json').write_text(json.dumps(meta, indent=2) + '\n')
    keys = list(result['summaries'][0])
    lines = ['# VF residual decomposition', '',
             'Positive errors mean observed time exceeds prediction. Signed interval errors telescope exactly.',
             'Long gaps are statistical labels, not identified hardware stall reasons. No observations are removed.', '',
             '| ' + ' | '.join(keys) + ' |', '| ' + ' | '.join('---' for _ in keys) + ' |']
    lines += ['| ' + ' | '.join(str(r[k]) for k in keys) + ' |' for r in result['summaries']]
    lines += ['', '## RMW stage gaps', '', '| stream | observed load-end → compute | observed compute-end → store | observed store → next load |',
              '| --- | --- | --- | --- |']
    for stream, detail in result['details'].items():
        h = detail['stage_histograms']
        lines.append('| ' + ' | '.join([stream, *[json.dumps(h[key]) for key in (
            'observed_load_end_to_compute', 'observed_compute_end_to_store', 'observed_store_to_next_load')]]) + ' |')
    lines += ['', '## Previous-store RS / next-load wait correlation', '',
              '| stream | no matching wait bit: observed gaps | matching wait bit: observed gaps |',
              '| --- | --- | --- |']
    for stream, detail in result['details'].items():
        h = detail['store_to_next_load_by_wait']
        lines.append('| ' + ' | '.join((stream, json.dumps(h['False']), json.dumps(h['True']))) + ' |')
    lines += ['', 'This is annotation/timing correlation, not proof of the token release mechanism.']
    matches = sum(d['conditional_memory_exact_matches'] for d in result['details'].values())
    count = sum(d['conditional_memory_records'] for d in result['details'].values())
    lines += ['', '## Conditional memory replay', '',
              f'{matches}/{count} memory durations match when given observed dispatch times.',
              'This checks the completion rule conditional on arrivals; it is NOT independent VF prediction.',
              'Transition error buckets indicate where residual changes, not which hardware unit caused it.']
    (args.output / 'analysis.md').write_text('\n'.join(lines) + '\n')
    print(args.output / 'analysis.md')


if __name__ == '__main__':
    main()
