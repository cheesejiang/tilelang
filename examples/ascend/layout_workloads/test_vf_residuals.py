"""Residual accounting is diagnostic, conservative and prediction-preserving."""
import copy
import unittest

from analyze_vf_residuals import analyze


def fixture():
    instructions, trace = [], []
    pc = 0
    def add(op, predicted, observed, latency):
        nonlocal pc
        instructions.append({'pc': pc, 'opcode': op, 'start': predicted, 'end': predicted+latency,
                             'entry_queue_delay': 0})
        trace.append({'variant': 'sample', 'core_type': '2', 'pc': pc,
                      'name': 'SIMT_' + op.split('.')[0], 'start': observed+100,
                      'end': observed+100+latency, 'dur': latency})
        pc += 8
    for k, observed in enumerate((0, 12, 24, 36, 86)):
        add('LDS.b32', k*10, observed, 2)
        add('FMUL.fp32', k*10+2, observed+3, 1)
        add('STS.b32', k*10+3, observed+4, 1)
    add('END', 45, 91, 1)
    artifact = {'parameters': {'entries': {'sample': 1}, 'entry_cycles': 1,
                               'memory_base': {'LDS': 2, 'STS': 1}},
                'predictions': {'sample': {'instructions': instructions, 'first_lds_start': 0,
                                           'instruction_span': 46, 'all_instruction_drain_span': 46}}}
    return artifact, trace


class VfResidualTests(unittest.TestCase):
    def test_systematic_long_gap_and_tail_account_exactly(self):
        artifact, trace = fixture()
        result = analyze(artifact, trace)
        summary, = result['summaries']
        self.assertEqual(summary['total_error_cycles'], 46)
        self.assertEqual(summary['routine_interval_error'], 6)
        self.assertEqual(summary['long_interval_error'], 40)
        self.assertEqual(summary['tail_error'], 0)
        self.assertEqual(summary['long_interval_count'], 1)
        self.assertEqual(sum(r['signed_interval_error'] for r in result['transitions']), 46)
        details = result['details']['sample/core2']
        self.assertEqual(details['conditional_memory_records'], 10)
        self.assertEqual(details['conditional_memory_exact_matches'], 10)

    def test_diagnostics_do_not_mutate_predictions_and_are_origin_invariant(self):
        artifact, trace = fixture()
        before = copy.deepcopy(artifact)
        result = analyze(artifact, trace)
        self.assertEqual(artifact, before)
        for row in trace:
            row['start'] += 9999
            row['end'] += 9999
        shifted = analyze(artifact, trace)
        self.assertEqual(result['summaries'], shifted['summaries'])
        self.assertEqual(result['details'], shifted['details'])

    def test_threshold_changes_partition_not_total_error(self):
        artifact, trace = fixture()
        result = analyze(artifact, trace, min_gap=1000)['summaries'][0]
        self.assertEqual(result['long_interval_count'], 0)
        self.assertEqual(result['total_error_cycles'], 46)
        self.assertEqual(result['routine_interval_error'], 46)

    def test_wait_annotation_correlation_is_separate_from_prediction(self):
        artifact, trace = fixture()
        load_index = 0
        for instruction in artifact['predictions']['sample']['instructions']:
            if instruction['opcode'].startswith('LDS.'):
                instruction['wait_mask'] = load_index % 2
                load_index += 1
            elif instruction['opcode'].startswith('STS.'):
                instruction['read_slot'] = 0
        result = analyze(artifact, trace)
        correlation = result['details']['sample/core2']['store_to_next_load_by_wait']
        self.assertEqual(correlation['True'], {'8': 2})
        self.assertEqual(correlation['False'], {'8': 1, '46': 1})

    def test_memory_mismatch_is_reported_not_fitted_away(self):
        artifact, trace = fixture()
        trace[0]['dur'] += 1
        trace[0]['end'] += 1
        result = analyze(artifact, trace)
        self.assertEqual(result['details']['sample/core2']['conditional_memory_exact_matches'], 9)
        self.assertEqual(result['conditional_memory_replay'][0]['latency_error'], 1)

    def test_missing_data_and_invalid_threshold_rejected(self):
        artifact, trace = fixture()
        with self.assertRaisesRegex(ValueError, 'No matching'):
            analyze(artifact, [])
        with self.assertRaisesRegex(ValueError, 'finite'):
            analyze(artifact, trace, min_gap=float('nan'))
        with self.assertRaisesRegex(ValueError, 'Multiple VF'):
            analyze(artifact, trace + [trace[0]])


if __name__ == '__main__':
    unittest.main()
