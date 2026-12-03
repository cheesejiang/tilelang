"""ISA timing tests: widths, scheduling, provenance and no validation leakage."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import estimate_vf_timing as cli
from vf_timing import parse_asm, predict


def parameters():
    return {'latencies': {'MOVI': 1, 'FMUL': 9, 'END': 1},
            'memory_base': {'LDS': 27, 'STS': 20}, 'memory_issue': 2,
            'entry_cycles': 1, 'frontend_issue': 1, 'stall_bias': 0,
            'write_release_delay': 0, 'store_read_release': 0}


def assembly(lines):
    return ('0000000000000000 <main_kernel_simt_vf_0>:\n' +
            '\n'.join(f' {i*16:x}: 0000 {line}' for i, line in enumerate(lines)) + '\n')


def simple():
    return assembly(['MOVI R100, #0 stall:1',
                     'LDS.b32 R0, [R100] ws:0 rs:7 wait:0b0 stall:2',
                     'FMUL.fp32 R1, R0, #1 wait:0b1 stall:1',
                     'STS.b32 R1, [R100] ws:7 rs:0 wait:0b0 stall:2',
                     'END wait:0b1 stall:1'])


class VfTimingTests(unittest.TestCase):
    def test_b64_register_pairs_and_stop_at_end(self):
        ins = parse_asm(assembly(['MOVI R100, #0 stall:1',
                                 'LDS.b64 R4, [R100] stall:2',
                                 'STS.b64 R4, [R100] stall:2', 'END stall:1',
                                 'not_an_instruction']))
        self.assertEqual(ins[1].writes, ('R4', 'R5'))
        self.assertEqual(set(ins[2].reads), {'R4', 'R5', 'R100'})
        self.assertEqual(len(ins), 4)

    def test_unsupported_control_flow_and_incomplete_isa_fail(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            parse_asm(assembly(['BRA #0 stall:1']))
        with self.assertRaisesRegex(ValueError, 'complete'):
            parse_asm(assembly(['MOVI R0, #0 stall:1']))

    def test_independent_loads_pipeline_and_end_does_not_imply_drain(self):
        ins = parse_asm(assembly(['MOVI R100, #0 stall:1'] +
                                [f'LDS.b32 R{i}, [R100] ws:7 rs:7 stall:2' for i in range(8)] +
                                ['END stall:1']))
        r = predict(ins, parameters(), 1)
        loads = [i for i in r['instructions'] if i['opcode'] == 'LDS.b32']
        self.assertEqual([i['start'] - loads[0]['start'] for i in loads], list(range(0, 16, 2)))
        self.assertEqual(r['all_instruction_drain_span'], 41)
        self.assertLess(r['instruction_span'], r['all_instruction_drain_span'])
        conflict = predict(ins, parameters(), 32)
        self.assertEqual(conflict['all_instruction_drain_span'], 282)

    def test_dependency_readiness_and_explicit_scoreboard_delay(self):
        cfg = parameters()
        cfg['write_release_delay'] = 3
        r = predict(parse_asm(simple()), cfg, 1)['instructions']
        load, multiply, store = r[1:4]
        self.assertEqual(multiply['start'], load['end'] + 3)
        self.assertGreaterEqual(store['start'], multiply['end'])

    def test_load_queues_behind_store_on_shared_entry_publisher(self):
        ins = parse_asm(assembly(['MOVI R100, #0 stall:1',
                                 'MOVI R101, #128 stall:1',
                                 'MOVI R0, #1 stall:1', 'MOVI R1, #2 stall:1',
                                 'STS.b64 R0, [R100] rs:7 stall:2',
                                 'LDS.b64 R2, [R101] ws:7 stall:2', 'END stall:1']))
        r = predict(ins, parameters(), 16)['instructions']
        store, load = r[4:6]
        self.assertEqual(load['start'] - store['start'], 2)
        self.assertEqual(load['entry_queue_delay'], 14)
        self.assertEqual(load['end'] - load['start'], 42 + 14)

    def test_uninitialized_registers_and_invalid_parameters_fail(self):
        with self.assertRaisesRegex(ValueError, 'Uninitialized'):
            predict(parse_asm(assembly(['LDS.b32 R0, [R1] stall:2', 'END stall:1'])), parameters(), 1)
        cfg = parameters()
        cfg['latencies']['FMUL'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            predict(parse_asm(simple()), cfg, 1)

    def fixture(self, directory):
        ins = parse_asm(simple())
        for variant in ('ownership', 'p8'):
            (directory / f'{variant}_32blk.asm').write_text(simple())
        rows = []
        for variant in ('ownership', 'p8'):
            for core in ('2', '3'):
                for i in ins:
                    name = i.opcode.split('.')[0]
                    dur = 9999 if core == '3' else 999 if name in ('LDS', 'STS') else 9
                    rows.append({'variant': variant, 'core_type': core, 'pc': hex(i.pc),
                                 'name': 'SIMT_' + name, 'start': i.pc, 'end': i.pc + dur, 'dur': dur})
        trace = directory / 'instructions.csv'
        cli.write_csv(trace, rows)
        return trace

    def test_alu_calibration_excludes_memory_and_other_core(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            trace = self.fixture(p)
            result = cli.calibrate(p, trace, '2', p / 'parameters.json')
            self.assertEqual(result['latencies']['FMUL'], 9)
            self.assertEqual(result['memory_base'], {'LDS': 27, 'STS': 20})
            self.assertNotIn('LDS', result['latencies'])

    def test_prediction_is_saved_before_validation_is_read(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            trace = self.fixture(p)
            config = parameters()
            config['entries'] = {'ownership': 1, 'p8': 16}
            (p / 'params.json').write_text(json.dumps(config))
            original = cli.read_trace
            def validate_later(path):
                self.assertTrue((p / 'out/predictions.json').exists())
                return original(path)
            with patch.object(cli, 'read_trace', side_effect=validate_later):
                report = cli.run_prediction(p, p / 'params.json', p / 'out', trace)
            self.assertEqual(len(report['comparison']), 4)
            with patch.object(cli, 'read_trace', side_effect=AssertionError('validation used')):
                cli.run_prediction(p, p / 'params.json', p / 'without-trace')

    def test_comparison_rejects_missing_or_duplicate_instances(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            trace = cli.read_trace(self.fixture(p))
            predictions = {v: predict(parse_asm(simple()), parameters(), 1) for v in ('ownership', 'p8')}
            with self.assertRaisesRegex(ValueError, 'Multiple VF'):
                cli.compare(predictions, trace + [trace[0]], parameters())
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                cli.compare(predictions, trace[1:], parameters())


if __name__ == '__main__':
    unittest.main()
