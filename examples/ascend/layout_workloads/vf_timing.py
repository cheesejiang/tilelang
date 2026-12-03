"""Experimental ordered VF scheduler; prediction never reads observed timestamps.

Not a hardware simulator: explicit parameters describe the assumed front end,
register readiness, scoreboard release and shared UB entry publisher.
"""
from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class Instruction:
    pc: int
    opcode: str
    operands: str
    reads: tuple
    writes: tuple
    stall: int
    wait: int
    ws: int | None
    rs: int | None


def registers(text):
    return tuple(re.findall(r'\b[RS]\d+\b', text))


def parse_asm(text):
    instructions = []
    active = False
    supported = {'S2R', 'SHFI', 'IADD', 'MOVI', 'LOP3', 'LEA', 'LDS', 'STS', 'FMUL', 'FADD', 'END'}
    for line in text.splitlines():
        if re.match(r'^\s*[0-9a-fA-F]+ <.*>:', line):
            if active:
                raise ValueError('VF has no END before the next symbol')
            active = 'main_kernel_simt_vf_0' in line
            continue
        if not active:
            continue
        m = re.match(r'\s*([0-9a-fA-F]+):\s+[0-9a-fA-F]+\s+(\S+)\s*(.*)', line)
        if not m:
            continue
        pc, opcode, tail = int(m[1], 16), m[2], m[3]
        base = opcode.split('.')[0]
        if base not in supported:
            raise ValueError(f'Unsupported instruction {opcode} at {pc:#x}')
        operands = re.split(r'\b(?:wait|stall|ws|rs):', tail)[0].strip()
        if '@' in tail:
            raise ValueError(f'Predicated instruction needs an explicit active-mask model: {pc:#x}')
        def annotation(key, default=None):
            found = re.search(rf'\b{key}:(0b[01]+|\d+)', tail)
            return int(found[1], 2 if found[1].startswith('0b') else 10) if found else default
        stall = annotation('stall')
        if stall is None:
            raise ValueError(f'Missing SIMT scheduling annotations at {pc:#x}')
        if base == 'END':
            reads, writes = (), ()
        elif base == 'STS':
            reads, writes = registers(operands), ()
        else:
            dest, _, rest = operands.partition(',')
            writes, reads = registers(dest), registers(rest)
        if base in ('LDS', 'STS'):
            width = re.search(r'\.b(32|64)$', opcode)
            if not width:
                raise ValueError(f'Unsupported UB instruction width: {opcode}')
            if width[1] == '64':
                if base == 'LDS':
                    if len(writes) != 1:
                        raise ValueError(f'Invalid b64 destination: {operands}')
                    writes = (writes[0], f'R{int(writes[0][1:]) + 1}')
                else:
                    source = registers(operands.partition(',')[0])
                    if len(source) != 1:
                        raise ValueError(f'Invalid b64 source: {operands}')
                    reads += (f'R{int(source[0][1:]) + 1}',)
        instructions.append(Instruction(pc, opcode, operands, reads, writes, stall,
                                        annotation('wait', 0), annotation('ws'), annotation('rs')))
        if base == 'END':
            return instructions
    raise ValueError('No complete main_kernel_simt_vf_0 found')


def predict(instructions, parameters, entries):
    """Schedule a straight-line instruction stream using explicit assumptions.

    Instructions dispatch in ISA order; UB entries queue on one shared load/store
    publisher. WS tokens release after completion, RS tokens after source capture.
    Their configurable delays are hypotheses, not established ISA semantics.
    """
    if not isinstance(entries, int) or entries < 1:
        raise ValueError('entries must be a positive per-instruction count')
    required = ('latencies', 'memory_base', 'memory_issue', 'entry_cycles',
                'frontend_issue', 'stall_bias', 'write_release_delay', 'store_read_release')
    if any(k not in parameters for k in required):
        raise ValueError('Incomplete explicit timing parameters')
    values = [parameters[k] for k in required if k not in ('latencies', 'memory_base')]
    values += list(parameters['latencies'].values()) + list(parameters['memory_base'].values())
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('Timing parameters must be finite numbers')
    if not {'LDS', 'STS'}.issubset(parameters['memory_base']):
        raise ValueError('Provide both LDS and STS base latencies')
    if any(v < 0 for v in (*parameters['latencies'].values(), *parameters['memory_base'].values())):
        raise ValueError('Instruction latencies must be nonnegative')
    for key in ('memory_issue', 'entry_cycles', 'frontend_issue'):
        if parameters[key] <= 0:
            raise ValueError(f'{key} must be positive')
    for key in ('write_release_delay', 'store_read_release'):
        if parameters[key] < 0:
            raise ValueError(f'{key} must be nonnegative')
    ready, tokens = {}, {}
    issue_ready = {}
    publisher = 0
    next_dispatch = 0
    result = []
    for inst in instructions:
        base = inst.opcode.split('.')[0]
        missing = [r for r in inst.reads if r.startswith('R') and r not in ready]
        if missing:
            raise ValueError(f'Uninitialized registers at {inst.pc:#x}: {missing}')
        raw = max((ready.get(r, 0) for r in inst.reads), default=0)
        waw = max((ready.get(r, 0) for r in inst.writes), default=0)
        wait = max((tokens.get(bit, 0) for bit in range(7) if inst.wait & (1 << bit)), default=0)
        resource = issue_ready.get(base, 0)
        start = max(next_dispatch, raw, waw, wait, resource)
        service = start
        if base in ('LDS', 'STS'):
            service = max(start, publisher)
            publisher = service + entries * parameters['entry_cycles']
            latency = parameters['memory_base'][base] + (entries - 1) * parameters['entry_cycles']
            issue_ready[base] = start + parameters['memory_issue']
        else:
            if base not in parameters['latencies']:
                raise ValueError(f'Missing latency for {base}')
            latency = parameters['latencies'][base]
        if latency < 0:
            raise ValueError(f'Negative latency for {base}')
        end = service + latency
        for r in inst.writes:
            ready[r] = end
        if inst.ws is not None and inst.ws != 7:
            tokens[inst.ws] = max(tokens.get(inst.ws, 0), end + parameters['write_release_delay'])
        if inst.rs is not None and inst.rs != 7:
            tokens[inst.rs] = max(tokens.get(inst.rs, 0), start + parameters['store_read_release'])
        result.append({'pc': inst.pc, 'opcode': inst.opcode, 'start': start, 'end': end,
                       'wait_mask': inst.wait, 'write_slot': inst.ws, 'read_slot': inst.rs,
                       'encoded_stall': inst.stall,
                       'service_start': service, 'entry_queue_delay': service - start,
                       'frontend_ready': next_dispatch, 'raw_ready': raw, 'waw_ready': waw,
                       'scoreboard_ready': wait, 'resource_ready': resource})
        next_dispatch = start + max(parameters['frontend_issue'], inst.stall + parameters['stall_bias'])
    first = next((r['start'] for r in result if r['opcode'].startswith('LDS.')), None)
    if first is None:
        raise ValueError('VF has no LDS for the selected comparison boundary')
    span = result[-1]['end'] - first
    drain = max(r['end'] for r in result) - first
    return {'instruction_span': span, 'all_instruction_drain_span': drain,
            'first_lds_start': first, 'instructions': result}
