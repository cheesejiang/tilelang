"""Group independent scalar loads in a SIMT VF before their stores."""

from tvm import arith, ir, tirx
from tvm.tirx import stmt_functor

_MARKER = "tl.simtvf_grouped_load_factor"
_FACTOR = 4


def _candidate(loop, lane):
    """Recognize the static 32x128 in-place scale mapping and prove its indices."""
    if not isinstance(loop, tirx.For) or loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED):
        return None
    if not isinstance(loop.min, tirx.IntImm) or int(loop.min) != 0:
        return None
    if not isinstance(loop.extent, tirx.IntImm) or not 4 <= int(loop.extent) <= 128:
        return None
    if loop.step is not None and (not isinstance(loop.step, tirx.IntImm) or int(loop.step) != 1):
        return None
    if any(key != _MARKER for key in loop.annotations):
        return None
    store = loop.body
    if not isinstance(store, tirx.BufferStore) or store.predicate is not None:
        return None
    if store.buffer.scope() not in ("shared", "shared.dyn") or str(store.buffer.dtype) != "float32":
        return None
    if len(store.buffer.shape) != 2 or any(not isinstance(x, tirx.IntImm) for x in store.buffer.shape):
        return None
    if tuple(int(x) for x in store.buffer.shape) != (32, 128) or len(store.indices) != 2:
        return None
    strides = store.buffer.strides
    if strides and (len(strides) != 2 or any(not isinstance(x, tirx.IntImm) for x in strides)
                    or tuple(int(x) for x in strides) != (128, 1)):
        return None
    value = store.value
    if not isinstance(value, tirx.Mul):
        return None
    load, scalar = value.a, value.b
    if not isinstance(load, tirx.BufferLoad) or not isinstance(scalar, tirx.FloatImm):
        return None
    if not load.buffer.same_as(store.buffer) or load.predicate is not None:
        return None
    if not all(ir.structural_equal(a, b) for a, b in zip(load.indices, store.indices)):
        return None
    analyzer = arith.Analyzer()
    i = loop.loop_var
    # The two recognized mappings are injective over i in [0, 128), lane in
    # [0, 32). This proves separation across iterations and lanes.
    patterns = ((i % 32, (i // 32) * 32 + lane), (i // 4, (i % 4) * 32 + lane))
    if not any(all(analyzer.can_prove_equal(x, y) for x, y in zip(store.indices, pattern)) for pattern in patterns):
        return None
    return store


def _run(func, materialize):
    def visit_block(node):
        if not isinstance(node, tirx.SBlock) or node.name_hint != "SIMT_VF":
            return None
        lane = []
        other_threads_valid = [True]

        def find_lane(stmt):
            if isinstance(stmt, tirx.AttrStmt) and stmt.attr_key == "thread_extent":
                if isinstance(stmt.node, tirx.IterVar) and stmt.node.thread_tag == "threadIdx.x":
                    if isinstance(stmt.value, tirx.IntImm) and int(stmt.value) == 32:
                        lane.append(stmt.node.var)
                elif isinstance(stmt.node, tirx.IterVar) and stmt.node.thread_tag in ("threadIdx.y", "threadIdx.z"):
                    if not isinstance(stmt.value, tirx.IntImm) or int(stmt.value) != 1:
                        other_threads_valid[0] = False

        stmt_functor.post_order_visit(node.body, find_lane)
        if len(lane) != 1 or not other_threads_valid[0]:
            return None

        def transform(loop):
            if not isinstance(loop, tirx.For):
                return None
            store = _candidate(loop, lane[0])
            if store is None:
                if materialize and _MARKER in loop.annotations:
                    annotations = dict(loop.annotations)
                    del annotations[_MARKER]
                    return tirx.For(loop.loop_var, loop.min, loop.extent, loop.kind, loop.body,
                                    loop.thread_binding, annotations, loop.step)
                return None
            if not materialize:
                annotations = dict(loop.annotations)
                annotations[_MARKER] = _FACTOR
                return tirx.For(loop.loop_var, loop.min, loop.extent, loop.kind, loop.body,
                                loop.thread_binding, annotations, loop.step)
            if _MARKER not in loop.annotations or int(loop.annotations[_MARKER]) != _FACTOR:
                return None
            count = int(loop.extent)
            chunk = tirx.Var("grouped_chunk", loop.loop_var.dtype)
            slot = tirx.Var("grouped_slot", loop.loop_var.dtype)
            temp = tirx.decl_buffer((_FACTOR,), "float32", name="grouped_values", scope="local")
            offset = chunk * _FACTOR + slot
            load = store.value.a
            index_map = {loop.loop_var: offset}
            read = stmt_functor.substitute(load, index_map)
            original = stmt_functor.substitute(store, index_map)
            result = tirx.BufferStore(original.buffer, tirx.BufferLoad(temp, [slot]) * store.value.b,
                                      original.indices)
            annotation = {"pragma_unroll_explicit": True}
            loads = tirx.For(slot, 0, _FACTOR, tirx.ForKind.UNROLLED,
                             tirx.BufferStore(temp, read, [slot]), annotations=annotation)
            output_slot = tirx.Var("grouped_output_slot", loop.loop_var.dtype)
            result = stmt_functor.substitute(result, {slot: output_slot})
            stores = tirx.For(output_slot, 0, _FACTOR, tirx.ForKind.UNROLLED,
                              result, annotations=annotation)
            grouped = tirx.For(chunk, 0, count // _FACTOR, tirx.ForKind.SERIAL,
                               tirx.SeqStmt([loads, stores]))
            statements = [tirx.AllocBuffer(temp), grouped]
            if count % _FACTOR:
                tail = tirx.Var("grouped_tail", loop.loop_var.dtype)
                body = stmt_functor.substitute(store, {loop.loop_var: count // _FACTOR * _FACTOR + tail})
                statements.append(tirx.For(tail, 0, count % _FACTOR, tirx.ForKind.SERIAL, body))
            return tirx.SeqStmt(statements)

        body = stmt_functor.ir_transform(node.body, None, transform, ["tirx.For"])
        return tirx.SBlock(node.iter_vars, node.reads, node.writes, node.name_hint, body,
                           node.init, node.alloc_buffers, node.match_buffers, node.annotations)

    body = stmt_functor.ir_transform(func.body, None, visit_block, ["tirx.SBlock"])
    return func.with_body(body)


def AnalyzeSimtVFGroupedLoad():
    return tirx.transform.prim_func_pass(lambda func, mod, ctx: _run(func, False),
                                         opt_level=0, name="AnalyzeSimtVFGroupedLoad")


def MaterializeSimtVFGroupedLoad():
    return tirx.transform.prim_func_pass(lambda func, mod, ctx: _run(func, True),
                                         opt_level=0, name="MaterializeSimtVFGroupedLoad")
