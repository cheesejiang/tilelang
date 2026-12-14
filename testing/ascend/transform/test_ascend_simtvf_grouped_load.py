"""Regression tests for grouped SIMT VF loads."""

import pytest
from tilelang import tvm
from tilelang.ascend.transform.simtvf_grouped_load import (
    AnalyzeSimtVFGroupedLoad,
    MaterializeSimtVFGroupedLoad,
)
from tvm import tirx


def make_module(count=128, dependent=False, strides=None, row_first=False, threads=32):
    lane = tirx.Var("lane", "int32")
    index = tirx.Var("i", "int32")
    work = tirx.decl_buffer((32, 128), "float32", name="work", scope="shared.dyn", strides=strides)
    if row_first:
        row, col = index // 4, index % 4 * 32 + lane
    else:
        row, col = index % 32, index // 32 * 32 + lane
    source_row = (row + 1) % 32 if dependent else row
    value = tirx.BufferLoad(work, [source_row, col]) * tirx.const(1.25, "float32")
    store = tirx.BufferStore(work, value, [row, col])
    loop = tirx.For(index, 0, count, tirx.ForKind.UNROLLED, store)
    thread = tirx.IterVar(tvm.ir.Range(0, threads), lane, tirx.IterVar.ThreadIndex, "threadIdx.x")
    block = tirx.SBlock([], [], [], "SIMT_VF", tirx.AttrStmt(thread, "thread_extent", threads, loop))
    func = tirx.PrimFunc([], tirx.SBlockRealize([], True, block))
    return tvm.IRModule({"main": func})


@pytest.mark.parametrize("count", [4, 5, 7, 8, 9, 128])
@pytest.mark.parametrize("row_first", [False, True])
def test_grouped_load_and_tail(count, row_first):
    marked = AnalyzeSimtVFGroupedLoad()(make_module(count, row_first=row_first))
    assert "tl.simtvf_grouped_load_factor" in str(marked)
    result = MaterializeSimtVFGroupedLoad()(marked)
    text = str(result)
    assert "grouped_values" in text
    assert ("grouped_tail" in text) == (count % 4 != 0)
    unrolled = tvm.tirx.transform.UnrollLoop()(result)
    assert "grouped_values[0]" in str(unrolled)


@pytest.mark.parametrize("module", [make_module(3), make_module(dependent=True), make_module(strides=(1, 1)), make_module(threads=64)])
def test_unsafe_or_short_loop_unchanged(module):
    marked = AnalyzeSimtVFGroupedLoad()(module)
    assert "tl.simtvf_grouped_load_factor" not in str(marked)
    assert tvm.ir.structural_equal(MaterializeSimtVFGroupedLoad()(marked), module)


def test_recheck_stale_annotation():
    marked = AnalyzeSimtVFGroupedLoad()(make_module())

    def alter(node):
        if isinstance(node, tirx.BufferLoad):
            return tirx.BufferLoad(node.buffer, [(node.indices[0] + 1) % 32, node.indices[1]])
        return None

    func = marked["main"]
    body = tirx.stmt_functor.ir_transform(func.body, None, alter, ["tirx.BufferLoad"])
    stale = tvm.IRModule({"main": func.with_body(body)})
    result = str(MaterializeSimtVFGroupedLoad()(stale))
    assert "grouped_values" not in result
    assert "tl.simtvf_grouped_load_factor" not in result


def test_full_lowering_groups_loads():
    import tilelang
    import tilelang.ascend.language as T

    @T.prim_func
    def main(a: T.Tensor((32, 128), "float32"), out: T.Tensor((32, 128), "float32")):
        with T.Kernel(1):
            work = T.alloc_shared((32, 128), "float32")
            T.copy(a, work)
            with T.SimtVF(threads=32):
                for c, r in T.Parallel(128, 32):
                    work[r, c] = work[r, c] * T.float32(1.25)
            T.copy(work, out)

    with tvm.target.Target("ascend"), tvm.transform.PassContext(
        config={"tl.ascend_enable_simtvf_grouped_load": True}
    ):
        source = tilelang.lower(main, target="ascend").kernel_source
    lines = source.splitlines()
    reads = [i for i, line in enumerate(lines) if "grouped_values[" in line and "= work[" in line]
    stores = [i for i, line in enumerate(lines) if "= (grouped_values[" in line]
    assert len(reads) == len(stores) == 4
    assert max(reads) < min(stores)
    with tvm.target.Target("ascend"), tvm.transform.PassContext(
        config={"tl.ascend_enable_simtvf_grouped_load": False}
    ):
        baseline = tilelang.lower(main, target="ascend").kernel_source
    assert "grouped_values" not in baseline
