/*!
 * \file layout_inference.cc
 * \brief infer the fragment/shared memory layout
 */

#include "support/check.h"
#include <tvm/ir/cast.h>
#include <tvm/ir/repr.h>
#include <tvm/runtime/logging.h>
#include <tvm/s_tir/utils.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/index_map.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <unordered_set>

#include "arith/ir_mutator_with_analyzer.h"
#include "arith/ir_visitor_with_analyzer.h"
#include "ascend/costmodel/simtvf/analysis/ownership_effect.h"
#include "ascend/op/ascend_mte_plan.h"
#include "ascend/op/builtin.h"
#include "ascend/op/utils.h"
#include "ascend/transform/vf_regions.h"
#include "backend/common/target_utils.h"
#include "config.h"
#include "layout/layout.h"
#include "layout/utils.h"
#include "op/builtin.h"
#include "op/copy.h"
#include "op/gemm_blockscaled.h"
#include "op/parallel.h"
#include "op/reducer.h"
#include "op/utils.h"
#include "span_utils.h"
#include "tir/transforms/ir_utils.h"
#include "transform/common/attr.h"
#include "transform/common/loop_fusion_utils.h"
#include "transform/common/pipeline_utils.h"
#include "transform/common/union_find.h"
#include "transform/layout_inference/layout_cost_model.h"
#include "transform/layout_inference/parallel_loop_layout_validator.h"

namespace tvm {
namespace tl {
namespace ascend {

TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_layout_diagnostics", Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_enable_ub_ownership", Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_enable_ub_padding", Bool);

using namespace tirx;
using namespace ffi;

namespace {

int64_t GetElementStorageBits(DataType dtype) {
  // Layout aliasing must be reasoned about in logical storage bits per element,
  // not in bytes.  For sub-byte dtypes such as fp4, `dtype.bytes()` rounds up
  // to 1 and loses the "two fp4 values share one byte" relationship that
  // reinterpreting views rely on.
  return static_cast<int64_t>(dtype.bits()) * dtype.lanes();
}

bool ShapesEqual(const Array<PrimExpr> &lhs, const Array<PrimExpr> &rhs,
                 arith::Analyzer *analyzer) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (!analyzer->CanProveEqual(lhs[i], rhs[i])) {
      return false;
    }
  }
  return true;
}

Optional<Buffer> FindLayoutAnchorBuffer(const Array<Buffer> &buffers,
                                        const Layout &layout,
                                        arith::Analyzer *analyzer) {
  for (const auto &buffer : buffers) {
    if (ShapesEqual(layout->InputShape(), buffer->shape, analyzer)) {
      return buffer;
    }
  }
  return Optional<Buffer>();
}

// A fragment layout published into the global layout map must be a closed
// function of the layout placeholders (input indices + replication). Loop
// completion can legitimately produce layouts referencing an enclosing serial
// loop var (CompleteBufferFragment on `src[i, k]` bakes in `i`); such a
// layout is meaningful only inside that loop's scope and would misdirect
// every other consumer of the buffer. The placeholders are memoized
// singletons, so pointer identity is the right membership test.
bool FragmentReferencesForeignVars(const Fragment &fragment) {
  std::unordered_set<const VarNode *> allowed;
  allowed.insert(ReplicationPlaceholder().get());
  for (int i = 0; i < static_cast<int>(fragment->InputDim()); ++i) {
    allowed.insert(InputPlaceholder(i).get());
  }
  bool foreign = false;
  auto scan = [&](const PrimExpr &expr) {
    PostOrderVisit(expr, [&](const ObjectRef &obj) {
      if (const auto *var = obj.as<VarNode>()) {
        if (!allowed.count(var)) {
          foreign = true;
        }
      }
    });
  };
  for (const auto &expr : fragment->GetForwardIndex()) {
    scan(expr);
  }
  scan(fragment->GetForwardThread());
  return foreign;
}

// Commit-point form of the closed-layout invariant: open completions are
// still valid inside their own op's scope (LowerTileOp's local re-inference
// serves genuinely loop-local buffers), so such an entry is dropped rather
// than rejected — a later proposer in program order supplies the closed form.
bool IsOpenFragmentLayout(const Buffer &buffer, const Layout &layout) {
  if (!IsFragmentBuffer(buffer)) {
    return false;
  }
  auto fragment = layout.as<Fragment>();
  return fragment && FragmentReferencesForeignVars(fragment.value());
}

// ---------------------------------------------------------------------------
// Free-mode attempt scoring (layout RFC, design B)
// ---------------------------------------------------------------------------

} // namespace

using namespace tirx;
using arith::IRMutatorWithAnalyzer;
using arith::IRVisitorWithAnalyzer;

struct LayoutInferen ceResult {
  Map<Buffer, Layout> layout_map;
  Map<For, Fragment> for_map;
  Map<For, PrimExpr> predicate_map;
  Map<For, Bool> padding_guard_map;
};

/*! \brief Everything the inference engine knows about reducer dst-steering,
 *  behind one interface: which finalize op owns which unconstrained
 *  destination (reservation), whether a commit into the global layout map
 *  respects that ownership, which finalizes to wake when an update-site nest
 *  solves (the reducer edge), and the seed layouts for the last-resort wide
 *  fallback attempt. The generic engine calls these entry points and stays
 *  otherwise reducer-blind; the structural gates live in
 *  FinalizeReducerV2OpNode (CanSteerDst / FallbackDstLayout), so reservation
 *  and the proposal can never drift apart.
 *
 *  Rationale: an unowned finalize dst must take its first layout only from
 *  its finalize — the proposal is the planner verdict computed early, and a
 *  consumer completing the buffer first is exactly how that verdict used to
 *  get bypassed (then billed after inference as a thread-indexed publish
 *  copy). Buffers whose finalize fails the structural gates are never
 *  reserved and keep the legacy first-completer behavior; annotated
 *  destinations are seeded into the layout map before any level runs and
 *  never reach the ownership check. */
class ReducerDstSteering {
public:
  /*! \brief Register every finalize that is a capable proposer
   *  (FinalizeReducerV2OpNode::CanSteerDst). The reducer edge needs no wake
   *  table anymore: the reducer buffer carries a PartialFragment in
   *  use_list_, so an update nest's commit re-enqueues the finalize like any
   *  buffer edge, and zero-update reducers are pre-seeded wide by the
   *  engine — finalize always finds a solved partial to read. */
  void
  Reserve(const std::vector<TileOperator> &infer_list,
          const std::vector<Range> &thread_bounds_vec,
          const std::vector<std::unique_ptr<arith::Analyzer>> &analyzer_vec,
          const Map<Buffer, Layout> &annotated_layouts) {
    for (int i = 0; i < static_cast<int>(infer_list.size()); ++i) {
      const auto *finalize = infer_list[i].as<FinalizeReducerV2OpNode>();
      if (finalize == nullptr) {
        continue;
      }
      const Buffer &dst = finalize->dst;
      if (annotated_layouts.count(dst) ||
          !FinalizeReducerV2OpNode::CanSteerDst(finalize->reducer, dst,
                                                thread_bounds_vec[i],
                                                analyzer_vec[i].get())) {
        continue;
      }
      owners_[dst].insert(i);
      finalize_ops_.insert(i);
      DLOG(INFO) << "[ReducerDstSteering] buffer " << dst
                 << " reserved for finalize op " << i;
    }
  }

  /*! \brief First-assignment ownership check for the commit point. Strict
   *  deductions stay authoritative (e.g. constant indexing inside a parallel
   *  loop genuinely forces replication); common/free proposals must come
   *  from the owning finalize. Consumers frozen before the owner's proposal
   *  lands re-validate when the engine re-enqueues them. */
  bool AllowsCommit(const Buffer &buffer, int proposer,
                    InferLevel level) const {
    if (level == InferLevel::kStrict) {
      return true;
    }
    auto it = owners_.find(buffer);
    return it == owners_.end() || it->second.count(proposer);
  }

  /*! \brief Seeds for the wide fallback attempt: every reserved dst of the
   *  component pinned to the universally readable replicated layout. Empty
   *  for components without reservations, which therefore fall through to
   *  the ordinary "no available layout" failure unchanged. */
  std::vector<std::pair<Buffer, Fragment>>
  FallbackSeeds(const std::vector<int> &members,
                const std::vector<TileOperator> &infer_list,
                const std::vector<Range> &thread_bounds_vec) const {
    std::vector<std::pair<Buffer, Fragment>> seeds;
    for (int member : members) {
      if (finalize_ops_.count(member) == 0) {
        continue;
      }
      const auto *finalize = infer_list[member].as<FinalizeReducerV2OpNode>();
      ICHECK(finalize);
      seeds.emplace_back(finalize->dst,
                         FinalizeReducerV2OpNode::FallbackDstLayout(
                             finalize->dst, thread_bounds_vec[member]));
    }
    return seeds;
  }

private:
  std::unordered_map<Buffer, std::unordered_set<int>, ObjectPtrHash,
                     ObjectPtrEqual>
      owners_;
  std::unordered_set<int> finalize_ops_;
};

class BufferUseDefCollector : public IRVisitorWithAnalyzer {
public:
  BufferUseDefCollector() = default;

  using arith::IRVisitorWithAnalyzer::IRVisitorWithAnalyzer;

  void RunInferStep(int cur_infer_id, InferLevel level, bool update_queue,
                    LayoutMap &layout_map, const LayoutMap &strict_layout_map,
                    std::deque<int> &q, std::vector<bool> &in_queue,
                    int candidate_vector_size_limit = 0) {
    auto num_infer = infer_list_.size();

    // Range check for cur_infer_id
    ICHECK_GE(cur_infer_id, 0) << "cur_infer_id is negative, which is invalid.";
    ICHECK_LT(cur_infer_id, num_infer)
        << "cur_infer_id " << cur_infer_id << " is out of range, must be < "
        << num_infer << ".";

    // Make sure we can safely access infer_list_[cur_infer_id] and
    // thread_index_vec_[cur_infer_id]
    auto &next = infer_list_[cur_infer_id];
    auto thread_index = thread_index_vec_[cur_infer_id];
    auto thread_bounds = thread_bounds_vec_[cur_infer_id];
    arith::Analyzer *cur_analyzer = analyzer_vec_[cur_infer_id].get();
    // Double-check that 'next' is valid
    ICHECK(next.defined()) << "infer_list_[" << cur_infer_id
                           << "] is null inside run_infer_step.";

    // Check the logical thread index and the thread bounds extent.
    ICHECK(thread_index.defined())
        << "thread_index_vec_[" << cur_infer_id << "] is not defined.";
    ICHECK(thread_bounds.defined())
        << "thread_bounds_vec_[" << cur_infer_id << "] is not defined.";

    const int64_t *extent_ptr = as_const_int(thread_bounds->extent);
    ICHECK(extent_ptr != nullptr)
        << "thread_bounds->extent is not a constant integer, which is "
           "required for layout inference.";

    // Run InferLayout
    LayoutMap updates;
    try {
      updates = next->InferLayout(LayoutInferArgs{target_,
                                                  thread_bounds,
                                                  layout_map,
                                                  cur_analyzer,
                                                  {},
                                                  bind_var_to_expr_,
                                                  false,
                                                  strict_layout_map,
                                                  candidate_vector_size_limit},
                                  level);
    } catch (const std::bad_optional_access &e) {
      LOG(FATAL) << "bad_optional_access while inferring layout for op "
                 << cur_infer_id << " (" << next->GetTypeKey() << ") at level "
                 << InferLevelToString(level)
                 << "\nthread_bounds=" << thread_bounds
                 << "\nstmt=" << infer_list_stmt_[cur_infer_id];
    }

    // Process the returned updates
    for (const auto &[buffer, layout] : updates) {
      // Basic validity checks
      ICHECK(buffer.defined()) << "InferLayout returned an undefined buffer.";
      ICHECK(layout.defined()) << "InferLayout returned an undefined layout.";

      // Gate 1 of the global map: only closed layouts may enter (see
      // IsOpenFragmentLayout).
      if (IsOpenFragmentLayout(buffer, layout)) {
        DLOG(INFO) << "[RunInferStep] dropping open layout for buffer "
                   << buffer << " from op " << cur_infer_id;
        continue;
      }

      // Helper: propagate inferred layout to alias buffers (same data Var)
      auto propagate_alias = [&](const Buffer &src_buffer,
                                 const Layout &src_layout) {
        if (!buffer_data_to_buffers_.count(src_buffer->data))
          return;
        const auto &siblings = buffer_data_to_buffers_[src_buffer->data];
        for (const auto &sib : siblings) {
          if (sib.same_as(src_buffer))
            continue;
          bool shapes_equal =
              src_layout->InputShape().size() == sib->shape.size();
          if (shapes_equal) {
            for (size_t i = 0; i < src_layout->InputShape().size(); ++i) {
              if (!analyzer_.CanProveEqual(src_layout->InputShape()[i],
                                           sib->shape[i])) {
                shapes_equal = false;
                break;
              }
            }
          }
          Layout target_layout =
              shapes_equal
                  ? src_layout
                  // Alias buffers may reinterpret the same storage with a
                  // different element width.  Reshape the inferred layout using
                  // the old/new storage bit ratio so that layout inference
                  // keeps the physical storage footprint unchanged while
                  // allowing the logical element count to change.
                  : src_layout->Reshape(
                        sib->shape, &analyzer_,
                        Integer(GetElementStorageBits(src_buffer->dtype)),
                        Integer(GetElementStorageBits(sib->dtype)));
          if (layout_map.count(sib)) {
            ICHECK(target_layout->IsEqual(layout_map[sib].get()))
                << "Get different layout for alias buffer " << sib
                << " (data-shared with " << src_buffer
                << ")\n current: " << target_layout->DebugOutput()
                << "\n previous: " << layout_map[sib]->DebugOutput();
          } else {
            layout_map.Set(sib, target_layout);
            if (update_queue && use_list_.count(sib)) {
              for (int idx : use_list_[sib]) {
                EnqueueWithPriority(idx, q, in_queue, cur_infer_id, layout_map);
              }
            }
          }
        }
      };

      if (layout_map.count(buffer)) {
        // Reducer partials: monotone widen-on-conflict lattice
        // (unset -> narrow -> wide). Equal proposals are absorbed;
        // disagreeing update sites widen to the participant-wide plan,
        // which every already-committed loop layout is compatible with, so
        // late widening never rolls back a decision. Fatal conflicts and
        // ProveFragmentContains (whose fully-replicated shortcut assumes
        // equal copies, not addends) do not apply here.
        if (IsReducerV2Buffer(buffer)) {
          const auto *existing = layout_map[buffer].as<PartialFragmentNode>();
          const auto *incoming = layout.as<PartialFragmentNode>();
          ICHECK(existing != nullptr && incoming != nullptr)
              << "reducer " << buffer << " must carry a PartialFragment, got "
              << layout->GetTypeKey()
              << " (mapped: " << layout_map[buffer]->GetTypeKey() << ")";
          if (incoming->IsEqual(existing)) {
            continue;
          }
          // A strict partial is a user annotation (annotated layouts seed
          // the strict snapshot; nothing else pins a reducer at kStrict):
          // never widen the user's plan away — surface the conflict. Thrown,
          // not fatal: free-mode attempts catch it and may find an ordering
          // (update nest first, deriving its loop from the pinned partial)
          // that satisfies the annotation.
          if (strict_layout_map.count(buffer)) {
            std::ostringstream oss;
            oss << "Layout infer conflict for reducer `" << buffer->name
                << "`: an update site induces a partial layout different "
                << "from the annotated one.\n  annotated: "
                << existing->DebugOutput()
                << "\n  induced:   " << incoming->DebugOutput()
                << "\nAdjust the T.annotate_layout PartialFragment or the "
                << "update loop structure so they agree.";
            throw LayoutConflictException(oss.str());
          }
          Layout widened = PartialFragment::FullyReplicated(
              buffer->shape, thread_bounds->extent, thread_bounds);
          if (widened->IsEqual(existing)) {
            continue; // already at the lattice top
          }
          DLOG(INFO) << "[RunInferStep] update sites disagree on reducer "
                     << buffer << "; widening to the participant-wide plan";
          layout_map.Set(buffer, widened);
          if (update_queue && use_list_.count(buffer)) {
            for (int idx : use_list_[buffer]) {
              EnqueueWithPriority(idx, q, in_queue, cur_infer_id, layout_map);
            }
          }
          continue;
        }
        // If new layout contains the old one, update map
        if (IsFragmentBuffer(buffer) && level != InferLevel::kStrict &&
            !strict_layout_map.count(buffer)) {
          // Actually this test has been done in ParallelOp::InferLayout
          // already. Just do it again to avoid missing implementations in other
          // `TileOperator`s.

          auto dst_layout_opt = layout.as<Fragment>();
          ICHECK(dst_layout_opt.has_value())
              << "Failed to cast layout to Fragment for buffer " << buffer
              << ", layout type is " << layout->GetTypeKey();
          const auto &dst_layout = dst_layout_opt.value();
          auto src_layout_opt = layout_map[buffer].as<Fragment>();
          ICHECK(src_layout_opt.has_value())
              << "Failed to cast layout_map[buffer] to Fragment for buffer "
              << buffer << ", layout type is "
              << layout_map[buffer]->GetTypeKey();
          const auto &src_layout = src_layout_opt.value();
          ICHECK(dst_layout->InputDim() == src_layout->InputDim());
          Array<PrimExpr> indices;
          indices.reserve(dst_layout->InputDim());
          arith::Analyzer inner_analyzer;
          for (int i = 0; i < dst_layout->InputDim(); ++i) {
            auto x = InputPlaceholder(i);
            indices.push_back(x);
            // should be literal - literal = 0, any analyzer will work
            ICHECK(is_zero(inner_analyzer.Simplify(
                dst_layout->InputShape()[i] - src_layout->InputShape()[i])));
            inner_analyzer.Bind(x, Range(0, dst_layout->InputShape()[i]));
          }
          if (ProveFragmentContains(src_layout, dst_layout, indices, indices,
                                    inner_analyzer)) {
            layout_map.Set(buffer, layout);
            // Propagate to alias buffers as well
            propagate_alias(buffer, layout);
            continue;
          }
        }

        // If already in map, check if they are structurally equal
        if (!layout->IsEqual(layout_map[buffer].get())) {
          // Try to merge swizzle layouts if both are swizzle layouts
          const Layout &existing = layout_map[buffer];
          if (!layout.as<Fragment>() && !existing.as<Fragment>()) {
            if (auto merged = MergeSwizzleLayouts(existing, layout, buffer)) {
              DLOG(WARNING) << "Swizzle layout conflict for buffer " << buffer
                            << ", merging to smaller granularity";
              layout_map.Set(buffer, merged.value());
              propagate_alias(buffer, merged.value());
              continue;
            }
          }
          // If not swizzle layouts or merge failed, raise error
          LOG(FATAL) << "Get different layout for " << buffer
                     << "\n current layout: " << layout->DebugOutput()
                     << "\n previous layout: "
                     << layout_map[buffer]->DebugOutput()
                     << SpanHintSuffix(buffer->span);
        }
        // Ensure aliases are consistent too
        propagate_alias(buffer, layout);
      } else {
        // Gate 2 of the global map: a reserved finalize destination takes
        // its first layout only from its owning finalize (see
        // ReducerDstSteering::AllowsCommit).
        if (!steering_.AllowsCommit(buffer, cur_infer_id, level)) {
          DLOG(INFO) << "[RunInferStep] dropping layout for reserved "
                     << "finalize dst " << buffer << " from op "
                     << cur_infer_id;
          continue;
        }
        // First commit for a reducer must already be the partial kind.
        if (IsReducerV2Buffer(buffer)) {
          ICHECK(layout.as<PartialFragmentNode>())
              << "reducer " << buffer << " must carry a PartialFragment, got "
              << layout->GetTypeKey();
        }
        // Otherwise, update map
        layout_map.Set(buffer, layout);
        // Propagate to alias buffers (may enqueue their users)
        propagate_alias(buffer, layout);
        if (!update_queue)
          continue;

        // Check if buffer exists in use_list_
        if (!use_list_.count(buffer) && IsFragmentBuffer(buffer)) {
          LOG(WARNING) << "Layout inference failed for buffer " << buffer
                       << ". "
                       << "The buffer cannot be inferred with current layout "
                          "inference rules.";
          continue;
        }

        // Push back into BFS queue
        for (int idx : use_list_[buffer]) {
          ICHECK_GE(idx, 0)
              << "Index in use_list_ for buffer " << buffer << " is negative.";
          ICHECK_LT(idx, num_infer)
              << "Index in use_list_ for buffer " << buffer
              << " out of range: " << idx << " >= " << num_infer << ".";

          EnqueueWithPriority(idx, q, in_queue, cur_infer_id, layout_map);
        }
      }
    }

    // (The former reducer-edge wake table is gone: an update nest's
    // PartialFragment commit re-enqueues the finalize through use_list_.)
  };

  void FinishInferQueue(InferLevel level, LayoutMap &layout_map,
                        const LayoutMap &strict_layout_map, std::deque<int> &q,
                        std::vector<bool> &in_queue) {
    auto num_infer = infer_list_.size();

    while (!q.empty()) {
      int cur_infer_id = q.front();
      q.pop_front();
      // Range check again, just to be safe
      ICHECK_GE(cur_infer_id, 0);
      ICHECK_LT(cur_infer_id, num_infer);

      in_queue[cur_infer_id] = false;
      RunInferStep(cur_infer_id, level, true, layout_map, strict_layout_map, q,
                   in_queue);
    }
  };

  bool diagnostics_enabled = false;
  bool enable_ub_ownership = true;
  bool enable_ub_padding = true;
  Array<Map<String, ffi::Any>> diagnostics;

  void RecordLayoutDiagnostic(
      const char *stage, int component, const LayoutMap &layouts,
      const std::optional<costmodel::simtvf::OwnershipEffect> &effect,
      const Buffer &buffer = Buffer(), int64_t period = 0,
      const char *status = "evaluated") {
    if (!diagnostics_enabled)
      return;
    Map<String, ffi::Any> record;
    record.Set("stage", String(stage));
    record.Set("component", Integer(component));
    record.Set("status", String(status));
    // Bump when padding eligibility/hint diagnostics change. A source grep
    // cannot establish which shared library the board process actually loaded.
    record.Set("padding_analysis_version", Integer(3));
    record.Set("ownership_enabled", Integer(enable_ub_ownership ? 1 : 0));
    record.Set("padding_enabled", Integer(enable_ub_padding ? 1 : 0));
    record.Set("dma_cost", String("not_modeled"));
    record.Set("address_compute_cost", String("not_modeled"));
    record.Set("synchronization_cost", String("not_modeled"));
    record.Set("allocation_estimate_method",
               String("sum_round_up_32B_without_alias_reuse"));
    if (buffer.defined()) {
      record.Set("buffer", buffer->name);
      record.Set("period_elements", Integer(period));
      if (period > 0) {
        record.Set(
            "period_rows",
            Integer(period / buffer->shape.back().as<IntImmNode>()->value));
        record.Set("padding_bytes", Integer(32));
      }
    }
    for (bool aligned : {false, true}) {
      auto size = PaddingFootprint(layouts, aligned);
      auto native = PaddingFootprint(LayoutMap(), aligned);
      String key =
          aligned ? "estimated_ub_allocation_bytes" : "ub_storage_bytes";
      if (size)
        record.Set(key, Integer(*size));
      if (native)
        record.Set(aligned ? "estimated_ub_native_allocation_bytes"
                           : "ub_native_storage_bytes",
                   Integer(*native));
      if (size && native)
        record.Set(aligned ? "estimated_ub_extra_allocation_bytes"
                           : "ub_extra_storage_bytes",
                   Integer(*size - *native));
    }
    Array<Map<String, ffi::Any>> buffers;
    for (const auto &b : padding_allocations_) {
      if (!layouts.count(b))
        continue;
      Map<String, ffi::Any> item;
      item.Set("buffer", b->name);
      item.Set("layout", String(layouts[b]->DebugOutput()));
      item.Set("logical_shape", b->shape);
      item.Set("physical_shape", layouts[b]->OutputShape());
      auto byte_size =
          [&](const Array<PrimExpr> &shape) -> std::optional<int64_t> {
        int64_t size = b->dtype.bytes();
        for (const auto &extent : shape) {
          const auto *n = extent.as<IntImmNode>();
          if (!n || n->value <= 0 || size <= 0 ||
              n->value > std::numeric_limits<int64_t>::max() / size)
            return std::nullopt;
          size *= n->value;
        }
        return size;
      };
      auto original = byte_size(b->shape);
      auto physical = byte_size(layouts[b]->OutputShape());
      if (original && physical) {
        int64_t bytes = std::max(*original, *physical);
        item.Set("native_bytes", Integer(*original));
        item.Set("physical_bytes", Integer(bytes));
        item.Set("extra_bytes", Integer(bytes - *original));
      }

      if (auto pad = TryExtractAscendPeriodicPadding(layouts[b], b)) {
        item.Set("period_elements", Integer(pad->period));
        item.Set(
            "period_rows",
            Integer(pad->period / b->shape.back().as<IntImmNode>()->value));
        item.Set("padding_bytes", Integer(pad->padding * b->dtype.bytes()));
      }
      buffers.push_back(item);
    }
    record.Set("buffers", buffers);
    record.Set("cost_scope",
               String(std::string(stage).rfind("padding_", 0) == 0
                          ? "padding_scored_ops_only_invariant_ops_excluded"
                      : component == -1 ? "function_simt_ub_only"
                                        : "component_simt_ub_only"));
    if (std::string(stage).rfind("padding_", 0) == 0) {
      record.Set("invariant_ops_cost", String("excluded_common_term_not_zero"));
      record.Set("outer_phase_limit", Integer(1024));
    }
    record.Set("cost_known",
               Integer(effect && effect->ub_access.estimated_latency ? 1 : 0));
    if (effect) {
      const auto &cost = effect->ub_access;
      record.Set("instructions", Integer(cost.instructions));
      record.Set("requests", Integer(cost.requests));
      record.Set("entries", Integer(cost.entries));
      record.Set("partial", Integer(cost.partial));
      if (cost.estimated_latency)
        record.Set("estimated_latency_cycles",
                   FloatImm(DataType::Float(64), *cost.estimated_latency));
      if (cost.service_cycles)
        record.Set("service_cycles",
                   FloatImm(DataType::Float(64), *cost.service_cycles));
    }
    diagnostics.push_back(record);
  }

  LayoutInferenceResult Run() {
    // Basic consistency check: infer_list_ and thread_index_vec_ should have
    // the same size
    ICHECK_EQ(infer_list_.size(), thread_index_vec_.size())
        << "Size mismatch: infer_list_ and thread_index_vec_ must match in "
           "length.";
    ICHECK_EQ(thread_bounds_vec_.size(), infer_list_.size())
        << "Size mismatch: thread_bounds_vec_ and infer_list_ must match in "
           "length.";
    ICHECK_EQ(analyzer_vec_.size(), infer_list_.size())
        << "Size mismatch: analyzer_vec_ and infer_list_ must match in "
           "length.";
    DLOG(INFO) << "[InferLayout] all participating operators:" << '\n';
    for (int i = 0; i < infer_list_stmt_.size(); ++i) {
      DLOG(INFO) << "    op " << i << ":" << infer_list_stmt_[i] << '\n';
    }

    steering_.Reserve(infer_list_, thread_bounds_vec_, analyzer_vec_,
                      annotated_layout_map_);

    // If needed, you can also check that annotated_layout_map_ is not empty, or
    // anything else relevant to your setup.

    // Copy the annotated layout map to local variable
    Map<Buffer, Layout> layout_map = annotated_layout_map_;
    Map<Buffer, Layout> strict_layout_map;
    int num_infer = infer_list_.size();

    // Prepare BFS queue for iterative inference
    std::deque<int> q;
    std::vector<bool> in_queue(num_infer, true);
    for (int i = 0; i < num_infer; i++) {
      // Check that each infer_list_ entry is valid
      ICHECK(infer_list_[i].defined())
          << "infer_list_[" << i
          << "] is null. The inference object is not allocated properly.";
      q.push_back(i);
    }

    // step 0: set fully replicated layout for floating fragment buffers
    // Floating buffers are accessed outside TileOps (e.g., in if conditions),
    // so they must be replicated across all threads.
    for (const auto &[buffer, thread_bounds] : floating_fragment_buffers_) {
      if (layout_map.count(buffer))
        continue;
      auto frag =
          Fragment::FullyReplicated(buffer->shape, thread_bounds->extent)
              ->BindThreadRange(thread_bounds);
      layout_map.Set(buffer, frag);
    }

    // step 0.5: seed the wide-plan floor for zero-update reducers. Reducers
    // with update sites get their partial layout proposed by the update
    // nests; an epoch with no update at all (seed/init-only) has no proposer,
    // so pin it to the participant-wide plan here — deterministically, before
    // any level runs, so finalize can always read a solved partial.
    for (const auto &[buffer, users] : use_list_) {
      if (!IsReducerV2Buffer(buffer) || layout_map.count(buffer) ||
          reducer_update_sites_.count(buffer->data.get())) {
        continue;
      }
      ICHECK(!users.empty());
      const Range &thread_bounds = thread_bounds_vec_[users.front()];
      layout_map.Set(buffer,
                     PartialFragment::FullyReplicated(
                         buffer->shape, thread_bounds->extent, thread_bounds));
    }

    // step 1: infer strict layout
    for (int i = 0; i < num_infer; i++) {
      RunInferStep(i, InferLevel::kStrict, false, layout_map, strict_layout_map,
                   q, in_queue);
    }

    for (const auto &[buffer, layout] : layout_map) {
      strict_layout_map.Set(buffer, layout);
    }

    // step 2: infer common layout with BFS
    FinishInferQueue(InferLevel::kCommon, layout_map, strict_layout_map, q,
                     in_queue);
    // step 3: relax constraints to free and re-run
    InferInFreeMode(layout_map, strict_layout_map);
    // step 4: finalize alias layouts by Var
    // For each storage var, if any buffer in the group has a layout,
    // propagate (reshape if needed) to the rest to ensure completeness.
    for (const auto &[var, buffers] : buffer_data_to_buffers_) {
      // Find a representative with existing layout
      Optional<Buffer> rep;
      Optional<Layout> rep_layout;
      for (const auto &buf : buffers) {
        if (layout_map.count(buf)) {
          rep = buf;
          rep_layout = layout_map[buf];
          break;
        }
      }
      if (!rep_layout.defined())
        continue;
      for (const auto &buf : buffers) {
        if (!layout_map.count(buf)) {
          bool shapes_equal =
              rep_layout.value()->InputShape().size() == buf->shape.size();
          if (shapes_equal) {
            for (size_t i = 0; i < rep_layout.value()->InputShape().size();
                 ++i) {
              if (!analyzer_.CanProveEqual(rep_layout.value()->InputShape()[i],
                                           buf->shape[i])) {
                shapes_equal = false;
                break;
              }
            }
          }
          Layout reshaped =
              shapes_equal
                  ? rep_layout.value()
                  : rep_layout.value()->Reshape(
                        buf->shape, &analyzer_,
                        Integer(GetElementStorageBits(rep.value()->dtype)),
                        Integer(GetElementStorageBits(buf->dtype)));
          layout_map.Set(buf, reshaped);
        }
      }
    }

    // Check that all local.fragment buffers have inferred layouts
    for (const auto &[buffer, _] : use_list_) {
      if (IsFragmentBuffer(buffer)) {
        ICHECK_NE(layout_map.count(buffer), 0)
            << "The layout for fragment " << buffer
            << " can not be inferred correctly."
            << SpanHintSuffix(buffer->span);
      } else if (IsReducerV2Buffer(buffer)) {
        // Every reducer must end up with a partial layout: update nests
        // propose it, and zero-update epochs were seeded wide in step 0.5.
        ICHECK_NE(layout_map.count(buffer), 0)
            << "The partial layout for reducer " << buffer
            << " can not be inferred correctly."
            << SpanHintSuffix(buffer->span);
      }
    }

    // Collect layout info for For nodes
    Map<For, Fragment> for_map;
    Map<For, PrimExpr> predicate_map;
    Map<For, Bool> padding_guard_map;
    ICHECK(infer_list_.size() == thread_index_vec_.size())
        << "infer_list_ and thread_index_vec_ size mismatch";
    for (int i = 0; i < infer_list_.size(); i++) {
      // Final diagnostics below still need the solved operators. Reading the
      // loop annotations must not consume entries in infer_list_.
      const TileOperator &base_infer = infer_list_[i];
      auto thread_index = thread_index_vec_[i];

      // Check if base_infer is valid
      ICHECK(base_infer.defined()) << "Null pointer encountered in "
                                      "infer_list_ while collecting for_map.";
      if (auto for_infer = base_infer.as<ParallelOpNode>()) {
        // Check that the loop layout is defined
        ICHECK(for_infer->GetLoopLayout().defined())
            << "The Layout for Parallel for cannot be inferred correctly:\n"
            << for_infer->GetRoot();
        for_map.Set(for_infer->GetRoot(), for_infer->GetLoopLayout());
        if (for_infer->LoopLayoutRequiresPaddingGuard()) {
          padding_guard_map.Set(for_infer->GetRoot(), Bool(true));
        }
        // thread_index should be defined if we rely on it
        ICHECK(thread_index.defined())
            << "thread_index is not defined. Cannot retrieve predicate.";

        if (auto predicate = for_infer->GetPredicate(thread_index)) {
          predicate_map.Set(for_infer->GetRoot(), predicate.value());
        }
      }
    }

    if (diagnostics_enabled) {
      std::vector<int> all;
      for (int i = 0; i < infer_list_.size(); ++i)
        all.push_back(i);
      LayoutMap native = layout_map;
      for (const auto &buffer : padding_allocations_)
        native.erase(buffer);
      RecordLayoutDiagnostic("final_ownership_unpadded", -1, native,
                             costmodel::simtvf::AnalyzeOwnershipEffect(
                                 infer_list_, all, thread_bounds_vec_, native,
                                 ownership_outer_loops_));
      RecordLayoutDiagnostic("final", -1, layout_map,
                             costmodel::simtvf::AnalyzeOwnershipEffect(
                                 infer_list_, all, thread_bounds_vec_,
                                 layout_map, ownership_outer_loops_));
      // Diagnostic-only subset, including when padding search is disabled.
      // This makes all four modes comparable for a reducer + column-copy
      // component without pretending that the reducer has zero cost.
      std::vector<int> scored;
      for (int member : all)
        if (IsPaddingScoredOp(member))
          scored.push_back(member);
      if (!scored.empty()) {
        RecordLayoutDiagnostic("padding_scored_unpadded", -1, native,
                               costmodel::simtvf::AnalyzeOwnershipEffect(
                                   infer_list_, scored, thread_bounds_vec_,
                                   native, ownership_outer_loops_, nullptr,
                                   true));
        RecordLayoutDiagnostic("padding_scored_final", -1, layout_map,
                               costmodel::simtvf::AnalyzeOwnershipEffect(
                                   infer_list_, scored, thread_bounds_vec_,
                                   layout_map, ownership_outer_loops_, nullptr,
                                   true));
      }
    }
    return {layout_map, for_map, predicate_map, padding_guard_map};
  }

  void Collect(const PrimFunc &f) {
    l0_sf_bindings_ = CollectL0SFBindings(f->body);
    for (const auto &[_, buffer] : f->buffer_map) {
      if (buffer_data_to_buffers_.count(buffer->data)) {
        auto buffers = buffer_data_to_buffers_[buffer->data];
        buffers.push_back(buffer);
        buffer_data_to_buffers_.Set(buffer->data, buffers);
      } else {
        buffer_data_to_buffers_.Set(buffer->data, {buffer});
      }
    }
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.defined())
        << "Layout_Inference: Require the target attribute";
    target_ = target.value();
    PostOrderVisit(f->body, [&](const ObjectRef &node) {
      if (const auto *loop = node.as<ForNode>()) {
        if (auto stages = loop->annotations.Get("num_stages")) {
          const auto *count = stages.value().as<IntImmNode>();
          padding_dma_versioned_ |= !count || count->value > 1;
        }
        padding_dma_versioned_ |=
            loop->annotations.count("software_pipeline_stage") != 0;
      }
      if (const auto *block = node.as<SBlockNode>()) {
        // Materialized ring axes turn full tiles into selected-plane regions.
        // Do not promise a full-tile descriptor before that contract exists.
        padding_dma_versioned_ |=
            block->annotations.count("tl.buffer_versions_map") != 0 ||
            block->annotations.count("tl.buffer_version_mode") != 0;
        for (const auto &buffer : block->alloc_buffers)
          if (buffer.scope() == "shared" || buffer.scope() == "shared.dyn")
            padding_allocations_.push_back(buffer);
      }
    });
    for (const auto &param : f->params)
      if (!param.dtype().is_handle())
        ownership_uniform_vars_.insert(param.get());
    this->operator()(f->body);
    std::unordered_set<const Object *> known;
    for (const auto &stmt : infer_list_stmt_)
      PostOrderVisit(stmt,
                     [&](const ObjectRef &node) { known.insert(node.get()); });
    PostOrderVisit(f->body, [&](const ObjectRef &node) {
      if (known.count(node.get()))
        return;
      if (const auto *load = node.as<BufferLoadNode>())
        ownership_unknown_uses_.insert(load->buffer->data.get());
      if (const auto *store = node.as<BufferStoreNode>())
        ownership_unknown_uses_.insert(store->buffer->data.get());
      if (const auto *var = node.as<VarNode>(); var && var->dtype.is_handle())
        ownership_unknown_uses_.insert(var);
    });
    // Compute floating fragment buffers after collection
    ComputeFloatingFragmentBuffers(f->body);
  }

private:
  // Region-local execution scope of an opaque region block (see
  // RegionOpImpl::enter_scope). While non-empty, layout inference records
  // the innermost region's thread var and bounds instead of the kernel's.
  struct RegionThreadScope {
    IterVar thread_var;
    Range thread_bounds;
  };

  Map<Var, Buffer> GetBufferMap() const {
    Map<Var, Buffer> buffer_map;
    for (const auto &[var, buffers] : buffer_data_to_buffers_) {
      // Use the first buffer for each var
      // TODO(lei): phaseout buffer_map in future.
      if (!buffers.empty()) {
        buffer_map.Set(var, buffers[0]);
      }
    }
    return buffer_map;
  }

  // Return true if any buffer that this op (idx) touches already has
  // an inferred layout in layout_map. Used to prioritize enqueue order.
  bool HasKnownLayoutAnchor(int idx, const LayoutMap &layout_map) const {
    auto it = op_touched_buffers_.find(idx);
    if (it == op_touched_buffers_.end() || it->second.empty())
      return false;
    for (const auto &buf : it->second) {
      if (layout_map.count(buf))
        return true;
    }
    return false;
  }

  // Enqueue idx to q with priority if all its buffers already
  // have layouts. Also guards against duplicates and self-enqueue.
  void EnqueueWithPriority(int idx, std::deque<int> &q,
                           std::vector<bool> &in_queue, int cur_infer_id,
                           const LayoutMap &layout_map) const {
    if (idx == cur_infer_id)
      return;
    if (idx < 0 || idx >= static_cast<int>(in_queue.size()))
      return;
    if (in_queue[idx])
      return;
    in_queue[idx] = true;
    if (HasKnownLayoutAnchor(idx, layout_map)) {
      q.push_front(idx);
    } else {
      q.push_back(idx);
    }
  }

  void VisitExpr_(const CallNode *op) final {
    IRVisitorWithAnalyzer::VisitExpr_(op);
    // Do not analysis the call node to the global function.
    if (op->op.as<GlobalVarNode>())
      return;

    TileOperator p;
    try {
      p = ParseOperator(GetRef<Call>(op));
    } catch (const std::bad_optional_access &e) {
      LOG(FATAL) << "bad_optional_access while parsing tile op call: "
                 << GetRef<Call>(op);
    }
    if (p.defined()) {
      if (p.as<GemmBlockScaledNode>())
        ValidateL0SFGemm(Downcast<GemmBlockScaled>(p), l0_sf_bindings_,
                         &analyzer_);
      for (const auto &arg : op->args) {
        if (auto buffer = getBufferFromAccessPtr(arg)) {
          addToUseList(buffer.value());
        } else if (auto buffer = getBufferFromRegion(arg)) {
          addToUseList(buffer.value());
        }
        // Check if the argument uses any Bind variables that reference
        // fragment buffers. If so, add those buffers to the use list.
        // This handles cases like: a = block_mask_f[i]; T.copy(A[a, 0], ...)
        CollectFragmentBuffersFromExpr(arg);
      }
      // Compute thread_index and thread_bounds (region-local if present).
      thread_index_vec_.push_back(CurrentThreadIndex());
      thread_bounds_vec_.push_back(CurrentThreadBounds());
      analyzer_vec_.push_back(analyzer_.Clone());
      ownership_outer_loops_.push_back(ownership_loop_stack_);

      // Add the tile operator to infer_list_
      if (!ownership_simple_scope_)
        ownership_excluded_ops_.insert(infer_list_.size());
      if (p.as<CopyNode>() && !region_thread_scope_stack_.empty())
        ownership_simt_copies_.insert(infer_list_.size());
      infer_list_stmt_.push_back(GetRef<ObjectRef>(op));
      infer_list_.push_back(std::move(p));
    }
  }

  Optional<Buffer> getBufferFromAccessPtr(const PrimExpr &expr) {
    if (auto bl = expr.as<BufferLoadNode>()) {
      return bl->buffer;
    }
    auto call = expr.as<CallNode>();
    if (!call) {
      return std::nullopt;
    }
    if (call->op.same_as(builtin::tvm_access_ptr())) {
      auto var_opt = call->args[1].as<Var>();
      if (!var_opt.has_value()) {
        LOG(WARNING) << "[getBufferFromAccessPtr] args[1] is not a Var, type: "
                     << call->args[1]->GetTypeKey();
        return std::nullopt;
      }
      const auto &var = var_opt.value();
      if (buffer_data_to_buffers_.count(var)) {
        const auto &buffers = buffer_data_to_buffers_[var];
        if (!buffers.empty()) {
          return buffers[0]; // Return the first buffer
        }
      }
      return std::nullopt;
    }
    return std::nullopt;
  }

  Optional<Buffer> getBufferFromRegion(const PrimExpr &expr) {
    if (auto call = expr.as<CallNode>()) {
      if (call->op.same_as(region())) {
        if (auto bl = call->args[0].as<BufferLoadNode>()) {
          return bl->buffer;
        }
        return std::nullopt;
      }
    }
    return std::nullopt;
  }

  void addToUseList(const Buffer &buffer) {
    // Fragment buffers and reducers (whose PartialFragment travels the same
    // use_list_ edges: commits notify users, shared buffers union free-mode
    // components) both register; anything else has no layout to solve.
    if (!IsFragmentBuffer(buffer) && !IsReducerV2Buffer(buffer)) {
      return;
    }
    int infer_idx = infer_list_.size();
    if (use_list_.find(buffer) == use_list_.end()) {
      use_list_[buffer] = {};
    }
    use_list_[buffer].push_back(infer_idx);

    // Track which buffers this op (infer_idx) touches for prioritization.
    // Avoid duplicates.
    auto &vec = op_touched_buffers_[infer_idx]; // 合法检查1：外层循环必须是串行或者展开循环，且边界表达式必须是线程统一表达式
    if (std::none_of(vec.begin(), vec.end(),
                     [&](const Buffer &b) { return b.same_as(buffer); })) {
      vec.push_back(buffer);
    }
  }

  void VisitStmt_(const ForNode *op) final {
    if (op->kind == ForKind::kParallel) {
      if (!region_thread_scope_stack_.empty())
        simt_loops_.insert(op);
      auto infer = ParallelOp(GetRef<For>(op));
      for (const auto &buffer : infer->GetAccessOrder()) {
        addToUseList(buffer);
      }

      // This nest becomes infer_list_[op_idx] (pushed below).
      int op_idx = static_cast<int>(infer_list_.size());
      PostOrderVisit(op->body, [this, op_idx](const ObjectRef &node) {
        if (auto *call = node.as<CallNode>()) {
          if (call->op.same_as(reducer_update())) {
            // Record the update site for finalize's dst-steering hints, and
            // register this nest as a use_list_ user of the reducer (at this
            // point infer_list_.size() == op_idx: the nest is pushed below).
            ReducerUpdateArgs update = ParseReducerUpdate(call);
            reducer_update_sites_[update.reducer->data.get()].push_back(
                ReducerUpdateSiteRecord{op_idx, update.indices, update.value});
            addToUseList(update.reducer);
          }
        }
        if (auto *buffer_load = node.as<BufferLoadNode>()) {
          if (buffer_load->buffer.defined() &&
              buffer_load->buffer->data.defined()) {
            if (buffer_data_to_buffers_.count(buffer_load->buffer->data)) {
              // Check if this buffer is already in the list
              auto buffers = buffer_data_to_buffers_[buffer_load->buffer->data];
              bool found = false;
              for (const auto &buf : buffers) {
                if (buf.same_as(buffer_load->buffer)) {
                  found = true;
                  break;
                }
              }
              if (!found) {
                buffers.push_back(buffer_load->buffer);
                buffer_data_to_buffers_.Set(buffer_load->buffer->data, buffers);
                DLOG(INFO)
                    << "[AscendLayoutInference] BufferStore: added buffer "
                    << buffer_load->buffer
                    << " buffer.get() = " << buffer_load->buffer.get()
                    << " data = " << buffer_load->buffer->data.get();
              }
            } else {
              buffer_data_to_buffers_.Set(buffer_load->buffer->data,
                                          {buffer_load->buffer});
              DLOG(INFO) << "[AscendLayoutInference] BufferStore: new buffer "
                         << buffer_load->buffer
                         << " buffer.get() = " << buffer_load->buffer.get()
                         << " data = " << buffer_load->buffer->data.get();
            }
          }
        } else if (auto *buffer_store = node.as<BufferStoreNode>()) {
          if (buffer_store->buffer.defined() &&
              buffer_store->buffer->data.defined()) {
            if (buffer_data_to_buffers_.count(buffer_store->buffer->data)) {
              auto buffers =
                  buffer_data_to_buffers_[buffer_store->buffer->data];
              bool found = false;
              for (const auto &buf : buffers) {
                if (buf.same_as(buffer_store->buffer)) {
                  found = true;
                  break;
                }
              }
              if (!found) {
                buffers.push_back(buffer_store->buffer);
                buffer_data_to_buffers_.Set(buffer_store->buffer->data,
                                            buffers);
                DLOG(INFO)
                    << "[AscendLayoutInference] BufferStore: added buffer "
                    << buffer_store->buffer
                    << " buffer.get() = " << buffer_store->buffer.get()
                    << " data = " << buffer_store->buffer->data.get();
              }
            } else {
              buffer_data_to_buffers_.Set(buffer_store->buffer->data,
                                          {buffer_store->buffer});
              DLOG(INFO) << "[AscendLayoutInference] BufferStore: new buffer "
                         << buffer_store->buffer
                         << " buffer.get() = " << buffer_store->buffer.get()
                         << " data = " << buffer_store->buffer->data.get();
            }
          }
        }
      });
      if (!ownership_simple_scope_)
        ownership_excluded_ops_.insert(infer_list_.size());
      infer_list_stmt_.push_back(GetRef<ObjectRef>(op));
      infer_list_.push_back(std::move(infer));
      thread_index_vec_.push_back(CurrentThreadIndex());
      thread_bounds_vec_.push_back(CurrentThreadBounds());
      analyzer_vec_.push_back(analyzer_.Clone());
      ownership_outer_loops_.push_back(ownership_loop_stack_);
    } else {
      bool saved = ownership_simple_scope_;
      ownership_simple_scope_ &=
          (op->kind == ForKind::kSerial || op->kind == ForKind::kUnrolled) &&
          IsOwnershipUniformExpr(op->min, ownership_loop_stack_) &&
          IsOwnershipUniformExpr(op->extent, ownership_loop_stack_);
      ownership_loop_stack_.push_back(GetRef<For>(op));
      IRVisitorWithAnalyzer::VisitStmt(op->body);
      ownership_loop_stack_.pop_back();
      ownership_simple_scope_ = saved;
    }
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    bool saved = ownership_simple_scope_;
    ownership_simple_scope_ = false;
    IRVisitorWithAnalyzer::VisitStmt_(op);
    ownership_simple_scope_ = saved;
  }

  void VisitStmt_(const WhileNode *op) final {
    bool saved = ownership_simple_scope_;
    ownership_simple_scope_ = false;
    IRVisitorWithAnalyzer::VisitStmt_(op);
    ownership_simple_scope_ = saved;
  }

  void VisitStmt_(const SBlockRealizeNode *op) final {
    bool saved = ownership_simple_scope_;
    ownership_simple_scope_ &= is_one(op->predicate);
    IRVisitorWithAnalyzer::VisitStmt_(op);
    ownership_simple_scope_ = saved;
  }

  void VisitStmt_(const SBlockNode *op) final {
    if (IsVFRegion(op->name_hint)) {
      // A VF region is opaque to the worklist itself: visit the body first
      // (under the region's lane scope for SIMT_VF) so nested TileOps
      // (e.g. Parallel) are still collected normally.
      bool pushed_region_scope = false;
      if (auto scope = VFRegionScope(op)) {
        region_thread_scope_stack_.push_back({scope->first, scope->second});
        pushed_region_scope = true;
      }
      IRVisitorWithAnalyzer::VisitStmt(op->body);
      // Post-load kLayoutMap from the region block annotation so explicitly
      // annotated layouts are available during InferLayout.
      // Must happen after visiting body so buffer_data_to_buffers_ is
      // populated.
      if (pushed_region_scope && op->annotations.count(attr::kLayoutMap) &&
          !LoadResolvedLayoutAnnotation(op->annotations[attr::kLayoutMap])) {
        auto map =
            Downcast<Map<Var, Layout>>(op->annotations[attr::kLayoutMap]);
        for (const auto &[var, layout] : map) {
          if (buffer_data_to_buffers_.count(var)) {
            for (const auto &buffer : buffer_data_to_buffers_[var]) {
              annotated_layout_map_.Set(buffer, layout);
            }
          }
        }
      }
      // Regions contribute nothing to the inference worklist themselves:
      // nested tile operators were already collected while visiting the
      // body, and the region block is consumed by codegen as-is.
      if (pushed_region_scope) {
        region_thread_scope_stack_.pop_back();
      }
      return;
    }

    for (auto buffer : op->alloc_buffers) {
      if (buffer_data_to_buffers_.count(buffer->data)) {
        auto buffers = buffer_data_to_buffers_[buffer->data];
        buffers.push_back(buffer);
        buffer_data_to_buffers_.Set(buffer->data, buffers);
      } else {
        buffer_data_to_buffers_.Set(buffer->data, {buffer});
      }
    }

    // First, visit the block body to collect all buffers from
    // BufferLoad/BufferStore
    IRVisitorWithAnalyzer::VisitStmt_(op);

    // After visiting, apply layouts to all collected buffers
    if (op->annotations.count(attr::kLayoutMap)) {
      // Frontend annotations use data Vars; this pass emits Buffer keys.
      // Preserve exact per-view layouts on a rerun instead of downcasting
      // the inferred map to the frontend representation (an empty optional).
      if (LoadResolvedLayoutAnnotation(op->annotations[attr::kLayoutMap]))
        return;
      auto map = Downcast<Map<Var, Layout>>(op->annotations[attr::kLayoutMap]);
      for (const auto &[var, layout] : map) {
        ICHECK(buffer_data_to_buffers_.count(var))
            << "buffer " << var << " is not found in the block";
        const auto &buffers = buffer_data_to_buffers_[var];
        ICHECK(!buffers.empty()) << "buffer list for " << var << " is empty";
        for (const auto &buffer : buffers) {
          if (!IsReducerV2Buffer(buffer)) {
            continue;
          }
          const auto *partial = layout.as<PartialFragmentNode>();
          if (partial == nullptr) {
            TVM_FFI_THROW(ValueError)
                << "Invalid layout for reducer `" << buffer->name
                << "`: T.annotate_layout on a T.alloc_reducer buffer requires "
                   "a PartialFragment (its replicas are addends awaiting the "
                   "finalize collective, not equal copies), got "
                << layout->GetTypeKey() << ".";
          }
          // Reshape would degrade the partial kind to a plain Fragment, so
          // the annotated shape must match the reducer exactly.
          if (!ShapesEqual(layout->InputShape(), buffer->shape, &analyzer_)) {
            TVM_FFI_THROW(ValueError)
                << "Invalid layout for reducer `" << buffer->name
                << "`: the PartialFragment shape " << layout->InputShape()
                << " must equal the reducer shape " << buffer->shape
                << " exactly. Check the layout passed to T.annotate_layout.";
          }
          arith::IterMapResult injectivity = partial->DetectInjective();
          if (!injectivity->errors.empty()) {
            TVM_FFI_THROW(ValueError)
                << "Invalid layout for reducer `" << buffer->name
                << "`: the partial map must be injective over "
                   "(thread, index). Details: "
                << injectivity->errors << ". Layout: " << partial->DebugOutput()
                << ". Check the layout passed to T.annotate_layout.";
          }
        }
        Optional<Buffer> anchor_buffer =
            FindLayoutAnchorBuffer(buffers, layout, &analyzer_);
        int64_t anchor_bits =
            anchor_buffer.defined()
                ? GetElementStorageBits(anchor_buffer.value()->dtype)
                : GetElementStorageBits(buffers[0]->dtype);
        // Apply layout to all buffers associated with this var
        for (const auto &buffer : buffers) {

          // Reshape the layout to match the buffer's shape
          // Check if shapes are structurally equal
          bool shapes_equal =
              ShapesEqual(layout->InputShape(), buffer->shape, &analyzer_);

          Layout resolved_layout =
              shapes_equal
                  ? layout
                  : layout->Reshape(
                        buffer->shape, &analyzer_, Integer(anchor_bits),
                        Integer(GetElementStorageBits(buffer->dtype)));
          if (IsSharedBuffer(buffer)) {
            arith::IterMapResult injectivity =
                resolved_layout->DetectInjective();
            if (!injectivity->errors.empty()) {
              TVM_FFI_THROW(ValueError)
                  << "Invalid layout for shared buffer `" << buffer->name
                  << "`: the forward map must be injective. Details: "
                  << injectivity->errors
                  << ". Layout: " << resolved_layout->DebugOutput()
                  << ". Check the layout passed to T.annotate_layout.";
            }
          }
          annotated_layout_map_.Set(buffer, resolved_layout);
        }
      }
    }
  }

  bool LoadResolvedLayoutAnnotation(const ffi::Any &annotation) {
    auto resolved = annotation.as<LayoutMap>();
    if (!resolved)
      return false;
    for (const auto &[buffer, layout] : *resolved) {
      ICHECK(buffer_data_to_buffers_.count(buffer->data))
          << "Inferred layout buffer " << buffer->name
          << " is not found in the function";
      ICHECK(ShapesEqual(layout->InputShape(), buffer->shape, &analyzer_))
          << "Inferred layout shape does not match buffer " << buffer->name;
      if (IsReducerV2Buffer(buffer)) {
        ICHECK(layout.as<PartialFragmentNode>())
            << "Inferred reducer layout must be a PartialFragment";
      }
      if (IsSharedBuffer(buffer)) {
        ICHECK(layout->DetectInjective()->errors.empty())
            << "Inferred shared layout must be injective: " << buffer->name;
      }
      // Do not collapse Buffer keys to data Vars: distinct alias views can
      // have different shapes and already-resolved per-view layouts.
      annotated_layout_map_.Set(buffer, layout);
    }
    return true;
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (std::string(iv->thread_tag).rfind("blockIdx.", 0) == 0)
        ownership_uniform_vars_.insert(iv->var.get());
      if (iv->thread_tag == "threadIdx.x") {
        thread_binding_ = iv;
        if (!region_thread_scope_stack_.empty()) {
          region_thread_scope_stack_.back().thread_var = iv;
          region_thread_scope_stack_.back().thread_bounds =
              Range::FromMinExtent(make_zero(op->value.dtype()), op->value);
        }
      }
    }
    IRVisitorWithAnalyzer::VisitStmt_(op);
  }

  void VisitStmt_(const BindNode *op) final {
    // Record Bind variable to its bound expression.
    // This enables tracking fragment buffer accesses through Bind values.
    bind_var_to_expr_.Set(op->var, op->value);
    IRVisitorWithAnalyzer::VisitStmt_(op);
  }

  // Helper: recursively collect fragment buffers from an expression,
  // following Bind value chains.
  void CollectFragmentBuffersFromExpr(const PrimExpr &expr) {
    PostOrderVisit(expr, [this](const ObjectRef &node) {
      if (auto bl = node.as<BufferLoadNode>()) {
        if (IsFragmentBuffer(bl->buffer)) {
          addToUseList(bl->buffer);
        }
      } else if (auto var_node = node.as<VarNode>()) {
        auto var = GetRef<Var>(var_node);
        if (bind_var_to_expr_.count(var)) {
          CollectFragmentBuffersFromExpr(bind_var_to_expr_[var]);
        }
      }
    });
  }

  Range CurrentThreadBounds() const {
    if (!region_thread_scope_stack_.empty()) {
      return region_thread_scope_stack_.back().thread_bounds;
    }
    return ComputeThreadBounds(thread_binding_, analyzer_);
  }

  // Logical thread index for the current collection point: the real
  // threadIdx.x Var when a thread_extent binding exists, otherwise constant
  // 0 (e.g. CPU serial launch). Never an unbound synthetic Var.
  PrimExpr CurrentThreadIndex() const {
    // Inside a SIMT_VF region the active thread var comes from that region's
    // own thread_extent binding rather than the enclosing kernel's.
    if (!region_thread_scope_stack_.empty()) {
      return region_thread_scope_stack_.back().thread_var->var;
    }
    if (thread_binding_.defined()) {
      return thread_binding_->var;
    }
    return IntImm(DataType::Int(32), 0);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    // Collect buffer from BufferLoad
    if (op->buffer.defined() && op->buffer->data.defined()) {
      if (buffer_data_to_buffers_.count(op->buffer->data)) {
        // Check if this buffer is already in the list
        auto buffers = buffer_data_to_buffers_[op->buffer->data];
        bool found = false;
        for (const auto &buf : buffers) {
          if (buf.same_as(op->buffer)) {
            found = true;
            break;
          }
        }
        if (!found) {
          buffers.push_back(op->buffer);
          buffer_data_to_buffers_.Set(op->buffer->data, buffers);
          DLOG(INFO) << "[AscendLayoutInference] BufferLoad: added buffer "
                     << op->buffer << " buffer.get() = " << op->buffer.get()
                     << " data = " << op->buffer->data.get();
        }
      } else {
        buffer_data_to_buffers_.Set(op->buffer->data, {op->buffer});
        DLOG(INFO) << "[AscendLayoutInference] BufferLoad: new buffer "
                   << op->buffer << " buffer.get() = " << op->buffer.get()
                   << " data = " << op->buffer->data.get();
      }
    }
    IRVisitorWithAnalyzer::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    // Collect buffer from BufferStore
    if (op->buffer.defined() && op->buffer->data.defined()) {
      if (buffer_data_to_buffers_.count(op->buffer->data)) {
        // Check if this buffer is already in the list
        auto buffers = buffer_data_to_buffers_[op->buffer->data];
        bool found = false;
        for (const auto &buf : buffers) {
          if (buf.same_as(op->buffer)) {
            found = true;
            break;
          }
        }
        if (!found) {
          buffers.push_back(op->buffer);
          buffer_data_to_buffers_.Set(op->buffer->data, buffers);
          DLOG(INFO) << "[AscendLayoutInference] BufferStore: added buffer "
                     << op->buffer << " buffer.get() = " << op->buffer.get()
                     << " data = " << op->buffer->data.get();
        }
      } else {
        buffer_data_to_buffers_.Set(op->buffer->data, {op->buffer});
        DLOG(INFO) << "[AscendLayoutInference] BufferStore: new buffer "
                   << op->buffer << " buffer.get() = " << op->buffer.get()
                   << " data = " << op->buffer->data.get();
      }
    }
    IRVisitorWithAnalyzer::VisitStmt_(op);
  }

  // Compute floating fragment buffers after collection is done.
  //
  // A "floating" fragment buffer is one that has accesses outside of any
  // TileOp (Copy, Gemm, Reduce, Parallel, etc.). For example:
  //
  //   T.copy(BlockMask[by, :], block_mask_f)  // block_mask_f accessed IN
  //   TileOp for i in T.Pipelined(N_S):
  //       if block_mask_f[i] >= 0:           // block_mask_f accessed OUTSIDE
  //       TileOp (floating!)
  //           T.copy(A[...], A_shared)
  //
  // In this example, `block_mask_f[i]` in the if-condition is a "floating"
  // access because it's not inside any TileOp. Such buffers need special
  // handling: they must be fully replicated across all threads since the
  // access pattern cannot be inferred from TileOp semantics.
  //
  // This function identifies these buffers by:
  // 1. Collecting all IR nodes that are inside TileOps (from infer_list_stmt_)
  // 2. Scanning the entire function body for fragment buffer accesses
  // 3. Any access not inside a TileOp means the buffer is "floating"
  // 4. Recording the thread_bounds at the point of each floating access
  void ComputeFloatingFragmentBuffers(const Stmt &func_body) {
    // Step 1: Collect all nodes that are inside TileOps
    std::unordered_set<const Object *> nodes_in_tileops;
    for (const auto &stmt : infer_list_stmt_) {
      PostOrderVisit(stmt, [&](const ObjectRef &node) {
        nodes_in_tileops.insert(node.get());
      });
    }

    // Step 2: Use a visitor to scan for floating accesses while tracking thread
    // context
    class FloatingBufferCollector : public IRVisitorWithAnalyzer {
    public:
      FloatingBufferCollector(
          const std::unordered_set<const Object *> &nodes_in_tileops,
          std::unordered_map<Buffer, Range, ObjectPtrHash, ObjectPtrEqual>
              &floating_buffers)
          : nodes_in_tileops_(nodes_in_tileops),
            floating_buffers_(floating_buffers) {}

      void VisitStmt_(const AttrStmtNode *op) final {
        if (op->attr_key == tirx::attr::thread_extent) {
          IterVar iv = Downcast<IterVar>(op->node);
          if (iv->thread_tag == "threadIdx.x") {
            thread_var_ = iv;
          }
        }
        IRVisitorWithAnalyzer::VisitStmt_(op);
      }

      void VisitExpr_(const BufferLoadNode *op) final {
        CheckFloatingAccess(op->buffer, op);
        IRVisitorWithAnalyzer::VisitExpr_(op);
      }

      void VisitStmt_(const BufferStoreNode *op) final {
        CheckFloatingAccess(op->buffer, op);
        IRVisitorWithAnalyzer::VisitStmt_(op);
      }

    private:
      void CheckFloatingAccess(const Buffer &buffer, const Object *node) {
        if (!IsFragmentBuffer(buffer))
          return;
        if (nodes_in_tileops_.find(node) != nodes_in_tileops_.end())
          return;
        // This is a floating access - record buffer with current thread_bounds
        if (floating_buffers_.find(buffer) != floating_buffers_.end())
          return; // Already recorded
        floating_buffers_[buffer] = CurrentThreadBounds();
      }

      Range CurrentThreadBounds() const {
        return ComputeThreadBounds(thread_var_, analyzer_);
      }

      const std::unordered_set<const Object *> &nodes_in_tileops_;
      std::unordered_map<Buffer, Range, ObjectPtrHash, ObjectPtrEqual>
          &floating_buffers_;
      IterVar thread_var_;
    };

    FloatingBufferCollector collector(nodes_in_tileops,
                                      floating_fragment_buffers_);
    collector(func_body);

    // Debug log floating fragment buffers
    if (!floating_fragment_buffers_.empty()) {
      DLOG(INFO)
          << "Floating fragment buffers (have accesses outside TileOps):";
      for (const auto &[buffer, thread_bounds] : floating_fragment_buffers_) {
        DLOG(INFO) << "    " << buffer
                   << " with thread_bounds: " << thread_bounds;
      }
    }
  }

  Map<Var, Array<Buffer>> buffer_data_to_buffers_;
  // Map from Bind variable to its bound expression
  Map<Var, PrimExpr> bind_var_to_expr_;
  std::vector<ObjectRef> infer_list_stmt_;
  std::vector<TileOperator> infer_list_;
  // Fragment buffers that have accesses outside of TileOps.
  // These "floating" buffers need fully replicated layouts since their
  // access patterns cannot be inferred from TileOp semantics.
  // Maps buffer -> thread_bounds at the point of floating access.
  // See ComputeFloatingFragmentBuffers() for detailed explanation.
  std::unordered_map<Buffer, Range, ObjectPtrHash, ObjectPtrEqual>
      floating_fragment_buffers_;
  std::unordered_map<Buffer, std::vector<int>, ObjectPtrHash, ObjectPtrEqual>
      use_list_;
  // One reducer_update site inside a parallel nest: the infer_list_ index of
  // the enclosing ParallelOp plus the update's logical indices and
  // contribution expression. Assembled into ReducerUpdateSiteHints — reading
  // the CURRENT op object's loop layout through infer_list_ — every time a
  // FinalizeReducerV2Op runs InferLayout, so finalize can steer an
  // unconstrained dst toward the reduction's natural placement.
  struct ReducerUpdateSiteRecord {
    int infer_idx;
    Array<PrimExpr> indices;
    PrimExpr value;
  };
  // reducer data Var -> its update sites, in program order.
  std::unordered_map<const VarNode *, std::vector<ReducerUpdateSiteRecord>>
      reducer_update_sites_;
  // All reducer dst-steering knowledge, behind one interface (see the class
  // comment). Populated once in Run(), consulted at the commit point and by
  // the free-mode attempt runner.
  ReducerDstSteering steering_;
  // Per-op list of buffers it touches (fragment scope), used for prioritization
  std::unordered_map<int, std::vector<Buffer>> op_touched_buffers_;
  // Real threadIdx.x binding of the enclosing thread_extent scope, when one
  // exists. Stays undefined for targets without thread bindings (e.g. CPU),
  // where the logical thread index is the constant 0 and thread bounds are
  // [0, 1) — no synthetic fallback Var is ever created.
  IterVar thread_binding_;
  std::vector<RegionThreadScope> region_thread_scope_stack_;
  std::vector<PrimExpr> thread_index_vec_;
  std::vector<Range> thread_bounds_vec_;
  std::vector<std::unique_ptr<arith::Analyzer>> analyzer_vec_;
  L0SFBindings l0_sf_bindings_;
  Target target_;
  std::vector<Buffer> padding_allocations_;
  bool padding_dma_versioned_{false};
  std::unordered_set<const VarNode *> ownership_unknown_uses_;
  std::unordered_set<const VarNode *> ownership_uniform_vars_;
  std::unordered_set<int> ownership_excluded_ops_;
  std::unordered_set<int> ownership_simt_copies_;
  std::vector<For> ownership_loop_stack_;
  std::vector<std::vector<For>> ownership_outer_loops_;
  bool ownership_simple_scope_{true};
  std::unordered_set<const ForNode *> simt_loops_;
  LayoutMap annotated_layout_map_;

  std::vector<TileOperator> BackupInferList() {
    std::vector<TileOperator> back_infer_list;
    back_infer_list.reserve(infer_list_.size());
    for (auto &&p : infer_list_) {
      back_infer_list.push_back(p->Clone());
    }
    return back_infer_list;
  }

  struct OwnershipCandidate {
    const ParallelOpNode *loop;
    Fragment layout;
    bool requires_padding_guard;
  };

  // Adapt a trial to the existing ParallelOp annotation input within one
  // inference call. Restore the original metadata on success or conflict;
  // only the solved layout may survive the attempt. Keep this bridge local to
  // Ascend rather than extending the shared inference API for one consumer.
  class ScopedOwnershipCandidate {
  public:
    explicit ScopedOwnershipCandidate(
        const std::optional<OwnershipCandidate> &candidate)
        : loop_(candidate ? candidate->loop : nullptr) {
      if (!loop_)
        return;
      saved_layout_ = loop_->annotated_layout_unbound_;
      saved_padding_ = loop_->annotated_requires_padding_guard_;
      loop_->annotated_layout_unbound_ = candidate->layout;
      loop_->annotated_requires_padding_guard_ =
          candidate->requires_padding_guard;
    }
    ~ScopedOwnershipCandidate() {
      if (!loop_)
        return;
      loop_->annotated_layout_unbound_ = saved_layout_;
      loop_->annotated_requires_padding_guard_ = saved_padding_;
    }
    ScopedOwnershipCandidate(const ScopedOwnershipCandidate &) = delete;
    ScopedOwnershipCandidate &
    operator=(const ScopedOwnershipCandidate &) = delete;

  private:
    const ParallelOpNode *loop_;
    Optional<Fragment> saved_layout_;
    bool saved_padding_{false};
  };

  // Candidate construction is part of the transformation, not the cost model.
  // Ownership width can exceed the eventual machine vector width; normal
  // lowering may scalarize the accesses while retaining this partition.
  std::optional<OwnershipCandidate> MakeOwnershipCandidate(int member,
                                                           int width) {
    const auto *loop = infer_list_[member].as<ParallelOpNode>();
    if (width <= 0 || !loop || loop->GetLoopLayout().defined() ||
        loop->annotated_layout_unbound_.defined())
      return std::nullopt;
    const auto &threads = thread_bounds_vec_[member];
    arith::Analyzer analyzer;
    PrimExpr total = IntImm(DataType::Int(64), 1);
    for (const auto &iv : loop->GetLoopVars())
      total = total * cast(DataType::Int(64), iv->dom->extent);
    PrimExpr count = cast(DataType::Int(64), threads->extent);
    bool padded = loop->GetIndiceMap().empty();
    PrimExpr covered = padded ? ceildiv(total, count) * count : total;
    // Preserve the planner's minimum-padding policy. Fragment domains stay
    // exact; non-fragment domains may cover the final partial thread group.
    while (width > 1 &&
           !analyzer.CanProveEqual(floormod(covered, count * width), 0))
      width /= 2;
    return OwnershipCandidate{
        loop,
        PlanLoopPartition(loop->GetRoot(),
                          static_cast<size_t>(*as_const_int(threads->extent)),
                          width),
        padded};
  }

  // One complete free-mode attempt over `members`: seed pre-owned layouts
  // (used by the wide fallback), solve `attempt_root` first, propagate
  // breadth-first, then run the remaining members in program order. A
  // finalize that runs before its update nests are solved stays silent; the
  // reducer-edge wake in RunInferStep re-enqueues it the moment a site nest
  // solves (see ReducerDstSteering::FinalizesAwaitingSite), so every
  // completed attempt carries the verdict layout on its reserved dsts.
  // Returns the scored snapshot, or nullopt when the attempt dies on a
  // layout conflict. infer_list_ is restored to its entry state either way.
  struct AttemptOutcome {
    std::vector<TileOperator> infer_list;
    LayoutMap layout_map;
    AttemptCost cost;
  };
  std::optional<AttemptOutcome>
  RunOneAttempt(int attempt_root, const std::vector<int> &members,
                const LayoutMap &base_layout_map,
                const LayoutMap &strict_layout_map,
                const std::vector<std::pair<Buffer, Fragment>> &seed_layouts,
                const LayoutCostModel &cost_model,
                int candidate_vector_size_limit = 0, int ownership_width = 0) {
    auto back_infer_list = BackupInferList();
    LayoutMap tmp_layout_map = base_layout_map;
    // A failed attempt can leave pending propagation work. Keep both the
    // queue and its membership flags local so no later attempt inherits it.
    std::deque<int> q;
    std::vector<bool> in_queue(infer_list_.size(), false);
    for (const auto &[buffer, fragment] : seed_layouts) {
      if (!tmp_layout_map.count(buffer)) {
        tmp_layout_map.Set(buffer, fragment);
      }
    }
    bool ok = true;
    std::string failure;
    try {
      auto infer_member = [&](int member, int vector_limit) {
        {
          ScopedOwnershipCandidate candidate(
              MakeOwnershipCandidate(member, ownership_width));
          RunInferStep(member, InferLevel::kFree, true, tmp_layout_map,
                       strict_layout_map, q, in_queue, vector_limit);
        }
        FinishInferQueue(InferLevel::kFree, tmp_layout_map, strict_layout_map,
                         q, in_queue);
      };
      infer_member(attempt_root, candidate_vector_size_limit);
      for (int other : members)
        if (other != attempt_root)
          infer_member(other, 0);
    } catch (const LayoutConflictException &e) {
      ok = false;
      failure = e.what();
    } catch (const NormalizeIterException &e) {
      ok = false;
      failure = e.what();
    } catch (const LoopLayoutInjectiveException &e) {
      ok = false;
      failure = e.what();
    }
    std::optional<AttemptOutcome> outcome;
    if (ok) {
      AttemptCost cost = cost_model.Score(members, infer_list_, tmp_layout_map);
      outcome =
          AttemptOutcome{BackupInferList(), std::move(tmp_layout_map), cost};
    } else {
      DLOG(INFO) << "[InferInFreeMode] attempt root " << attempt_root
                 << " discarded: " << failure;
    }
    infer_list_ = std::move(back_infer_list);
    return outcome;
  }

  // Fragment edges drive inference. Shared-storage edges additionally gate
  // ownership changes, without changing the inference propagation graph.
  std::unordered_set<int>
  FindOwnershipEligibleOps(UnionFind<int> ownership_uf) {
    std::unordered_set<int> ownership_eligible;
    std::unordered_map<const VarNode *, int> first_user;
    // 建立空结果集合，一个底层存储 data 对应的第一个使用它的算子编号

    for (int i = 0; i < infer_list_stmt_.size(); ++i) { // 遍历每个算子的IR
      PostOrderVisit(infer_list_stmt_[i], [&](const ObjectRef &node) {
        const VarNode *data = nullptr;
        if (const auto *load = node.as<BufferLoadNode>())
          data = load->buffer->data.get();
        if (const auto *store = node.as<BufferStoreNode>())
          data = store->buffer->data.get();
        if (const auto *var = node.as<VarNode>(); var && var->dtype.is_handle())
          data = var; // handle类型的 Var
        if (data) {
          auto [it, inserted] = first_user.emplace(data, i);
          // it 指向对应key的迭代器，inserted表示是否插入成功
          if (!inserted) // 插入失败，说明已经有算子使用了这个底层存储 data
            ownership_uf.Union(it->second, i); // 将两个算子关联起来
        }
      });
    }
    std::unordered_map<int, std::vector<int>> ownership_groups;
    for (int i = 0; i < infer_list_.size(); ++i)
      ownership_groups[ownership_uf.Find(i)].push_back(i);
    for (const auto &[group, ops] : ownership_groups) {
      if (CanChangeUbOwnership(ops)) // 逐组做合法性检查2：
        ownership_eligible.insert(ops.begin(), ops.end());
    }
    return ownership_eligible;
  }

  // Bound the search by the solved per-thread work, not by machine vector
  // width. Candidate enumeration and minimum-padding rules belong to inference.
  int MaxOwnershipWidth(const std::vector<int> &members,
                        const std::vector<TileOperator> &native_ops) const {
    int max_width = 1;
    for (int member : members) {
      const auto *loop = native_ops[member].as<ParallelOpNode>();
      if (!loop)
        continue;
      arith::Analyzer analyzer;
      PrimExpr slots = 1;
      for (const auto &extent : loop->GetLoopLayout()->OutputShape())
        slots = slots * extent; // 初始化局部槽位数，OutputShape() 表示线程内索引空间的形状
      slots = analyzer.Simplify(slots);
      // 化简乘积表达式，例如将 2 * 4 化简成整数 8
      if (const auto *count = slots.as<IntImmNode>()) {
        // 只有结果是编译期整数常量时，才可以扩大max_width
        int width = 1;
        while (width <= count->value / 2 &&
               width <= std::numeric_limits<int>::max() / 2) // 防止 int 溢出
          width *= 2;
        max_width = std::max(max_width, width);
      }
    }
    return max_width;
  }

  struct OwnershipSelection {
    AttemptOutcome outcome;
    int root;
  };

  std::optional<OwnershipSelection> TryImproveUbOwnership(
      const std::vector<int> &members, const LayoutMap &layout_map,
      const LayoutMap &strict_layout_map,
      const std::vector<TileOperator> &native_ops,
      const LayoutMap &native_layouts, const LayoutCostModel &cost_model) {
    // 定义一个评分函数，评价SIMT UB访问
    auto analyze = [&](const std::vector<TileOperator> &ops,
                       const LayoutMap &layouts) {
      return costmodel::simtvf::AnalyzeOwnershipEffect(
          ops, members, thread_bounds_vec_, layouts, ownership_outer_loops_);
    };
    auto best_effect = analyze(native_ops, native_layouts);
    // 评价原始方案，作为比较基线
    RecordLayoutDiagnostic("ownership_before", members.front(), native_layouts,
                           best_effect);
                           // 记录优化前的诊断信息
    // Unknown costs cannot justify changing the native plan. The model owns
    // latency composition and comparison; this pass owns attempts and adoption.
    if (!best_effect)
      return std::nullopt; // 原始方案无法分析，停止优化
    // A regular cross-row stride does not prohibit legal redistribution.
    // Evaluate ownership candidates before searching physical padding.
    std::optional<OwnershipSelection> best;
    int max_width = MaxOwnershipWidth(members, native_ops);
    // 确定候选宽度上限，每个线程的slot数以内的最大的2的幂次方 
    for (int width = 1;; width *= 2) {
      for (int root : members) {
        if (!infer_list_[root].as<ParallelOpNode>())
          continue;
        auto outcome =
            RunOneAttempt(root, members, layout_map, strict_layout_map,
                          /*seed_layouts=*/{}, cost_model,
                          /*candidate_vector_size_limit=*/0, width);
        if (!outcome)
          continue;
        auto effect = analyze(outcome->infer_list, outcome->layout_map);
        if (effect &&
            costmodel::simtvf::IsBetterOwnership(*effect, *best_effect)) {
          best_effect = std::move(effect);
          best = OwnershipSelection{std::move(*outcome), root};
        }
      }
      if (width == max_width)
        break;
    }
    RecordLayoutDiagnostic("ownership_after", members.front(),
                           best ? best->outcome.layout_map : native_layouts,
                           best_effect);
    DLOG(INFO) << "[UB ownership] estimated_latency="
               << *best_effect->ub_access.estimated_latency
               << " requests=" << best_effect->ub_access.requests
               << " entries=" << best_effect->ub_access.entries
               << " partial=" << best_effect->ub_access.partial;
    return best;
  }

  void InferInFreeMode(LayoutMap &layout_map,
                       const LayoutMap &strict_layout_map) {

    DLOG(INFO) << "Enforced layout maps:" << '\n';
    for (auto &&[k, v] : layout_map) {
      DLOG(INFO) << "    " << k << ": " << v->DebugOutput() << '\n';
    }
    DLOG(INFO) << '\n';

    // Group operators into connected components
    UnionFind<int> uf;
    // 基于 相同 Buffer 对象进行合并
    for (int i = 0; i < infer_list_.size(); i++) {
      uf.MakeSet(i);
    }
    for (const auto &[buffer, infer_indices] : use_list_) {
      if (infer_indices.empty())
        continue;

      // Union all infer_list_ indices that share the same Buffer object
      int first_idx = infer_indices[0];
      for (size_t i = 1; i < infer_indices.size(); i++) {
        uf.Union(first_idx, infer_indices[i]);
      }
    }
    // Additionally, union across buffers that share the same underlying
    // buffer->data (Var). This handles cases like reshape where multiple
    // Buffer objects alias the same storage.
    // 根据 相同底层数据变量（data Var） 合并算子
    for (const auto &[var, buffers] : buffer_data_to_buffers_) {
      std::vector<int> merged;
      for (const auto &buf : buffers) {
        auto it = use_list_.find(buf);
        if (it != use_list_.end()) {
          const auto &vec = it->second;
          merged.insert(merged.end(), vec.begin(), vec.end());
        }
      }
      if (merged.size() > 1) {
        std::sort(merged.begin(), merged.end());
        merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
        int first = merged[0];
        for (size_t i = 1; i < merged.size(); ++i) {
          uf.Union(first, merged[i]);
        }
      }
    }
    auto ownership_eligible = FindOwnershipEligibleOps(uf);
    // unordered_set<int> 保存允许尝试 Ownership 优化的算子编号
    // uf 是并查集，表示哪些算子已经有关联，需要一起推导布局
    // 在这里做了合法性检查2

    // (An epoch's update nests and its init/finalize ops now share the
    // reducer buffer in use_list_, so the union above already links them.)

    std::unordered_map<int, std::vector<int>> components;
    // 建立并查集代表编号 和 该组的算子编号列表 的映射
    for (int i = 0; i < infer_list_.size(); i++) { // 算子列表
      int root = uf.Find(i);
      components[root].push_back(i);
    }
    // 例如 components[0] = [0, 1, 2]； components[3] = [3, 4]

    // Create a map from root to buffers
    std::unordered_map<int, std::vector<Buffer>> components_buffers;
    // 建立并查集代表编号 和 该组的 Buffer 列表 的映射
    for (const auto &[buffer, infer_indices] : use_list_) {
      int root = uf.Find(infer_indices[0]);
      components_buffers[root].push_back(buffer);
    }
    // Keep components_buffers for debug purpose
    (void)components_buffers; // 显式使用了该变量，避免未使用警告

    // For each component, try each op as root, and determine the least
    // replicated one
    // 创建成本模型
    std::unique_ptr<LayoutCostModel> cost_model =
        LayoutCostModel::Create(tl_config::LayoutCostModelName(), target_);
    DLOG(INFO) << "[InferInFreeMode] cost model: " << cost_model->Name();
    for (auto &&[root, members] : components) {
      DLOG(INFO) << "======================= processing component " << root
                 << '\n';
      std::vector<TileOperator> best_infer_list; // 最佳算子布局状态
      LayoutMap best_layout_map; // 最佳buffer布局映射
      AttemptCost best_cost; // 最佳普通映射成本
      bool has_best = false;
      int best_infer_root = -1;

      auto adopt = [&](AttemptOutcome &&outcome, int attempt_root) {
        best_infer_list = std::move(outcome.infer_list);
        best_layout_map = std::move(outcome.layout_map);
        best_cost = outcome.cost;
        has_best = true;
        best_infer_root = attempt_root;
      }; // 保存一个当前最佳方案

      // Try the native plan first, then a scalar alternative at eligible
      // reducer roots. Scalar ownership can avoid replicated accumulator
      // slots; the existing cost model decides whether that is worthwhile.
      for (int attempt_infer_root : members) { // 依次让算子列表中的每个算子作为根节点尝试布局推导
        const auto *loop = infer_list_[attempt_infer_root].as<ParallelOpNode>();
        // 判断是否是 ParallelOp，不是则为空
        bool try_scalar =
            cost_model->ExploreReducerScalarLayouts() && loop &&
            loop->HasReducerUpdates() && !loop->GetLoopLayout().defined() &&
            !loop->annotated_layout_unbound_.defined() &&
            !loop->GetRoot()->annotations.count(attr::kCoalescedWidth);
        for (int candidate_vector_size_limit : {0, 1}) { // 0 不额外限制向量宽度；1 将候选向量宽度限制为1
          if (candidate_vector_size_limit != 0 && !try_scalar) {
            continue;
          }
          DLOG(INFO) << "----------------------- try root "
                     << attempt_infer_root << " members " << members.size()
                     << " candidate_vector_size_limit="
                     << candidate_vector_size_limit << '\n';
          auto outcome = RunOneAttempt( // 从 attempt_infer_root 开始尝试推导布局
              attempt_infer_root, members, layout_map, strict_layout_map,
              /*seed_layouts=*/{}, *cost_model, candidate_vector_size_limit);
          if (!outcome) { // 推导失败则跳过
            continue;
          }
          DLOG(INFO) << "[InferInFreeMode] attempt root " << attempt_infer_root
                     << " cost model " << cost_model->Name()
                     << " output: mem=" << outcome->cost.mem
                     << " regs=" << outcome->cost.regs;
          // Ties keep the earliest root and its native plan. The scalar
          // alternative must improve the score to replace the same root.
          if (!has_best || outcome->cost.BetterThan(best_cost) ||
              (!best_cost.BetterThan(outcome->cost) &&
               attempt_infer_root < best_infer_root)) {
            adopt(std::move(*outcome), attempt_infer_root);
          }
        }
      }
      if (!has_best) { // 所有的推导全部失败
        // Reducer-only rescue (dst-steering): the verdict can be an induced
        // narrow layout no consumer ordering can live with (e.g. a consumer
        // also reads a strict-pinned conflicting source), killing every
        // attempt. Retry once with the reserved dsts pre-seeded to the
        // universally readable wide layout — finalize stays silent (dst
        // owned) and consumers adapt, trading the narrow plan for a
        // compiling wide one. Components without reservations get no seeds
        // and fall through unchanged; a component that fails even this is a
        // genuine inference failure.
        auto seeds = // 为相关 reducer 生成较宽、普遍可读的回退布局种子
            steering_.FallbackSeeds(members, infer_list_, thread_bounds_vec_);
        if (!seeds.empty()) {
          DLOG(INFO) << "[InferInFreeMode] all attempts failed; retrying with "
                     << "wide fallback dst layouts";
          auto outcome = RunOneAttempt(members.front(), members, layout_map,
                                       strict_layout_map, seeds, *cost_model);
          if (outcome) {
            adopt(std::move(*outcome), members.front());
          }
        }
      }
      ICHECK(has_best) << "no available layout found" << '\n';
      if (enable_ub_ownership && ownership_eligible.count(members.front())) {
        // 为什么只检查 members.front()？因为前面资格是整组通过后一起加入集合；正常分量内的成员已经被纳入同一个 ownership 检查组，资格是一致的
        auto improved = TryImproveUbOwnership(
            members, layout_map, strict_layout_map, best_infer_list,
            best_layout_map, *cost_model);
        if (improved)
          adopt(std::move(improved->outcome), improved->root);
      }
      // Apply the best plan for this component
      infer_list_ = std::move(best_infer_list);
      layout_map = best_layout_map;
      DLOG(INFO) << "[InferInFreeMode] final selection: attempt root "
                 << best_infer_root << " cost model " << cost_model->Name()
                 << " output: mem=" << best_cost.mem
                 << " regs=" << best_cost.regs;
    }
    if (enable_ub_padding)
      TryImproveUbPadding(layout_map);
  }

  // Use the same SIMT UB budget as AutoSchedule (248 KiB less 32 KiB
  // thread context). Sum every allocation, including materialized versions,
  // rather than assuming lifetime reuse. Unknown sizes retain native storage.
  std::optional<int64_t> PaddingFootprint(const LayoutMap &layouts,
                                          bool aligned = true) const {
    constexpr int64_t kLimit = (248 - 32) * 1024;
    int64_t total = 0;
    for (const auto &buffer : padding_allocations_) {
      if (!is_zero(buffer->elem_offset) || !buffer->strides.empty())
        return std::nullopt;
      int64_t bytes = buffer->dtype.bytes();
      if (bytes <= 0)
        return std::nullopt;
      auto shape = layouts.count(buffer) ? layouts[buffer]->OutputShape()
                                         : buffer->shape;
      for (const auto &extent : shape) {
        const auto *size = extent.as<IntImmNode>();
        if (!size || size->value <= 0 || size->value > kLimit / bytes)
          return std::nullopt;
        bytes *= size->value;
      }
      int64_t original_bytes = buffer->dtype.bytes();
      for (const auto &extent : buffer->shape) {
        const auto *size = extent.as<IntImmNode>();
        if (!size || size->value <= 0 || size->value > kLimit / original_bytes)
          return std::nullopt;
        original_bytes *= size->value;
      }
      // Existing layouts may describe a repeated sub-tile; lowering reserves
      // its replicas as well. Never undercount the original storage footprint.
      bytes = std::max(bytes, original_bytes);
      // The standard Ascend pipeline calls MergeUBAllocations(align_bytes=32).
      // Ordinary UB (shared/shared.dyn) has no stronger scope alignment in
      // merge_ub_common.h. That planner aligns allocation starts and the arena
      // end, and may reuse alias-compatible buffers. Sum rounded sizes here
      // as a conservative no-reuse estimate, not the final arena footprint.
      // buffer->data_alignment is not used by that allocation planner.
      constexpr int64_t alignment = 32;
      total +=
          aligned ? ((bytes + alignment - 1) / alignment) * alignment : bytes;
      if (total > kLimit)
        return std::nullopt;
    }
    return total;
  }

  // Physical padding never reruns inference or changes the solved fragment,
  // reducer or loop ownership. Unsupported operators may remain in a component
  // only when they provably do not touch the storage being padded.
  bool IsPaddingScoredOp(int member) const {
    const auto *loop = infer_list_[member].as<ParallelOpNode>();
    if (const auto *copy = infer_list_[member].as<CopyNode>()) {
      if (!ownership_simt_copies_.count(member))
        return false;
      loop = copy->par_op_.get();
    }
    return loop && !loop->HasReducerUpdates() &&
           loop->GetLoopLayout().defined();
  }

  bool PaddingOpTouches(int member, const Buffer &buffer) const {
    bool touches = false;
    PostOrderVisit(infer_list_stmt_[member], [&](const ObjectRef &node) {
      if (const auto *load = node.as<BufferLoadNode>())
        touches |= load->buffer->data.same_as(buffer->data);
      if (const auto *store = node.as<BufferStoreNode>())
        touches |= store->buffer->data.same_as(buffer->data);
      if (const auto *var = node.as<VarNode>())
        touches |= var == buffer->data.get();
    });
    return touches;
  }

  bool IsPaddingGmUbCopy(int member) const {
    const auto *copy = infer_list_[member].as<CopyNode>();
    if (!copy || ownership_simt_copies_.count(member))
      return false;
    auto ub = [](const Buffer &buffer) {
      return buffer.scope() == "shared" || buffer.scope() == "shared.dyn";
    };
    return (copy->src.scope() == "global" && ub(copy->dst)) ||
           (ub(copy->src) && copy->dst.scope() == "global");
  }

  bool CanChangeUbPadding(const std::vector<int> &members) {
    for (int member : members) {
      if (ownership_excluded_ops_.count(member))
        return false;
      const auto *copy = infer_list_[member].as<CopyNode>();
      if (copy && !ownership_simt_copies_.count(member)) {
        // GM<->UB may touch the candidate and needs the existing argument
        // checks plus per-candidate descriptor validation. Other directions,
        // e.g. L0C->UB, are permitted only as unchanged operations: the later
        // storage-isolation check rejects any candidate that they touch.
        if (IsPaddingGmUbCopy(member) && !CanChangeUbOwnership({member}, false))
          return false;
        continue;
      }
      if (!IsPaddingScoredOp(member))
        continue; // Candidate-specific storage isolation is checked below.
      const auto *loop = infer_list_[member].as<ParallelOpNode>();
      if (copy) {
        loop = copy->par_op_.get();
        if (!copy->annotations.empty() || copy->dst_block.defined() ||
            copy->src->dtype != copy->dst->dtype ||
            (!IsFragmentBuffer(copy->src) && !IsFragmentBuffer(copy->dst)))
          return false;
        // Unlike ownership, preserve the already inferred partial-copy plan.
        // Constant extents and uniform offsets are required; actual offsets
        // are evaluated over every enclosing serial phase by the cost model.
        for (const auto &ranges : {copy->src_range, copy->dst_range})
          for (const auto &range : ranges) {
            const auto *size = range->extent.as<IntImmNode>();
            if (!size || size->value <= 0 ||
                !IsOwnershipUniformExpr(range->min,
                                        ownership_outer_loops_[member]))
              return false;
          }
      } else if (!simt_loops_.count(loop->GetRoot().get())) {
        return false;
      }
      const auto *threads = thread_bounds_vec_[member]->extent.as<IntImmNode>();
      if (!threads || threads->value <= 0)
        return false;
      for (const auto &var : loop->GetLoopVars()) {
        const auto *size = var->dom->extent.as<IntImmNode>();
        if (!size || size->value <= 0 || !is_zero(var->dom->min))
          return false;
      }
      bool legal = true;
      auto access = [&](const Buffer &buffer, const Array<PrimExpr> &indices) {
        if (buffer->dtype.lanes() != 1 || buffer->dtype.bits() < 8 ||
            indices.size() != buffer->shape.size())
          legal = false;
        // Fragment layouts are immutable here, including user annotations.
        if (!IsFragmentBuffer(buffer) && !CanChangeBufferOwnership(buffer))
          legal = false;
        for (const auto &index : indices)
          PostOrderVisit(index, [&](const ObjectRef &node) {
            if (node.as<BufferLoadNode>() || node.as<CallNode>())
              legal = false;
          });
      };
      PostOrderVisit(loop->GetRoot(), [&](const ObjectRef &node) {
        if (const auto *load = node.as<BufferLoadNode>())
          access(load->buffer, load->indices);
        if (const auto *store = node.as<BufferStoreNode>())
          access(store->buffer, store->indices);
        if (node.as<CallNode>())
          legal = false;
        if (node.as<StmtNode>() && !node.as<ForNode>() &&
            !node.as<BufferStoreNode>() && !node.as<SeqStmtNode>())
            // 语句节点必须是 For、BufferStore 或 SeqStmt，否则不合法 #1
          legal = false;
        if (const auto *nested = node.as<ForNode>();
            nested && nested->kind != ForKind::kParallel)
            // for 循环必须是没有额外注解的 Parallel 循环，否则不合法 #1
          legal = false;
      });
      if (!legal)
        return false;
    }
    return true;
  }

  void TryImproveUbPadding(LayoutMap &layouts) { // 输入是已经选定的Buffer布局表，这里可以修改
    // Cover the whole storage/fragment component. Score supported SIMT users;
    // candidate-specific isolation proves that omitted operators are unchanged.
    // Do not change the solved ownership here.
    UnionFind<int> uf;
    std::unordered_map<const VarNode *, int> first_user;
    // 某块底层存储第一次被哪个算子使用
    for (int i = 0; i < infer_list_.size(); ++i) {
      uf.MakeSet(i); // 每个算子独立作为一个集合
      PostOrderVisit(infer_list_stmt_[i], [&](const ObjectRef &node) {
        // 遍历当前算子的原始IR，寻找底层存储
        const VarNode *data = nullptr;
        if (const auto *load = node.as<BufferLoadNode>())
          data = load->buffer->data.get();
        if (const auto *store = node.as<BufferStoreNode>())
          data = store->buffer->data.get();
        if (const auto *var = node.as<VarNode>(); var && var->dtype.is_handle())
          data = var;
        if (data) {
          auto [it, inserted] = first_user.emplace(data, i);
          // 尝试插入，如果从未插入过data，则插入成功，it指向新插入的元素，inserted为true
          if (!inserted) // 如果同一存储被其他算子使用过，则将两个算子合并为一个集合
            uf.Union(i, it->second);
        }
      });
    }
    std::unordered_map<int, std::vector<int>> components;
    for (int i = 0; i < infer_list_.size(); ++i)
      components[uf.Find(i)].push_back(i);
    for (const auto &[root, members] : components) {
      if (!CanChangeUbPadding(members)) // 检查当前集合的所有算子是否都可以尝试 padding 优化
        continue;
      std::vector<int> scored;
      for (int member : members)
        if (IsPaddingScoredOp(member))
          scored.push_back(member); // scored：模型支持并实际计入比较的 SIMT 算子?1
      if (scored.empty())
        continue;
      std::vector<costmodel::simtvf::SimtUbStride> strides;
      auto best = costmodel::simtvf::AnalyzeOwnershipEffect(
          infer_list_, scored, thread_bounds_vec_, layouts,
          ownership_outer_loops_, &strides, true); // 1 建立一个基线 2 将相邻活跃 lane 之间的规则地址步长保存到 strides（元素数表示）
          // true表示：在外层索引变化影响访问时，允许逐阶段枚举实际地址
      RecordLayoutDiagnostic("padding_before", root, layouts, best);
      if (!best) {
        RecordLayoutDiagnostic("padding_skipped", root, layouts, best, Buffer(),
                               0, "unknown_baseline_cost");
        continue; // 成本未知直接跳过
      }
      if (strides.empty()) // 实际也跳过
        RecordLayoutDiagnostic("padding_skipped", root, layouts, best, Buffer(),
                               0, "no_regular_active_lane_stride");
      const LayoutMap unpadded = layouts; // 改变之前的布局
      std::vector<std::pair<const BufferNode *, int64_t>> tried;
      std::vector<std::pair<const BufferNode *, int64_t>> seen_hints;
      // 两张去重表 seen_hints: 观察到的步长 tried: 候选周期=步长*n
      for (const auto &stride : strides) {
        const Buffer &buffer = stride.buffer; // 取出准备修改的 Buffer
        auto hint = std::make_pair(buffer.get(), stride.elements);
        if (std::find(seen_hints.begin(), seen_hints.end(), hint) !=
            seen_hints.end()) // 重复的(buffer, 步长)组合，跳过
          continue;
        seen_hints.push_back(hint);
        RecordLayoutDiagnostic("padding_stride_hint", root, layouts, best,
                               buffer, 0, "regular_active_lane_stride_found");
        // Omitted reduction/initialization/opaque operations are a common,
        // unchanged term, not a zero-cost estimate. Never pad their storage:
        // their UB/scratch lowering is not modeled by this comparison.
        bool invariant = true; // 确保未评分的算子不会受影响
        for (int member : members) {
          if (IsPaddingScoredOp(member) || IsPaddingGmUbCopy(member))
            continue;
          // 集合内的算子分为三类：支持评分的SIMT算子。GM<->UB拷贝算子。其他不支持评分的算子
          invariant &= !PaddingOpTouches(member, buffer); // ?1
        }
        if (!invariant) { // 如果未建模的算子访问了该 buffer，则跳过
          RecordLayoutDiagnostic("padding_buffer_rejected", root, layouts, best,
                                 buffer, 0,
                                 "unmodeled_operator_accesses_storage");
          continue;
        }
        // 检查目标 Buffer 是否满足 padding 的要求
        const char *rejection = nullptr;
        if (buffer->shape.size() < 2) // 至少是二维的 Buffer 才能做 padding
          rejection = "buffer_rank_less_than_two";
        else if (unpadded.count(buffer)) // padding 前已经有物理布局
          rejection = "existing_physical_layout";
        else if (!CanChangeBufferOwnership(buffer)) // 不能修改 buffer 的布局
          rejection = "unsupported_metadata_alias_annotation_or_unknown_use";
        else if (!buffer->strides.empty() || !is_zero(buffer->elem_offset)) // 有显式的 strides 或者 elem_offset 不为0
          rejection = "non_dense_or_nonzero_offset";
        else if (std::none_of(
                     padding_allocations_.begin(), padding_allocations_.end(),
                     [&](const Buffer &b) { return b.same_as(buffer); }))
                     // 不在 padding_allocations_ 中
          rejection = "buffer_not_in_padding_allocations";
        if (rejection) {
          RecordLayoutDiagnostic("padding_buffer_rejected", root, layouts, best,
                                 buffer, 0, rejection);
          continue;
        }
        int64_t columns = buffer->shape.back().as<IntImmNode>()->value;
        if (columns <= 0 || stride.elements < columns ||
            stride.elements % columns) { // 步长必须是正整数行数的倍数
          RecordLayoutDiagnostic("padding_buffer_rejected", root, layouts, best,
                                 buffer, 0,
                                 "stride_is_not_positive_whole_rows");
          continue;
        }
        int bytes = buffer->dtype.bytes(); // 检查字节数
        if (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8) {
          RecordLayoutDiagnostic("padding_buffer_rejected", root, layouts, best,
                                 buffer, 0, "unsupported_element_width");
          continue;
        }
        // Enumerate up to one warp of padding phases. Periods are multiples
        // of the observed row step, including 8*s and 16*s. Score actual
        // addresses: starting offsets and other users need not share a phase.
        for (int64_t phases = 1; phases <= 32; ++phases) {
          int64_t period = stride.elements * phases;
          auto key = std::make_pair(buffer.get(), period);
          if (std::find(tried.begin(), tried.end(), key) != tried.end())
            continue; // 如果已经存在了该 Buffer 和 周期组合，则跳过
          tried.push_back(key);
          constexpr int64_t padding = 32;
          int64_t elements = 1;
          for (const auto &extent : buffer->shape) // 不同维度的元素个数相乘，得到总元素个数
            elements *= extent.as<IntImmNode>()->value;
          if (period >= elements) { // 周期不能大于等于总元素个数，否则没有内部空洞
            RecordLayoutDiagnostic("padding_candidate", root, layouts, best,
                                   buffer, period, "rejected_no_internal_hole");
            continue;
          }
          if (!PaddingFootprint(layouts)) { // 当前布局的分配大小未知或者超出了容量约束则跳过
            // 这里的 PaddingFootprint 返回 optional，`!` 检查的是“有没有有效结果”，不是简单判断占用是否为零
            RecordLayoutDiagnostic(
                "padding_candidate", root, layouts, std::nullopt, buffer,
                period, "rejected_unknown_or_excess_baseline_capacity");
            continue;
          }
          Array<IterVar> vars;
          PrimExpr linear = 0;
          for (size_t dim = 0; dim < buffer->shape.size(); ++dim) { // 逐维度遍历
            Var index("ub_padding_i" + std::to_string(dim));
            vars.push_back(IterVar(Range::FromMinExtent(0, buffer->shape[dim]),
                                   index, IterVarType::kDataPar));
            linear = linear * buffer->shape[dim] + index;
          }
          Layout candidate(vars, {linear + floordiv(linear, Integer(period)) *
                                               Integer(padding / bytes)}); // 构造布局，物理元素偏移=逻辑元素偏移+经过的周期数*每周期padding的元素数
          if (!candidate->DetectInjective()->errors.empty()) {
            // 确保不同逻辑元素不会映射到同一个物理位置
            RecordLayoutDiagnostic("padding_candidate", root, layouts,
                                   std::nullopt, buffer, period,
                                   "rejected_noninjective");
            continue;
          }
          LayoutMap trial = layouts; // 复制当前的布局表
          trial.Set(buffer, candidate); // 只替换目标 Buffer 的布局
          if (!PaddingFootprint(trial)) { // 检查候选的 UB 分配是否可确定且不超限
            RecordLayoutDiagnostic("padding_candidate", root, trial,
                                   std::nullopt, buffer, period,
                                   "rejected_capacity_or_unknown_allocation");
            continue;
          }

          // 检查DMA
          bool dma_legal = true;
          for (int member : members) {
            const auto *copy = infer_list_[member].as<CopyNode>();
            if (!IsPaddingGmUbCopy(member))
              continue;
            bool load = copy->dst.same_as(buffer);
            if (!load && !copy->src.same_as(buffer))
              continue;
            const Buffer &gm = load ? copy->src : copy->dst;
            if (padding_dma_versioned_ || trial.count(gm) ||
                !TryPlanPeriodicPaddingDMA(
                    buffer, load ? copy->dst_range : copy->src_range, candidate,
                    gm, load ? copy->src_range : copy->dst_range,
                    analyzer_vec_[member].get())) {
              dma_legal = false;
              break;
            }
          }
          if (!dma_legal) {
            RecordLayoutDiagnostic("padding_candidate", root, trial,
                                   std::nullopt, buffer, period,
                                   "rejected_dma");
            continue;
          }

          // 用新的物理布局重新评分
          auto effect = costmodel::simtvf::AnalyzeOwnershipEffect(
              infer_list_, scored, thread_bounds_vec_, trial,
              ownership_outer_loops_, nullptr, true);
          // Compare unrounded storage on ties: allocator rounding can hide
          // the savings of a longer period. Native storage wins equal costs.
          bool smaller = *PaddingFootprint(trial, false) <
                         *PaddingFootprint(layouts, false);
          bool accepted =
              effect &&
              (costmodel::simtvf::IsBetterOwnership(*effect, *best) ||
               (!costmodel::simtvf::IsBetterOwnership(*best, *effect) &&
                smaller)); // 候选成本严格更低；候选成本持平但是存储更小
          RecordLayoutDiagnostic(
              "padding_candidate", root, trial, effect, buffer, period,
              accepted ? "accepted_at_step" : "not_better_or_unknown_cost");
          if (accepted) {
            layouts = std::move(trial);
            best = std::move(effect);
            DLOG(INFO) << "[UB padding] buffer=" << buffer->name
                       << " period=" << period << " padding_bytes=" << padding
                       << " estimated_latency="
                       << *best->ub_access.estimated_latency;
          }
        }
      }
      RecordLayoutDiagnostic("padding_after", root, layouts, best);
    }
  }

  // Uniform scalar expressions may depend on parameters, block coordinates
  // and surrounding uniform loop indices, but not loads, calls or local binds.
  bool IsOwnershipUniformExpr(const PrimExpr &expr,
                              const std::vector<For> &loops) const {
    bool uniform = true;
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (node.as<BufferLoadNode>() || node.as<CallNode>())
        uniform = false;
      if (const auto *var = node.as<VarNode>();
          var && !ownership_uniform_vars_.count(var) &&
          std::none_of(loops.begin(), loops.end(), [&](const For &loop) {
            return loop->loop_var.get() == var;
          }))
        uniform = false;
    });
    return uniform;
  }

  // Only static UB/fragment storage is in scope. Buffer metadata is not
  // traversed with loads/stores, so check it explicitly here.
  bool CanChangeBufferOwnership(const Buffer &buffer) {
    if (buffer.scope() != "shared" && buffer.scope() != "shared.dyn" &&
        buffer.scope() != "local.fragment")
      return false;
    if (!buffer->elem_offset.as<IntImmNode>())
      return false;
    for (const auto &extent : buffer->shape)
      if (!extent.as<IntImmNode>())
        return false;
    for (const auto &stride : buffer->strides)
      if (!stride.as<IntImmNode>())
        return false;
    if (ownership_unknown_uses_.count(buffer->data.get()))
      return false;
    for (const auto &[annotated, layout] : annotated_layout_map_) // 检查底层data #1
      if (annotated->data.same_as(buffer->data))
        return false;
    if (auto views = buffer_data_to_buffers_.Get(buffer->data))
      for (const auto &view : views.value())
        if (!view.same_as(buffer))
          return false;
    return true;
  }

  /*!
   * Check a static GM <-> UB <-> fragment component in uniform For loops.
   * DMA copies preserve physical storage and must have uniform arguments.
   * Full-tile SIMT copies are checked as their generated Parallel loops;
   * fragment edges carry the selected ownership through copies and compute.
   * Each loop needs static domains, supported accesses and injective stores
   * with consistent access maps. Explicit layouts, aliases, escaping uses,
   * conditional control and other TileOps retain native inference. Enclosing
   * serial/unrolled loops may repeat the same SIMT access maps; their indices
   * can select GM tiles or scalar values but cannot change SIMT buffer indices.
   * This preserves per-iteration ownership, including loop-carried fragments.
   * Loop contexts go to the model for execution counts; pipeline annotations
   * remain with the existing scheduler and do not change this legality rule.
   * At least one SIMT access must touch UB for the component to be scored.
   */
  bool CanChangeUbOwnership(const std::vector<int> &members,
                            bool require_simt_ub = true) {
    arith::Analyzer analyzer;
    bool has_ub = false;
    for (int member : members) {
      if (ownership_excluded_ops_.count(member))
        return false;
      const auto &outer_loops = ownership_outer_loops_[member];
      std::unordered_set<const VarNode *> outer_vars;
      for (const auto &outer : outer_loops)
        outer_vars.insert(outer->loop_var.get());
      const auto *loop = infer_list_[member].as<ParallelOpNode>();
      ParallelOp copy_loop;
      if (const auto *copy = infer_list_[member].as<CopyNode>()) {
        auto is_ub = [](const Buffer &buffer) {
          return buffer.scope() == "shared" || buffer.scope() == "shared.dyn";
        };
        if (!copy->annotations.empty() || copy->dst_block.defined())
          return false;
        if (!ownership_simt_copies_.count(member)) {
          // DMA is a storage boundary: ownership changes neither its UB
          // address range nor its execution. Reject fragment-dependent DMA
          // arguments; parameters, block coordinates and loop indices are
          // uniform.
          if (!((copy->src.scope() == "global" && is_ub(copy->dst)) ||
                (is_ub(copy->src) && copy->dst.scope() == "global")))
            return false;
          if (!CanChangeBufferOwnership(is_ub(copy->src) ? copy->src
                                                         : copy->dst))
            return false;
          Array<PrimExpr> arguments;
          for (const auto &buffer : {copy->src, copy->dst}) {
            for (const auto &shape : buffer->shape)
              arguments.push_back(shape);
            for (const auto &stride : buffer->strides)
              arguments.push_back(stride);
            arguments.push_back(buffer->elem_offset);
          }
          for (const auto &ranges : {copy->src_range, copy->dst_range})
            for (const auto &range : ranges)
              for (const auto &expr : {range->min, range->extent})
                arguments.push_back(expr);
          for (const auto &expr : arguments)
            if (!IsOwnershipUniformExpr(expr, outer_loops))
              return false;
          continue;
        }
        // Full-tile UB/fragment copies use the existing SIMT copy loop and
        // fragment propagation. Partial regions, casts and annotated copies
        // retain native inference until their contracts are supported.
        if ((!IsFragmentBuffer(copy->src) && !IsFragmentBuffer(copy->dst)) || // 要求SIMT Copy：同类型、同形状 #1
            !CanChangeBufferOwnership(copy->src) ||
            !CanChangeBufferOwnership(copy->dst) ||
            copy->src->dtype != copy->dst->dtype ||
            !ShapesEqual(copy->src->shape, copy->dst->shape, &analyzer))
          return false;
        for (const auto &[buffer, ranges] :
             {std::make_pair(copy->src, copy->src_range), // 要求完整区域 #1
              std::make_pair(copy->dst, copy->dst_range)}) {
          if (ranges.size() != buffer->shape.size())
            return false;
          for (size_t i = 0; i < ranges.size(); ++i)
            if (!is_zero(ranges[i]->min) ||
                !analyzer.CanProveEqual(ranges[i]->extent, buffer->shape[i]))
              return false;
        }
        copy_loop = ParallelOp(copy->MakeSIMTLoop(&analyzer));
        loop = copy_loop.get();
      } else if (loop && !simt_loops_.count(loop->GetRoot().get())) {
        return false;
      }
      if (!loop)
        return false;
      if (loop->HasReducerUpdates() || loop->GetLoopLayout().defined() || // 排除规约、算子对象已经有确定的循环布局 #1
          loop->annotated_layout_unbound_.defined() ||  // 不能有显式loop布局 #1
          loop->GetRoot()->annotations.count(attr::kCoalescedWidth)) // 已经有分组宽度约束 #1
        return false;
      const auto *count = thread_bounds_vec_[member]->extent.as<IntImmNode>();
      if (!count || count->value <= 0)
        return false;
      std::unordered_set<const VarNode *> logical_vars;
      PrimExpr total = 1;
      for (const auto &var : loop->GetLoopVars()) {
        const auto *extent = var->dom->extent.as<IntImmNode>();
        if (!extent || extent->value <= 0 || !is_zero(var->dom->min))
          return false;
        logical_vars.insert(var->var.get());
        analyzer.Bind(var->var, var->dom);
        total = total * var->dom->extent;
      }
      bool legal = true, has_store = false, has_fragment = false;
      struct Accesses {
        Array<PrimExpr> offsets;
        bool written{false};
      };
      std::unordered_map<const BufferNode *, Accesses> accesses;
      auto access = [&](const Buffer &buffer, const Array<PrimExpr> &indices,
                        bool store) {
        has_ub |= buffer.scope() == "shared" || buffer.scope() == "shared.dyn";
        has_fragment |= IsFragmentBuffer(buffer);
        if (buffer->dtype.lanes() != 1 || buffer->dtype.bits() < 8 ||
            indices.size() != buffer->shape.size()) {
          legal = false;
          return;
        }
        if (!CanChangeBufferOwnership(buffer)) {
          legal = false;
          return;
        }
        PrimExpr offset = 0;
        for (size_t i = 0; i < indices.size(); ++i) {
          // Changing access maps across iterations needs a dependence proof;
          // repeated fixed maps keep the same logical element's ownership.
          PostOrderVisit(indices[i], [&](const ObjectRef &node) {
            if (const auto *var = node.as<VarNode>(); outer_vars.count(var))
              legal = false;
          });
          if (indices[i].dtype().lanes() != 1)
            legal = false;
          if (buffer->strides.empty())
            offset = offset * buffer->shape[i] + indices[i];
          else
            offset = offset + buffer->strides[i] * indices[i];
        }
        auto &uses = accesses[buffer.get()];
        uses.offsets.push_back(analyzer.Simplify(offset));
        uses.written |= store;
      };
      PostOrderVisit(loop->GetRoot(), [&](const ObjectRef &node) {
        if (const auto *load = node.as<BufferLoadNode>())
          access(load->buffer, load->indices, false);
        if (const auto *store = node.as<BufferStoreNode>()) {
          has_store = true;
          access(store->buffer, store->indices, true);
        }
        if (const auto *var = node.as<VarNode>();
            var && !logical_vars.count(var) && !outer_vars.count(var) &&
            !ownership_uniform_vars_.count(var))
          legal = false;
        // This fast path accepts only a straight-line parallel loop nest.
        // Calls, local bindings and control flow need a separate legality
        // proof.
        if (node.as<StmtNode>() && !node.as<ForNode>() &&
            !node.as<BufferStoreNode>() && !node.as<SeqStmtNode>())
          legal = false;
        if (node.as<CallNode>()) // 对循环体里的 CallNode 直接拒绝 #1
          legal = false;
        if (const auto *for_node = node.as<ForNode>()) {
          if (for_node->kind != ForKind::kParallel ||
              !for_node->annotations.empty())
            legal = false;
        }
      });
      if (!legal || !has_store)
        return false;
      // ParallelOp only permits padded inversion for non-fragment loops.
      if (has_fragment &&
          !analyzer.CanProveEqual(floormod(total, count->value), 0))
        return false;
      for (const auto &[buffer, uses] : accesses) {
        if (!uses.written)
          continue;
        const PrimExpr &offset = uses.offsets[0];
        for (const auto &other : uses.offsets) {
          // Multiple maps of a written buffer need a dependence analysis.
          if (!analyzer.CanProveEqual(offset, other))
            return false;
        }
        Layout address_map(loop->GetLoopVars(), {offset});
        if (!address_map->DetectInjective()->errors.empty())
          return false;
      }
    }
    return has_ub || !require_simt_ub;
  }
};

// Ascend variant of the parallel-loop fuser. SIMD_VF bodies are opaque scalar
// CCE code, so fusion never descends into them; inside SIMT_VF a loop nest
// feeding reducer_update keeps its shape so ReducerPlanAndMaterialize can
// still recognize the per-axis reduction structure.
class ParallelLoopFuserSkipSimdVF : public ParallelLoopFuser {
public:
  static Stmt Fuse(const Stmt &stmt) {
    arith::Analyzer analyzer;
    ParallelLoopFuserSkipSimdVF substituter(&analyzer);
    return substituter.VisitStmt(stmt);
  }

private:
  ParallelLoopFuserSkipSimdVF(arith::Analyzer *analyzer)
      : ParallelLoopFuser(analyzer) {}

  bool PreserveParallelLoopNest(const ForNode *op) const final {
    if (!inside_simt_vf_) {
      return false;
    }
    bool has_reducer_update = false;
    PostOrderVisit(op->body, [&](const ObjectRef &obj) {
      if (const auto *call = obj.as<CallNode>()) {
        has_reducer_update |= call->op.same_as(reducer_update());
      }
    });
    return has_reducer_update;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    if (op->name_hint == "SIMD_VF") {
      return GetRef<Stmt>(op);
    }
    bool previous_inside_simt_vf = inside_simt_vf_;
    if (op->name_hint == "SIMT_VF") {
      inside_simt_vf_ = true;
    }
    Stmt result = IRMutatorWithAnalyzer::VisitStmt_(op);
    inside_simt_vf_ = previous_inside_simt_vf;
    return result;
  }

  bool inside_simt_vf_{false};
};

// Ascend variant of the post-inference validator. SIMD_VF bodies are opaque
// scalar CCE regions whose T.Parallel loops are lowered later by
// AscendSimdVFLowerParallel and never carry loop-layout annotations, so the
// "every parallel loop is annotated" invariant must not be checked inside
// them.
class AscendParallelLoopLayoutValidator : public ParallelLoopLayoutValidator {
public:
  static void Validate(const Stmt &stmt) {
    AscendParallelLoopLayoutValidator validator;
    validator.VisitStmt(stmt);
  }

private:
  void VisitStmt_(const SBlockNode *op) final {
    if (op->name_hint == "SIMD_VF")
      return;
    StmtVisitor::VisitStmt_(op);
  }
};

class LayoutInferencer : public IRMutatorWithAnalyzer {
public:
  static PrimFunc Substitute(PrimFunc f) {
    arith::Analyzer analyzer;
    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = ParallelLoopFuserSkipSimdVF::Fuse(f->body);
    BufferUseDefCollector collector;
    collector.diagnostics_enabled =
        tvm::transform::PassContext::Current()
            ->GetConfig<Bool>("tl.ascend_layout_diagnostics", Bool(false))
            .value();
    collector.enable_ub_ownership =
        tvm::transform::PassContext::Current()
            ->GetConfig<Bool>("tl.ascend_enable_ub_ownership", Bool(true))
            .value();
    collector.enable_ub_padding =
        tvm::transform::PassContext::Current()
            ->GetConfig<Bool>("tl.ascend_enable_ub_padding", Bool(true))
            .value();
    collector.Collect(f);
    auto result = collector.Run();
    LayoutInferencer substituter(result, &analyzer);
    fptr->body = substituter.VisitStmt(f->body);
    if (collector.diagnostics_enabled)
      f = WithAttr(std::move(f), "tl.ascend_layout_diagnostics",
                   collector.diagnostics);
    return f;
  }

private:
  LayoutInferencer(const LayoutInferenceResult &result,
                   arith::Analyzer *analyzer)
      : arith::IRMutatorWithAnalyzer(analyzer), result_(result){};

  using arith::IRMutatorWithAnalyzer::IRMutatorWithAnalyzer;

  /**
   * @brief Visit and mutate a Block node to attach inferred layout information.
   *
   * Converts the visited Block via the base visitor and attaches
   * result_.layout_map to the Block's annotations under attr::kLayoutMap.
   *
   * @return Stmt The (possibly modified) Block statement with the layout-map
   * annotation set.
   */
  Stmt VisitStmt_(const SBlockNode *op) final {
    if (op->name_hint == "SIMD_VF") {
      return ffi::GetRef<Stmt>(op);
    }
    SBlock block = Downcast<SBlock>(IRMutatorWithAnalyzer::VisitStmt_(op));

    auto block_ptr = block.CopyOnWrite();
    block_ptr->annotations.Set(attr::kLayoutMap, result_.layout_map);
    return block;
  }

  /**
   * @brief Visit and transform For nodes by storing inferred layout information
   *        as annotations instead of expanding the loop.
   *
   * If the For node is present in result_.for_map, this method stores the
   * inferred loop layout and predicate as annotations on the For node, rather
   * than performing loop partition and vectorization.
   *
   * The stored annotations are:
   * - attr::kParallelLoopLayout: The Fragment layout for the parallel loop
   * - attr::kParallelLoopPredicate: The predicate expression (if any)
   * - attr::kParallelLoopRequiresPaddingGuard: Whether inverse lowering must
   *   allow and guard padded points from a ragged SIMT partition
   *
   * @return The For statement with layout annotations attached
   */
  Stmt VisitStmt_(const ForNode *op) final {
    if (!result_.for_map.count(GetRef<For>(op))) {
      return IRMutatorWithAnalyzer::VisitStmt_(op);
    }

    For for_node = Downcast<For>(IRMutatorWithAnalyzer::VisitStmt_(op));
    auto root = GetRef<For>(op);

    auto loop_layout = result_.for_map[root];

    // Store the loop layout as an annotation on the For node (outermost)
    auto for_ptr = for_node.CopyOnWrite();
    for_ptr->annotations.Set(attr::kParallelLoopLayout, loop_layout);
    if (result_.padding_guard_map.count(root)) {
      for_ptr->annotations.Set(attr::kParallelLoopRequiresPaddingGuard,
                               result_.padding_guard_map[root]);
    }

    // Store the predicate as an annotation if it exists and is not trivially
    // true
    if (result_.predicate_map.count(root)) {
      PrimExpr predicate = analyzer_->Simplify(result_.predicate_map[root]);
      // Only store predicate if it's not trivially true
      if (!is_const_int(predicate, 1)) {
        for_ptr->annotations.Set(attr::kParallelLoopPredicate, predicate);
      }
    }

    return for_node;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

private:
  const LayoutInferenceResult result_;
};

tvm::transform::Pass AscendLayoutInference() {
  using namespace tirx::transform;
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    f = LayoutInferencer::Substitute(std::move(f));
    // Validate parallel loop layout annotations
    AscendParallelLoopLayoutValidator::Validate(f->body);
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AscendLayoutInference", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.AscendLayoutInference",
                        AscendLayoutInference);
}

} // namespace ascend
} // namespace tl
} // namespace tvm
