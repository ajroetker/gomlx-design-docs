# Phase 1: Core Two-Level JIT Infrastructure

## Context

Phase 0 (completed, on branch `feat/dynamic-phase-0`) added named dynamic axes to `shapes.Shape`, axis bindings for resolving dynamic dims, and axis name propagation through shape inference. No execution-path changes were made.

Phase 1 adds the runtime infrastructure that makes dynamic shapes actually work: a `ShapeSpecialization` mechanism that lets a single compiled graph serve multiple concrete shape bindings. When a graph has dynamic parameters, it is compiled once with symbolic shapes. At execution time, concrete input shapes are matched against the symbolic parameters, axis bindings are extracted, and a cached specialization (with resolved per-node shapes) is used for execution.

## Key Design Decisions

### 1. Shallow-copy nodes per specialization

Executor functions read `node.shape` directly (~80 locations across 11 files, including generated code). Rather than changing every executor signature, each specialization holds a shallow copy of the node list where only the `shape` field is resolved. Executors continue reading `node.shape` unchanged.

Cost: ~200 bytes/node/specialization. For a 1000-node graph: ~200KB per specialization.

### 2. DotGeneral/ConvGeneral: panic on dynamic dims in Phase 1

DotGeneral precomputes execution parameters (batchSize, crossSize, execPath, blocking nodes) from concrete shapes at graph build time. Supporting dynamic shapes in these ops requires deferring param computation to specialization time -- that is Phase 3 work.

Phase 1 panics with a descriptive message if these ops encounter dynamic dims.

### 3. Closures (If/While/Sort): out of scope

Closure functions have their own node lists that would also need resolved copies. Deferred.

### 4. Exec-level API included

Without Exec integration, users would have to manually build graphs with the backend builder API. Phase 1 includes `Exec.WithDynamicAxes()` for practical usability.

---

## Sub-phases

### Phase 1a: ShapeSpecialization struct and creation

**New file: `backends/simplego/specialization.go`** (~150 lines)

```go
// ShapeSpecialization holds a resolved-shape copy of the graph nodes
// for a specific set of axis bindings.
type ShapeSpecialization struct {
    bindings      shapes.AxisBindings
    resolvedNodes []*Node // shallow copies with concrete shapes
}
```

**Functions to implement:**

1. `hasDynamicParameters(params []*Node) bool` -- scan parameter nodes for `HasDynamicDims()`

2. `extractBindingsFromInputs(params []*Node, inputs []*Buffer) (shapes.AxisBindings, error)` -- for each parameter with dynamic dims, call `shapes.ExtractBindings(param.shape, input.shape)`, then `shapes.MergeBindings(...)` across all parameters

3. `(e *Executable) createSpecialization(bindings shapes.AxisBindings) *ShapeSpecialization`:
   - Allocate `resolvedNodes` slice of same length as `e.builder.mainFn.nodes`
   - For each node in `e.builder.mainFn.nodes`:
     - Shallow copy: new `Node` value, same `idx`, `inputs`, `capturedInputs`, `opType`, `builder`, `function`, `data`, `isNodeSelectOutput`, `selectOutputIdx`
     - Set `shape = node.shape.Resolve(bindings)` (no-op for static shapes)
     - If `multiOutputsShapes != nil`, resolve each
   - Second pass for multi-output nodes: rewire `multiOutputsNodes` to point to resolved copies
     ```go
     for _, n := range resolvedNodes {
         if n.multiOutputsNodes != nil {
             rewired := make([]*Node, len(n.multiOutputsNodes))
             for i, sub := range n.multiOutputsNodes {
                 rewired[i] = resolvedNodes[sub.idx]
             }
             n.multiOutputsNodes = rewired
         }
     }
     ```
   - **Guard**: If any node has `OpTypeDotGeneral` or `OpTypeConvGeneral` and its resolved inputs have shapes that differ from the original symbolic shapes (i.e., the op was built with dynamic dims), panic with "DotGeneral/ConvGeneral with dynamic shapes requires Phase 3"

4. `(e *Executable) getOrCreateSpecialization(bindings shapes.AxisBindings) *ShapeSpecialization`:
   - `key := bindings.Key()`
   - Try `e.specializations.Load(key)`
   - If miss, create and `LoadOrStore`

**Existing code to reuse:**
- `shapes.ExtractBindings()` from `pkg/core/shapes/bindings.go`
- `shapes.MergeBindings()` from `pkg/core/shapes/bindings.go`
- `shapes.AxisBindings.Key()` from `pkg/core/shapes/bindings.go`
- `shapes.Shape.Resolve()` from `pkg/core/shapes/bindings.go`
- `shapes.Shape.HasDynamicDims()` from `pkg/core/shapes/dynamic.go`

---

### Phase 1b: Executable.Execute with dynamic path

**File to modify: `backends/simplego/exec.go`**

Add fields to `Executable`:
```go
type Executable struct {
    backend        *Backend
    builder        *Builder
    mainFn         *FunctionExecutable
    hasDynamicAxes bool                // set at construction
    specializations sync.Map           // string -> *ShapeSpecialization
}
```

Modify `newExecutable()` (line 78):
```go
func newExecutable(builder *Builder, mainFn *FunctionExecutable) *Executable {
    e := &Executable{
        backend: builder.backend,
        builder: builder,
        mainFn:  mainFn,
    }
    e.hasDynamicAxes = hasDynamicParameters(builder.mainFn.parameters)
    return e
}
```

Modify `Execute()` (line 169) to bifurcate:
```go
func (e *Executable) Execute(inputs []backends.Buffer, donate []bool, dev backends.DeviceNum) ([]backends.Buffer, error) {
    // ... existing preamble (numLiveExecutions, length check, donate default, buffer casting) ...

    if !e.hasDynamicAxes {
        // STATIC PATH: unchanged, zero overhead
        // ... existing shape validation with shape.Equal() ...
        outputs, err := e.mainFn.Execute(e.backend, bufInputs, donate, nil, nil)
        // ... existing output conversion ...
    }

    // DYNAMIC PATH
    bindings, err := extractBindingsFromInputs(params, bufInputs)
    if err != nil {
        return nil, errors.WithMessagef(err, "Execute %q", e.builder.name)
    }
    spec := e.getOrCreateSpecialization(bindings)

    // Validate concrete shapes match resolved parameter shapes
    for ii, inputBuffer := range bufInputs {
        resolvedParam := spec.resolvedNodes[params[ii].idx]
        if !inputBuffer.shape.Equal(resolvedParam.shape) {
            return nil, errors.Errorf(...)
        }
    }

    outputs, err := e.mainFn.ExecuteWithResolvedNodes(
        e.backend, bufInputs, donate, nil, nil, spec.resolvedNodes)
    // ... output conversion ...
}
```

Also modify `Inputs()` and `Outputs()` -- when `hasDynamicAxes`, these return the symbolic (dynamic) shapes from the original nodes. Callers should be aware these may contain `DynamicDim`.

---

### Phase 1c: FunctionExecutable with resolved nodes

**File to modify: `backends/simplego/function_exec.go`**

Refactor `Execute` into an internal method that accepts optional resolved nodes:

```go
func (fe *FunctionExecutable) Execute(backend *Backend, inputs []*Buffer, donate []bool,
    capturedInputs []*Buffer, donateCaptures []bool) ([]*Buffer, error) {
    return fe.executeInternal(backend, inputs, donate, capturedInputs, donateCaptures, nil)
}

func (fe *FunctionExecutable) ExecuteWithResolvedNodes(backend *Backend, inputs []*Buffer, donate []bool,
    capturedInputs []*Buffer, donateCaptures []bool, resolvedNodes []*Node) ([]*Buffer, error) {
    return fe.executeInternal(backend, inputs, donate, capturedInputs, donateCaptures, resolvedNodes)
}

func (fe *FunctionExecutable) executeInternal(backend *Backend, inputs []*Buffer, donate []bool,
    capturedInputs []*Buffer, donateCaptures []bool, resolvedNodes []*Node) ([]*Buffer, error) {
    // ... existing Execute body, with one change:
    // pick the node source once at the top:
    nodes := fe.function.nodes
    if resolvedNodes != nil {
        nodes = resolvedNodes
    }
    // Then pass `nodes` to executeSequentially/executeParallel
}
```

Modify `executeSequentially` and `executeParallel` signatures to accept `nodes []*Node`:
- Line 271: `node := fe.function.nodes[nodeIdx]` → `node := nodes[nodeIdx]`
- Line 319: `node := fe.function.nodes[nodeIdx]` → `node := nodes[nodeIdx]`

This puts the branch (nil check) at execution start, not per-node. Zero overhead for the static path.

**Output collection** also needs the correct nodes. At line 222-238, output shapes come from `fe.outputNodes`. For dynamic execution, the output nodes should come from resolved copies. Add:
```go
outputNodes := fe.outputNodes
if resolvedNodes != nil {
    outputNodes = make([]*Node, len(fe.outputNodes))
    for i, n := range fe.outputNodes {
        outputNodes[i] = resolvedNodes[n.idx]
    }
}
```

---

### Phase 1d: Exec-level integration

**File to modify: `pkg/core/graph/exec.go`**

Add to `Exec` struct:
```go
type Exec struct {
    // ... existing fields ...
    dynamicAxes [][]string // per-input axis names; nil means static
}
```

Add method:
```go
// WithDynamicAxes configures which axes of inputs are dynamic.
// axisNames[i] provides axis names for input i. Empty string "" means static axis.
// When set, the graph is compiled once with symbolic shapes and
// specialized per concrete axis binding at execution time.
func (e *Exec) WithDynamicAxes(axisNames ...[]string) *Exec {
    e.dynamicAxes = axisNames
    return e
}
```

Modify `createAndCacheGraph` (line 784):
- When `e.dynamicAxes` is set, create parameters with `shapes.MakeDynamic` instead of concrete shapes
- At line 857: instead of `ShardedParameter(g, name, shape, spec)`, use:
  ```go
  if e.dynamicAxes != nil && ii < len(e.dynamicAxes) && e.dynamicAxes[ii] != nil {
      dynShape := shapes.MakeDynamic(shape.DType, shape.Dimensions, e.dynamicAxes[ii])
      arg = ShardedParameter(g, name, dynShape, spec)
  } else {
      arg = ShardedParameter(g, name, shape, spec)
  }
  ```
  Wait -- this won't work because `shape.Dimensions` has the concrete values from the first call's input. We need to set dynamic dims to -1.

  Corrected approach:
  ```go
  if e.dynamicAxes != nil && ii < len(e.dynamicAxes) && e.dynamicAxes[ii] != nil {
      dims := slices.Clone(shape.Dimensions)
      for j, name := range e.dynamicAxes[ii] {
          if name != "" {
              dims[j] = shapes.DynamicDim
          }
      }
      dynShape := shapes.MakeDynamic(shape.DType, dims, e.dynamicAxes[ii])
      arg = ShardedParameter(g, name, dynShape, spec)
  }
  ```

Modify `findOrCreateGraph` (line 946):
- When `e.dynamicAxes` is set and a cached entry exists, match by extracting bindings rather than exact shape equality. A cached entry matches if `ExtractBindings(entry.paramShape, inputShape)` succeeds for all parameters.
- Since there should be exactly ONE compiled graph for dynamic axes, simplify: if `e.dynamicAxes` is set and `len(e.cache) > 0`, return the first (and only) cached entry. The Executable handles different bindings via specialization.

Modify `compileAndExecute` / `runFromEntry`:
- No changes needed at this level. The `Executable.Execute` method handles binding extraction and specialization internally.
- However, the input shape validation in `Executable.Execute` already handles dynamic shapes (Phase 1b).

---

### Phase 1e: Tests

**New file: `backends/simplego/specialization_test.go`** (~300 lines)

1. **`TestHasDynamicParameters`** -- static params → false, dynamic params → true
2. **`TestExtractBindingsFromInputs`** -- single param, multiple params, conflicting bindings
3. **`TestCreateSpecialization`** -- build graph with dynamic Add, verify resolved shapes
4. **`TestSpecializationCache`** -- same bindings → same spec, different → different
5. **`TestExecuteStaticUnchanged`** -- static graph, verify zero-overhead static path
6. **`TestExecuteDynamic_Add`** -- `a + b` with dynamic batch, execute with batch=4 then batch=8
7. **`TestExecuteDynamic_Reduce`** -- reduce over dynamic dim
8. **`TestExecuteDynamic_Broadcast`** -- broadcast with dynamic dim
9. **`TestExecuteDynamic_MultipleBindings`** -- batch and seq_len both dynamic
10. **`TestExecuteDynamic_Concurrent`** -- multiple goroutines, different batch sizes
11. **`TestExecuteDynamic_DotGeneralPanics`** -- DotGeneral with dynamic dims panics clearly
12. **`TestExecuteDynamic_MultiOutput`** -- multi-output op with dynamic shapes

**Integration test in `pkg/core/graph/` or existing test file:**

13. **`TestExecWithDynamicAxes`** -- end-to-end using `Exec.WithDynamicAxes()`
14. **`TestExecWithDynamicAxes_CacheSingleEntry`** -- verify only one graph compiled

---

## Files Summary

| File | Action | Description |
|------|--------|-------------|
| `backends/simplego/specialization.go` | NEW | ShapeSpecialization struct, creation, cache, binding extraction |
| `backends/simplego/specialization_test.go` | NEW | Unit and integration tests |
| `backends/simplego/exec.go` | MODIFY | Add dynamic fields to Executable, bifurcate Execute() |
| `backends/simplego/function_exec.go` | MODIFY | Refactor Execute into executeInternal, support resolved nodes |
| `pkg/core/graph/exec.go` | MODIFY | Add WithDynamicAxes(), dynamic-aware graph caching |

## Verification

```bash
# After each sub-phase:

# SimpleGo backend tests
GOWORK=off go test ./backends/simplego/...

# Graph/Exec tests
GOWORK=off go test ./pkg/core/graph/...

# Shape tests (regression)
GOWORK=off go test ./pkg/core/shapes/...

# Full test suite
GOWORK=off go test ./...
```

Key things to verify:
- Static execution path is unchanged (no new branches in hot path beyond one nil check)
- Multiple concurrent executions with different bindings work correctly
- Same bindings reuse cached specialization
- DotGeneral/ConvGeneral with dynamic dims panic with clear message
- `Exec.WithDynamicAxes` compiles graph only once regardless of input shape variation
- All existing tests pass (backward compatibility)
