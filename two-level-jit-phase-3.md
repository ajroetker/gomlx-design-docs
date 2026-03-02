# Phase 3: Dynamic Shapes for DotGeneral & ConvGeneral

## Context

Phase 0 added named dynamic axes. Phase 1 added `ShapeSpecialization` — shallow node copies with resolved shapes per axis binding. Phase 2 added power-of-2 buffer pool bucketing.

**Problem**: `createSpecialization` (specialization.go:89–105) blocks DotGeneral and ConvGeneral when inputs have dynamic dims, because these ops precompute shape-dependent execution parameters (`node.data`) at graph build time. The `node.data` is **shared** between original and specialized nodes — it cannot be mutated per-specialization.

**Solution**: Two changes working together:
1. **Builder tolerance**: Make `DotGeneral()` and `ConvGeneral()` handle dynamic-shaped inputs by storing placeholder data and computing symbolic output shapes.
2. **Specialization recomputation**: In `createSpecialization()`, for DotGeneral/ConvGeneral nodes, create **new** `node.data` structs with values recomputed from the resolved (concrete) shapes. Set `resolved[i].data = newData`.

**Result**: Executors work unchanged — they read `node.data` and `node.shape`, both of which are now concrete.

---

## Files Summary

| File | Action | Description |
|------|--------|-------------|
| `backends/simplego/specialization.go` | MODIFY | Remove guard; add data-recomputation pass |
| `backends/simplego/dotgeneral.go` | MODIFY | Handle dynamic inputs in `DotGeneral()` builder |
| `backends/simplego/convgeneral.go` | MODIFY | Handle dynamic inputs in `ConvGeneral()` builder |
| `backends/shapeinference/shapeinference.go` | MODIFY | Make `ReshapeOp` tolerate dynamic dims |
| `backends/simplego/specialization_test.go` | MODIFY | Add DotGeneral/ConvGeneral dynamic tests |

**No executor changes.** All `exec*.go` files are untouched.

---

## Design

### Key insight: Option B — per-specialization data override

The `createSpecialization` shallow copies already create new `*Node` structs. Currently `data: orig.data` shares the pointer. For DotGeneral/ConvGeneral nodes, we instead create new data structs with recomputed concrete values and assign `resolved[i].data = newData`. Executors continue to read `node.data` — they just get the specialization-specific copy.

### Scope restriction: no blockedPath for dynamic DotGeneral

The `blockedPath` requires `blockForDotGeneral` graph nodes created at build time. Since graph structure is fixed at build time and cannot change per-specialization, dynamic-input DotGenerals use only `[lhs, rhs]` inputs (2-input layout). At specialization time, path selection chooses among `normalizedPath`, `packgemmPath`, `highwayPath`, or `smallMatMulPath` — all of which work without pre-blocking. `blockedPath` support for dynamic shapes can be added in a future phase.

### Scope restriction: ConvGeneral batch-only dynamic

`ConvGeneralOp` in shapeinference naturally handles `DynamicDim` in the batch axis: `-1 / 1 == -1 == DynamicDim`. Spatial dims must be static (the spatial output calculations would produce garbage with `-1`). This covers the common case (dynamic batch for inference/training).

---

## Part 1: DotGeneral builder changes (`dotgeneral.go`)

### Detect dynamic inputs

After axis validation (line ~155), add:

```go
hasDynamic := lhs.shape.HasDynamicDims() || rhs.shape.HasDynamicDims()
```

### Dynamic branch

When `hasDynamic`:

**1a. Skip concrete dimension-matching validation (lines 160–175)**

The checks `lhs.shape.Dimensions[lhsAxis] != rhs.shape.Dimensions[rhsAxis]` fail for DynamicDim. Instead, allow DynamicDim values through and collect dims (including DynamicDim) into `batchDims`, `contractingDims`, etc. For each axis pair, if either dimension is DynamicDim, the unified dimension is DynamicDim. Otherwise, check they match.

**1b. Use `dgFindSizesDynamic` instead of `dgFindSizes`**

New function that handles DynamicDim: if any contributing axis is DynamicDim, the product is DynamicDim. The existing `dgFindSizes` is unchanged (used for static path and specialization recomputation).

```go
func dgFindSizesDynamic(shape shapes.Shape, contractingAxes, batchAxes []int) (
    batchSize, crossSize, contractingSize int, crossDims []int) {
    // Same logic as dgFindSizes, but when any dim is DynamicDim,
    // the running product becomes DynamicDim.
}
```

**1c. Store placeholder data in `dotGeneralNodeData`**

```go
params.batchSize = batchSizeDynamic     // may be DynamicDim
params.lhsCrossSize = lhsCrossSizeDynamic
// ... etc
params.lhsNormalization = nil  // deferred to specialization
params.rhsNormalization = nil
params.lhsBlockedShape = shapes.Shape{} // zero value
params.execPath = autoSelectPath         // sentinel: "not yet selected"
```

**1d. No BlockForDotGeneral nodes**

When `hasDynamic`, skip the blocking node creation entirely. Always use 2-input `[lhs, rhs]` layout.

**1e. Compute output shape with axis names**

Collect axis names alongside dimensions while building `resultingDims`:

```go
// For batch dims:
batchDims[ii] = unifiedDim  // DynamicDim or concrete
batchAxisNames[ii] = lhs.shape.AxisName(lhsAxis)

// For cross dims: take axis name from respective input
```

Create the DotGeneral internal node shape with `shapes.MakeDynamic(dtype, [batchSize, lhsCrossSize, rhsCrossSize], [batchName, lhsCrossName, rhsCrossName])`.

**1f. Bypass standard Reshape for dynamic case**

The standard `f.Reshape()` calls `shapeinference.ReshapeOp` which calls `operand.Size()` (panics on DynamicDim). For the dynamic case, create the reshape node directly:

```go
if hasDynamic {
    outputShape := shapes.MakeDynamic(dtype, resultingDims, resultingAxisNames)
    result, _ = f.getOrCreateNode(backends.OpTypeReshape, outputShape, []*Node{dotGeneral}, nil)
} else {
    result, err = f.Reshape(dotGeneral, resultingDims...)
}
```

### Axis name propagation detail

The key constraint: each dynamic dim in the output must have exactly one axis name so `Resolve()` works. For the common case (single dynamic batch axis), this is straightforward:
- `batchDims = [-1]` with `batchAxisNames = ["batch"]`
- `lhsCrossDims = [512]` with `lhsCrossAxisNames = [""]` (static, no name needed)
- Intermediate DotGeneral shape: `MakeDynamic(F32, [-1, 512, 256], ["batch", "", ""])`
- Final reshape output: `MakeDynamic(F32, [-1, 512, 256], ["batch", "", ""])`

For multiple batch axes where some are dynamic: if exactly one is dynamic, the normalized `batchSize` is DynamicDim with that name. If multiple batch axes are dynamic with different names, return an error (the product of two named dynamic axes cannot be represented as a single named dynamic dim).

---

## Part 2: ConvGeneral builder changes (`convgeneral.go`)

When `input.shape.HasDynamicDims()`:

**2a. Skip stride computation** — `input.shape.Strides()` panics on dynamic dims.

```go
if input.shape.HasDynamicDims() {
    params.inputStrides = nil
    params.kernelStrides = nil  // kernel is usually static, but guard anyway
    params.inputSpatialStrides = nil
    params.dilatedInputSpatialDims = nil
} else {
    // existing code
}
```

**2b. Shape inference works as-is** — `ConvGeneralOp` handles batch-only dynamic dims naturally (`-1/1 == -1`). The `input.Clone()` preserves axis names.

**2c. Spatial dims must be static** — If any spatial dimension of the input is DynamicDim, the spatial output calculation produces garbage. Return an error for this case.

---

## Part 3: `ReshapeOp` change (`backends/shapeinference/shapeinference.go`)

Make `ReshapeOp` tolerate dynamic dims:

```go
func ReshapeOp(operand shapes.Shape, dims []int) (output shapes.Shape, err error) {
    if operand.HasDynamicDims() {
        // Dynamic path: skip size validation (deferred to specialization time).
        output = shapes.Shape{DType: operand.DType, Dimensions: slices.Clone(dims)}
        return output, nil
    }
    // Existing static path unchanged.
    output = shapes.Make(operand.DType, dims...)
    if operand.Size() != output.Size() {
        ...
    }
    return
}
```

Note: For the DotGeneral dynamic case, we bypass `ReshapeOp` entirely (Part 1f). This change is a safety net for other callers and the ConvGeneral path (ConvGeneral doesn't call Reshape directly, but future ops might).

---

## Part 4: Specialization recomputation (`specialization.go`)

### Remove the guard (lines 89–105)

Delete the `for` loop that errors on DotGeneral/ConvGeneral with dynamic inputs.

### Add recomputation pass

After the existing second pass (multiOutputsNodes rewiring), add a third pass:

```go
// Third pass: recompute shape-dependent node.data for ops that need it.
for i, orig := range origNodes {
    if !orig.shape.HasDynamicDims() && !anyInputHasDynamicDims(orig) {
        continue  // Static inputs → original data is fine
    }
    switch orig.opType {
    case backends.OpTypeDotGeneral:
        newData, err := recomputeDotGeneralData(e.backend, resolved, orig)
        if err != nil { return nil, err }
        resolved[i].data = newData
    case backends.OpTypeConvGeneral:
        newData, err := recomputeConvGeneralData(resolved, orig)
        if err != nil { return nil, err }
        resolved[i].data = newData
    }
}
```

Helper:
```go
func anyInputHasDynamicDims(n *Node) bool {
    for _, input := range n.inputs {
        if input.shape.HasDynamicDims() { return true }
    }
    return false
}
```

### `recomputeDotGeneralData`

```go
func recomputeDotGeneralData(backend *Backend, resolved []*Node, orig *Node) (*dotGeneralNodeData, error) {
    origData := orig.data.(*dotGeneralNodeData)

    // Get resolved (concrete) input shapes.
    lhsShape := resolved[orig.inputs[0].idx].shape
    rhsShape := resolved[orig.inputs[1].idx].shape

    // Recompute all shape-dependent fields using existing functions.
    newData := &dotGeneralNodeData{
        lhsContractingAxes: origData.lhsContractingAxes,
        lhsBatchAxes:       origData.lhsBatchAxes,
        rhsContractingAxes: origData.rhsContractingAxes,
        rhsBatchAxes:       origData.rhsBatchAxes,
    }
    newData.batchSize, newData.lhsCrossSize, newData.contractingSize, _ =
        dgFindSizes(lhsShape, origData.lhsContractingAxes, origData.lhsBatchAxes)
    _, newData.rhsCrossSize, _, _ =
        dgFindSizes(rhsShape, origData.rhsContractingAxes, origData.rhsBatchAxes)

    newData.lhsNormalization = dgNormalizePrepare(lhsShape, origData.lhsContractingAxes, origData.lhsBatchAxes)
    newData.rhsNormalization = dgNormalizePrepare(rhsShape, origData.rhsContractingAxes, origData.rhsBatchAxes)

    dtype := lhsShape.DType
    blockLog2Dim := DotGeneralTargetBlockLog2Dim[dtype]
    newData.lhsBlockedShape = dgCreateBlockedShape(dtype, newData.batchSize, newData.lhsCrossSize, newData.contractingSize, blockLog2Dim)
    newData.rhsBlockedShape = dgCreateBlockedShape(dtype, newData.batchSize, newData.rhsCrossSize, newData.contractingSize, blockLog2Dim)
    outputDType := dtype
    if dtype == dtypes.BFloat16 || dtype == dtypes.Float16 { outputDType = dtypes.Float32 }
    newData.outputBlockedShape = dgCreateBlockedShape(outputDType, newData.batchSize, newData.lhsCrossSize, newData.rhsCrossSize, blockLog2Dim)

    // Select exec path excluding blockedPath (no pre-blocking nodes for dynamic graphs).
    newData.execPath = dgSelectExecPath(backend, lhsShape, rhsShape, newData)
    if newData.execPath == blockedPath || newData.execPath == checkPath {
        newData.execPath = normalizedPath
    }

    return newData, nil
}
```

### `recomputeConvGeneralData`

```go
func recomputeConvGeneralData(resolved []*Node, orig *Node) (*convNode, error) {
    origData := orig.data.(*convNode)

    inputShape := resolved[orig.inputs[0].idx].shape
    kernelShape := resolved[orig.inputs[1].idx].shape

    // Clone original, recompute stride-dependent fields.
    newData := &convNode{
        axes:              origData.axes,
        strides:           origData.strides,
        paddings:          origData.paddings,
        inputDilations:    origData.inputDilations,
        kernelDilations:   origData.kernelDilations,
        channelGroupCount: origData.channelGroupCount,
        batchGroupCount:   origData.batchGroupCount,
        hasInputDilations: origData.hasInputDilations,
        hasKernelDilations: origData.hasKernelDilations,
    }

    newData.inputStrides = inputShape.Strides()
    newData.kernelStrides = kernelShape.Strides()

    spatialRank := inputShape.Rank() - 2
    newData.dilatedInputSpatialDims = make([]int, spatialRank)
    newData.inputSpatialStrides = make([]int, spatialRank)
    for spatialIdx, inputAxis := range origData.axes.InputSpatial {
        newData.inputSpatialStrides[spatialIdx] = newData.inputStrides[inputAxis]
        dim := inputShape.Dimensions[inputAxis]
        if dim > 0 {
            newData.dilatedInputSpatialDims[spatialIdx] = (dim-1)*origData.inputDilations[spatialIdx] + 1
        }
    }

    return newData, nil
}
```

---

## Part 5: Tests (`specialization_test.go`)

### New tests

**`TestExecuteDynamic_DotGeneral_MatMul`** — Dynamic batch with standard matmul `[batch, M, K] × [K, N]`:
- Build graph: `x=[batch, 3, 4], y=[4, 5]` → DotGeneral contracting on last/first axis
- Execute with batch=2 and batch=8
- Verify output shape `[batch, 3, 5]` and numerical correctness (compare against static execution)

**`TestExecuteDynamic_DotGeneral_BatchedMatMul`** — Dynamic batch with batch axes:
- Build graph: `x=[batch, M, K], y=[batch, K, N]` with batch axis 0 shared
- Execute with multiple batch sizes
- Verify shape and values

**`TestExecuteDynamic_ConvGeneral_DynamicBatch`** — Conv2d with dynamic batch:
- Build graph: input `[batch, C, H, W]`, kernel `[C_out, C_in, kH, kW]`
- Execute with batch=1, batch=4
- Verify output shape `[batch, C_out, H', W']` and values

**`TestExecWithDynamicAxes_DotGeneral`** — End-to-end using `graph.MustNewExec` with `WithDynamicAxes`:
- Use `graph.Einsum` or `graph.Dot` with dynamic axes
- Verify multiple batch sizes produce correct results

### Validation strategy

For each test, compute the expected output independently (either with a static-shape execution or manually) and compare against the dynamic-shape output.

---

## Implementation order

1. Add `dgFindSizesDynamic` to `dotgeneral.go`
2. Modify `DotGeneral()` builder for dynamic branch
3. Modify `ReshapeOp` for dynamic tolerance
4. Modify `ConvGeneral()` builder for dynamic branch
5. Remove guard + add recomputation pass in `specialization.go`
6. Add tests

---

## Verification

```bash
# New Phase 3 tests
GOWORK=off go test ./backends/simplego/... -run TestExecuteDynamic_DotGeneral
GOWORK=off go test ./backends/simplego/... -run TestExecuteDynamic_ConvGeneral
GOWORK=off go test ./backends/simplego/... -run TestExecWithDynamicAxes_DotGeneral

# Existing dynamic shape tests (Phase 1)
GOWORK=off go test ./backends/simplego/... -run TestExecuteDynamic
GOWORK=off go test ./backends/simplego/... -run TestExecWithDynamicAxes

# Full backend tests
GOWORK=off go test ./backends/simplego/...

# Shape inference tests
GOWORK=off go test ./backends/shapeinference/...

# Graph/Exec tests
GOWORK=off go test ./pkg/core/graph/...
```
