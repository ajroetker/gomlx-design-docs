# Phase 0: Named Axes Foundation for GoMLX

## Context

GoMLX currently recompiles the entire graph for every unique set of input shapes (see `Exec` cache in `pkg/core/graph/exec.go`). For workloads with variable batch sizes or sequence lengths, this causes repeated compilation overhead. The two-level JIT design (see `two-level-jit.md`) solves this by compiling graph structure once with symbolic shapes, then cheaply specializing per concrete shape.

Phase 0 lays the foundation: adding named dynamic axes to `shapes.Shape`, introducing axis bindings for resolving dynamic dims at runtime, and propagating axis names through shape inference. No execution-path changes yet.

## Sub-phases

### Phase 0a: Shape struct extension

**Files to modify:**

- `pkg/core/shapes/shapes.go` — Add `AxisNames` field, update core methods
- `pkg/core/shapes/iter.go` — Guard `Strides()`, `Iter()`, `IterOn()`, `IterOnAxes()` against dynamic dims

**New files:**

- `pkg/core/shapes/dynamic.go` — `DynamicDim` constant, `MakeDynamic()`, helper methods
- `pkg/core/shapes/dynamic_test.go` — Tests for all new functionality

**Changes to `shapes.go`:**

1. Add `AxisNames []string` field to `Shape` struct (after `Dimensions`, before `TupleShapes`). Tag: `json:"axis_names,omitempty"`. Default `nil` means "no axis names" — all existing shapes are unaffected.

2. Update `Equal()` (line 188): After dimensions match, compare `AxisNames`. Treat `nil` and all-empty-strings as equivalent for backward compat.

3. `EqualDimensions()` — No change. It ignores DType and should also ignore AxisNames.

4. Update `Clone()` (line 240): Add `s2.AxisNames = slices.Clone(s.AxisNames)`.

5. Update `String()` (line 132): When `AxisNames` is non-nil, show `name=-1` for named dynamic axes and `name=N` for named static axes. Examples:
   - `(Float32)[batch=-1 512]`
   - `(Float32)[batch=32 seq_len=128 768]`

6. Update `Size()` (line 147): Panic if any dimension is `-1`.

7. Update `GobSerialize()` (line 253): Encode a `bool` flag `hasAxisNames`, then encode `AxisNames` if true. This maintains backward compat with old serialized data.

8. Update `GobDeserialize()` (line 279): Decode the `hasAxisNames` flag, then decode `AxisNames` if true.

9. Update `ConcatenateDimensions()` (line 307): Also concatenate `AxisNames` when either input has them.

**New file `dynamic.go`:**

```go
const DynamicDim = -1

func MakeDynamic(dtype dtypes.DType, dimensions []int, axisNames []string) Shape
func (s Shape) IsDynamicDim(axis int) bool
func (s Shape) HasDynamicDims() bool
func (s Shape) AxisName(axis int) string
func (s Shape) WithAxisNames(names ...string) Shape
func axisNamesEqual(a, b []string) bool  // nil == all-empty-strings
```

`MakeDynamic` validates: `len(axisNames)` must equal `len(dimensions)`. Dynamic dims (`-1`) must have a non-empty axis name. Static dims must be >= 0.

**Changes to `iter.go`:**

Add `HasDynamicDims()` guard at the top of `Strides()`, `Iter()`, `IterOn()`, `IterOnAxes()`. Panic with a clear message.

**Changes to `asserts.go`:**

No code changes. Add a doc comment on `UncheckedAxis` noting the distinction: `UncheckedAxis (-1)` is used in assertion arguments to mean "don't check this axis", while `DynamicDim (-1)` in `Shape.Dimensions` means "unknown at compile time". Same value, different contexts.

---

### Phase 0b: Axis bindings and resolution

**New files:**

- `pkg/core/shapes/bindings.go` — `AxisBindings` type and all resolution logic
- `pkg/core/shapes/bindings_test.go` — Tests

**Types and functions:**

```go
type AxisBindings map[string]int

func (b AxisBindings) Key() string                                    // stable string key for map lookups
func (s Shape) Resolve(bindings AxisBindings) Shape                   // replace -1 dims with bound values
func ExtractBindings(template, concrete Shape) (AxisBindings, error)  // extract bindings from concrete shape
func MergeBindings(all ...AxisBindings) (AxisBindings, error)         // merge, error on conflicts
func UnifyAxisName(name1, name2 string) (string, error)               // "" + "batch" = "batch", "a" + "b" = error
func UnifyAxisNames(s1, s2 Shape) ([]string, error)                   // per-axis unification for same-rank shapes
```

`Resolve` keeps `AxisNames` on the output (for provenance/debugging). The resolved shape has all dims >= 0 but retains names.

`Key()` produces a deterministic string like `"batch=32,seq_len=128"` by sorting axis names alphabetically.

---

### Phase 0c: Shape inference with axis names

**Files to modify:**

- `backends/shapeinference/shapeinference.go` — Update shape inference functions
- `backends/shapeinference/shapeinference_test.go` — Add axis name test cases

**Propagation rules by operation:**

| Operation | AxisNames behavior |
|-----------|-------------------|
| BinaryOp (binaryOpImpl) | Unify per-axis names from lhs/rhs. Also handle `-1` dims: if either is `-1`, output is `-1` (unless the other is `1` for broadcast) |
| ComparisonOp | Via binaryOpImpl, then DType → Bool |
| UnaryOp | Inherit operand names (no change needed, value copy) |
| WhereOp | Unify non-scalar condition names with onTrue/onFalse names |
| ReshapeOp | Names lost (set to nil). Error if operand has dynamic dims for now |
| TransposeOp | Permute names using same permutation as dimensions |
| BroadcastOp | Prepend empty strings for prefix dims, keep operand names |
| ReduceOp | Remove names for reduced axes, keep rest |
| ConcatenateOp | Unify non-concat axis names. Concat axis: keep name if all inputs agree, else drop |
| SliceOp | Preserve names (axes just shrink) |
| ArgMinMaxOp | Remove name for reduced axis |
| ReduceWindowOp | Preserve names (spatial reduction shrinks but keeps axes) |
| ScatterOp | Output = operand, names preserved |
| Gather | Names lost (complex reindexing) |
| ConvGeneralOp | Names lost for Phase 0 (complex axis remapping — defer to later) |

**Key change to `binaryOpImpl`** (line 223-250): The dimension loop needs dynamic-dim awareness:

```go
for axis := range output.Rank() {
    lhsDim := lhsShape.Dimensions[axis]
    rhsDim := rhsShape.Dimensions[axis]
    if lhsDim == -1 || rhsDim == -1 {
        if lhsDim == 1 {
            output.Dimensions[axis] = rhsDim
        } else if rhsDim == 1 {
            output.Dimensions[axis] = lhsDim
        } else {
            output.Dimensions[axis] = -1
        }
        continue
    }
    // existing static logic unchanged
}
// Then unify axis names if either shape has them
```

## Verification

After each sub-phase:

```bash
# Run shapes package tests
cd /Users/ajroetker/go/src/github.com/gomlx/gomlx && go test ./pkg/core/shapes/...

# Run shape inference tests
cd /Users/ajroetker/go/src/github.com/gomlx/gomlx && go test ./backends/shapeinference/...

# Run full test suite to check for regressions
cd /Users/ajroetker/go/src/github.com/gomlx/gomlx && go test ./...
```

Key things to verify:
- All existing tests pass unchanged (backward compatibility)
- `Make()` callers are unaffected (AxisNames defaults to nil)
- Struct literal construction like `Shape{DType: ..., Dimensions: ...}` still works (AxisNames defaults to nil)
- Gob deserialization of old data (without AxisNames) still works
- `Size()`, `Strides()`, `Iter()` panic on dynamic shapes with clear messages
