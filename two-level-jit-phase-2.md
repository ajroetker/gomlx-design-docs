# Phase 2: Buffer Pool with Power-of-2 Bucketing

## Context

Phase 0 added named dynamic axes to shapes. Phase 1 (branch `feat/dynamic-phase-1`) added `ShapeSpecialization` -- a mechanism that lets a single compiled graph serve multiple concrete shape bindings at runtime.

**Problem**: The buffer pool in `backends/simplego/buffers.go` keys `sync.Pool` entries by exact `(dtype, length)`. With dynamic shapes, different input sizes (batch=33, batch=45, batch=100) produce different buffer sizes at every graph node. Each unique size creates a separate pool that rarely gets reused, causing excessive allocation.

**Solution**: Power-of-2 bucketing. Round pool keys up to the nearest power of 2. Sizes 33 and 45 both map to pool key 64. At most 2x memory overhead, much better pool reuse.

---

## Files Summary

| File | Action | Description |
|------|--------|-------------|
| `backends/simplego/buffers.go` | MODIFY | Add `bucketSize`, `subSliceFlat`, `fullCapFlat`; modify `getBufferPool`, `getBuffer`, `putBuffer` |
| `backends/simplego/buffers_test.go` | MODIFY | Add bucketing tests; existing tests pass unchanged |

**No other files change.** All operator files, `function_exec.go`, `exec.go`, `specialization.go`, generated files -- all untouched. The bucketing is fully encapsulated in the pool get/put layer.

---

## Design

### Key invariant

`len(flat)` MUST always equal the actual (not bucketed) element count. Operators use `len(flat)` and `range flat` everywhere. The bucketing only affects pool key management. After getting a buffer from the pool, `flat` is sub-sliced to the actual requested length. Before returning to the pool, `flat` is restored to full (bucketed) capacity.

### New functions

**1. `bucketSize(size int) int`** -- round up to next power of 2

```go
func bucketSize(size int) int {
    if size <= 1 {
        return size
    }
    return 1 << bits.Len(uint(size - 1))
}
```

Add `"math/bits"` import.

**2. `subSliceFlat(flat any, length int) any`** -- sub-slice to actual length, preserving capacity

Type switch with fast paths for all 13 types in `SupportedTypesConstraints` (same pattern as `makeSliceForDType` and `copyFlat`), plus reflection fallback. Each case: `case []float32: return s[:length]`.

**3. `fullCapFlat(flat any) any`** -- restore to full backing-array capacity

Same type switch pattern. Each case: `case []float32: return s[:cap(s)]`.

### Modified functions

**4. `getBufferPool`** -- bucket the key

```go
func (b *Backend) getBufferPool(dtype dtypes.DType, length int) *sync.Pool {
    bucketed := bucketSize(length)
    key := bufferPoolKey{dtype: dtype, length: bucketed}
    // ... LoadOrStore with New allocating makeSliceForDType(dtype, bucketed) ...
}
```

**5. `getBuffer`** -- sub-slice flat after pool.Get

```go
func (b *Backend) getBuffer(dtype dtypes.DType, length int) (*Buffer, error) {
    // ... existing finalized check ...
    pool := b.getBufferPool(dtype, length)
    buf := pool.Get().(*Buffer)
    buf.inUse = true
    if length > 0 {
        buf.flat = subSliceFlat(buf.flat, length)
    }
    return buf, nil
}
```

**6. `putBuffer`** -- restore full capacity before pool.Put

```go
func (b *Backend) putBuffer(buffer *Buffer) {
    // ... existing guards ...
    buffer.inUse = false
    buffer.flat = fullCapFlat(buffer.flat)
    pool := b.getBufferPool(buffer.shape.DType, buffer.shape.Size())
    pool.Put(buffer)
}
```

`putBuffer` calls `getBufferPool(dtype, actualSize)` which buckets internally: `bucketSize(33) == 64` routes back to the correct pool.

### Why existing code is unaffected

- `getBufferForShape` → calls `getBuffer(shape.DType, shape.Size())`, then sets `buf.shape = shape`. Sub-sliced flat has `len == shape.Size()`. Correct.
- `cloneBuffer` → calls `getBuffer`, then `copyFlat`. Both sides have actual length. `copy()` copies `min(len(dst), len(src))`. Correct.
- `NewBuffer`, `BufferFromFlatData`, `NewSharedBuffer` → all flow through `getBuffer`. Correct.
- `BufferFinalize` → calls `putBuffer`. Capacity restored before pool return. Correct.
- `mutableBytes` → uses `len(flat)` which is the actual length after sub-slicing. Correct.
- `Fill` / `fillBufferGeneric` → iterates `range flat` (actual length). Correct.
- All operators → iterate `range flat` or use `len(flat)`. All see actual length. Correct.
- In-place reuse (unary/binary ops) → reused buffer already has correct actual length. Correct.

---

## Tests

### Existing tests pass unchanged

- `TestBuffers_Bytes`: requests length 3, sub-sliced to 3; `require.Len(t, buf.flat.([]int32), 3)` still holds.
- `TestBuffers_Fill`: same reasoning.
- All `specialization_test.go` tests, all operator tests -- all work through `getBuffer`/`putBuffer`.

### New tests

1. **`TestBucketSize`** -- table-driven: 0→0, 1→1, 2→2, 3→4, 4→4, 5→8, 33→64, 64→64, 65→128, 1024→1024, 1025→2048
2. **`TestSubSliceFlat`** -- verify `len`, `cap`, and element values after sub-slicing
3. **`TestFullCapFlat`** -- verify capacity restoration
4. **`TestBufferPoolBucketing`** -- get size 3, put back, get size 4 (same bucket 4) → same `*Buffer` pointer reused
5. **`TestBufferPoolBucketing_MutableBytes`** -- verify `mutableBytes()` returns correct byte count with sub-sliced flat

---

## Verification

```bash
# Unit tests for buffer pool
GOWORK=off go test ./backends/simplego/... -run TestBucket
GOWORK=off go test ./backends/simplego/... -run TestBuffers

# Full backend tests (includes dynamic shape tests from Phase 1)
GOWORK=off go test ./backends/simplego/...

# Shape tests (regression)
GOWORK=off go test ./pkg/core/shapes/...

# Graph/Exec tests
GOWORK=off go test ./pkg/core/graph/...
```
