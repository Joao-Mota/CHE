# Second Experiments Guide

## Overview

The Second Experiments focus on optimizing the `select_k_nearest` function and modifying the code to avoid storing all distances.

---

## Current Implementation Analysis

### Current Algorithm: **Selection Sort** (O(k × n))

**Current `select_k_nearest` (lines 199-224 in knn.c):**
- Uses **selection sort**: Finds the minimum k times
- **Problem**: Still stores ALL distances in `dist_points[num_points]` array
- For each of k positions, scans remaining array to find minimum

**Current `get_k_NN` (lines 232-285):**
- Calculates ALL distances first (lines 244-273)
- Stores them in `dist_points[num_points]` array
- Then calls `select_k_nearest` to find k smallest

---

## Task Breakdown

### **Task 1: Analyze `select_k_nearest` Options**

**For generic k:**
- Current: Selection sort (O(k × n))
- Better options:
  - **Insertion sort**: O(k × n) but better cache behavior, simpler
  - **Partial quicksort**: O(n + k log k) average case
  - **Heap-based**: O(n log k) - maintain max-heap of size k
  - **Quickselect**: O(n) average case

**For k=3:**
- Current: Specialized version with manual comparisons (already optimized)
- Better options:
  - **Insertion sort**: Simple, cache-friendly for small k
  - **Manual comparisons**: Current approach is already good
  - **Fixed-size array**: Keep only 3 elements, insert in sorted order

**Analysis to write:**
- Compare time complexity
- Compare memory usage
- Consider cache behavior
- Consider code simplicity

---

### **Task 2: Modify Code to Avoid Storing All Distances**

**Current problem:**
```c
BestPoint dist_points[num_points];  // Stores ALL distances
for (int i = 0; i < num_points; i++) {
    // Calculate distance
    dist_points[i].distance = distance;  // Store ALL
}
select_k_nearest(dist_points, num_points, k);  // Then find k smallest
```

**Solution:**
- Only maintain k best distances as you iterate
- Use insertion sort to keep k-best sorted
- When a new distance is smaller than the k-th best, insert it

**New approach:**
```c
BestPoint best_k[k];  // Only store k best
// Initialize with first k points
// For each remaining point:
//   - Calculate distance
//   - If distance < worst in best_k:
//     - Insert into best_k using insertion sort
```

**Benefits:**
- Memory: O(k) instead of O(n)
- Cache: Better locality
- Early termination possible (if k-th best is very small)

---

### **Task 3: Implement Insertion Sort Versions**

**3.1 Generic `select_k_nearest` with insertion sort:**

```c
void select_k_nearest_insertion(BestPoint *dist_points, int num_points, K_TYPE k) {
    // Sort first k elements
    // For each remaining element:
    //   - If smaller than k-th element:
    //     - Insert in correct position, shift others
}
```

**3.2 Modified `get_k_NN` that avoids storing all distances:**

```c
void get_k_NN_optimized(Point *new_point, Point *known_points, int num_points,
    BestPoint *best_points, K_TYPE k, int num_features) {
    
    BestPoint best_k[k];  // Only k elements
    
    // Initialize with first k points
    // For each remaining point:
    //   - Calculate distance
    //   - If better than worst in best_k:
    //     - Insert using insertion sort
}
```

**3.3 Specialized `select_3_nearest` with insertion sort:**

```c
void select_3_nearest_insertion(BestPoint *dist_points, int num_points) {
    // Keep only 3 best, use insertion sort
    // Optimized for k=3 case
}
```

**3.4 Specialized `get_3_NN` that avoids storing all distances:**

```c
void get_3_NN_optimized(Point *new_point, Point *known_points, int num_points,
    BestPoint *best_points, int num_features) {
    
    BestPoint best_3[3];  // Only 3 elements
    
    // Initialize with first 3
    // For each remaining point:
    //   - Calculate distance
    //   - If better than worst of 3:
    //     - Insert in sorted order
}
```

---

### **Task 4: Integrate and Evaluate**

**Steps:**

1. **Add new functions to `knn.c` and `knn.h`**
   - Add insertion sort versions
   - Add optimized versions that don't store all distances

2. **Add preprocessor flags to control which version to use:**
   ```c
   #ifndef USE_INSERTION_SORT
   #define USE_INSERTION_SORT 0  // 0: original, 1: insertion sort
   #endif
   
   #ifndef AVOID_STORE_ALL
   #define AVOID_STORE_ALL 0  // 0: store all, 1: only k best
   #endif
   ```

3. **Modify `run_experiments.py` to include new variants:**
   - Add new parameter: `USE_INSERTION_SORT` ∈ {0, 1}
   - Add new parameter: `AVOID_STORE_ALL` ∈ {0, 1}
   - Generate combinations with these new flags

4. **Run experiments:**
   - Original (baseline)
   - Insertion sort, store all
   - Insertion sort, avoid store all
   - Compare execution time, accuracy, memory usage

5. **Analyze results:**
   - Compare speedups
   - Compare memory usage
   - Check if accuracy is maintained

---

## Implementation Plan

### Phase 1: Analysis (Task 1)
- Write analysis document comparing algorithms
- Focus on insertion sort vs selection sort
- Consider memory vs time trade-offs

### Phase 2: Code Modification (Task 2)
- Implement optimized `get_k_NN` that only stores k best
- Test correctness

### Phase 3: Insertion Sort Implementation (Task 3)
- Implement `select_k_nearest_insertion`
- Implement `select_3_nearest_insertion`
- Implement optimized versions

### Phase 4: Integration (Task 4)
- Add preprocessor flags
- Update Makefile
- Update `run_experiments.py`
- Run full experiment grid
- Analyze results

---

## Expected Outcomes

1. **Memory reduction**: O(n) → O(k) for distance storage
2. **Potential speedup**: Better cache behavior, less memory traffic
3. **Code variants**: Multiple implementations to compare
4. **Analysis**: Understanding of trade-offs between algorithms

---

## Next Steps

1. Start with Task 1: Write analysis document
2. Implement Task 2: Optimized version without storing all distances
3. Implement Task 3: Insertion sort versions
4. Integrate Task 4: Add to experiment script and run

