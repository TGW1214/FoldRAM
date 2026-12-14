/* Optional reference scan for query_bench.py. Data is a packed array of
 * little-endian (store, units, price) int32 triples from the test generator.
 * Aggregate bounds are safe for all supported benchmark sizes. */
#include <stdint.h>
#include <stddef.h>

static inline void aggregate(const int32_t *data, size_t rows, int store,
                             int units, int equal, int weighted, int64_t *out) {
    int64_t count = 0, sum = 0, dot = 0;
    int32_t low = INT32_MAX, high = INT32_MIN;
    for (size_t i = 0; i < rows; ++i) {
        const int32_t *r = data + 3 * i;
        int match = (equal ? r[0] == store : r[0] >= store) & (r[1] >= units);
        count += match;
        sum += match ? r[2] : 0;
        int32_t lo = match ? r[2] : INT32_MAX;
        int32_t hi = match ? r[2] : INT32_MIN;
        low = lo < low ? lo : low;
        high = hi > high ? hi : high;
        if (weighted)
            dot += match ? (int64_t)r[2] * r[1] : 0;
    }
    out[0] = count;
    out[1] = sum;
    out[2] = low;
    out[3] = high;
    out[4] = dot;
}

__declspec(dllexport) void scan(const int32_t *data, size_t rows, int store,
                                int units, int mode, int64_t *out) {
    /* Select the loop once, so the compiler can specialize the predicate. */
    if (mode == 1)
        aggregate(data, rows, store, units, 1, 0, out);
    else if (mode == 2)
        aggregate(data, rows, store, units, 0, 1, out);
    else
        aggregate(data, rows, store, units, 0, 0, out);
}

/* A second, bandwidth-friendly reference. All three fields in both fixtures
 * fit signed 16 bits. Contiguous columns also avoid deinterleaving the data. */
static inline void columns(const int16_t *data, size_t rows, int s, int u,
                           int equal, int weighted, int64_t *out) {
    const int16_t *a = data, *b = a + rows, *v = b + rows;
    int64_t count = 0, sum = 0, dot = 0;
    int low = INT32_MAX, high = INT32_MIN;
#if defined(__clang__)
#pragma clang loop vectorize_width(8) interleave_count(2)
#endif
    for (size_t i = 0; i < rows; ++i) {
        int match = (equal ? a[i] == s : a[i] >= s) & (b[i] >= u);
        count += match;
        sum += match ? v[i] : 0;
        int lo = match ? v[i] : INT32_MAX;
        int hi = match ? v[i] : INT32_MIN;
        low = lo < low ? lo : low;
        high = hi > high ? hi : high;
        if (weighted)
            dot += match ? (int)v[i] * b[i] : 0;
    }
    out[0] = count;
    out[1] = sum;
    out[2] = low;
    out[3] = high;
    out[4] = dot;
}

__declspec(dllexport) void compact_scan(const int16_t *data, size_t rows, int s,
                                        int u, int mode, int64_t *out) {
    if (mode == 1)
        columns(data, rows, s, u, 1, 0, out);
    else if (mode == 2)
        columns(data, rows, s, u, 0, 1, out);
    else
        columns(data, rows, s, u, 0, 0, out);
}
