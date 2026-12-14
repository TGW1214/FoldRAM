/* Optional x86-64 kernel for foldquery.py. All inputs stay bit-sliced.
 * Unsigned offsets fit in 48 bits combined, so even 65536 products fit u64.
 * Python handles the signed bases, cross-block sums and wider columns. */
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030B0000
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include <cpuid.h>

typedef uint64_t Word;
typedef const unsigned char *Bytes;
enum { MAX_WORDS = 1024, MAX_FILTERS = 64, EQ = 0, NE, LT, GE };
typedef struct { Bytes data; int bits; } Field;
typedef struct { Field field; int op; Word key; } Filter;
typedef struct { Word count, sum, low, high, sum_y, dot; } Stats;

/* FRQ plane starts need not be aligned. */
static inline Word load(Bytes p, int index) {
    Word value;
    memcpy(&value, p + index * sizeof(Word), sizeof(value));
    return value;
}

static int field(Py_buffer *buf, int words, Py_ssize_t offset, int bits, Field *out) {
    if (bits < 0 || bits > 64 || offset < 0 || offset > buf->len ||
        buf->len - offset < (Py_ssize_t)(8 * words * bits))
        return 0;
    out->data = (Bytes)buf->buf + offset;
    out->bits = bits;
    return 1;
}

static void apply(Word *selected, int words, Filter f) {
    Word test[MAX_WORDS];
    int equality = f.op == EQ || f.op == NE;
    memset(test, equality ? 255 : 0, words * sizeof(Word));
    for (int bit = 0; bit < f.field.bits; ++bit) {
        Bytes plane = f.field.data + 8 * words * bit;
        int one = (int)((f.key >> bit) & 1);
        if (equality) {
            Word flip = one ? 0 : UINT64_MAX;
            for (int i = 0; i < words; ++i)
                test[i] &= load(plane, i) ^ flip;
        } else if (one) {
            for (int i = 0; i < words; ++i)
                test[i] |= ~load(plane, i);
        } else {
            for (int i = 0; i < words; ++i)
                test[i] &= ~load(plane, i);
        }
    }
    Word invert = (f.op == NE || f.op == GE) ? UINT64_MAX : 0;
    for (int i = 0; i < words; ++i)
        selected[i] &= test[i] ^ invert;
}

/* Keep candidates for each extremum sharing its best high-bit prefix. */
static Word extreme(const Word *mask, int words, Field x, int high) {
    Word a[MAX_WORDS], b[MAX_WORDS];
    Word *best = a, *next = b, result = 0;
    memcpy(best, mask, words * sizeof(Word));
    Word flip = high ? 0 : UINT64_MAX;
    for (int bit = x.bits - 1; bit >= 0; --bit) {
        Bytes plane = x.data + 8 * words * bit;
        Word any = 0;
        for (int i = 0; i < words; ++i) {
            next[i] = best[i] & (load(plane, i) ^ flip);
            any |= next[i];
        }
        if (any) {
            Word *tmp = next;
            next = best;
            best = tmp;
        }
        if (!!any == high) result |= UINT64_C(1) << bit;
    }
    return result;
}

__attribute__((target("popcnt")))
static Stats compute(int n, int words, Field x, Field y, Filter *filters, int length) {
    Word mask[MAX_WORDS];
    memset(mask, 255, words * sizeof(Word));
    if (n % 64) mask[words - 1] = (UINT64_C(1) << (n % 64)) - 1;
    for (int k = 0; k < length; ++k)
        apply(mask, words, filters[k]);

    Stats result = {0};
    for (int i = 0; i < words; ++i)
        result.count += __builtin_popcountll(mask[i]);
    if (!result.count) return result;
    result.low = extreme(mask, words, x, 0);
    result.high = extreme(mask, words, x, 1);
    for (int j = 0; j < y.bits; ++j) {
        Bytes py = y.data + 8 * words * j;
        Word count = 0;
        for (int i = 0; i < words; ++i)
            count += __builtin_popcountll(mask[i] & load(py, i));
        result.sum_y += count << j;
    }
    for (int k = 0; k < x.bits; ++k) {
        Bytes px = x.data + 8 * words * k;
        Word count = 0;
        for (int i = 0; i < words; ++i)
            count += __builtin_popcountll(mask[i] & load(px, i));
        result.sum += count << k;
        for (int j = 0; j < y.bits; ++j) {
            Bytes py = y.data + 8 * words * j;
            count = 0;
            for (int i = 0; i < words; ++i)
                count += __builtin_popcountll(mask[i] & load(px, i) & load(py, i));
            result.dot += count << (j + k);
        }
    }
    return result;
}

static PyObject *aggregate(PyObject *self, PyObject *args) {
    Py_buffer buf;
    Py_ssize_t ox, oy;
    int n, bx, by;
    PyObject *plan;
    if (!PyArg_ParseTuple(args, "y*ininiO", &buf, &n, &ox, &bx, &oy, &by, &plan))
        return NULL;
    Field x, y;
    Filter filters[MAX_FILTERS];
    if (n < 1 || n > 65536 || !PyList_Check(plan)) goto invalid;
    int words = (n + 63) / 64;
    if (!field(&buf, words, ox, bx, &x) || !field(&buf, words, oy, by, &y) ||
        bx + by > 48) goto invalid;
    Py_ssize_t length = PyList_Size(plan);
    if (length < 0 || length > MAX_FILTERS) goto invalid;
    for (int k = 0; k < length; ++k) {
        Py_ssize_t offset;
        int bits, op;
        unsigned long long key;
        PyObject *item = PyList_GetItem(plan, k);
        if (!item || !PyTuple_Check(item)) goto invalid;
        if (!PyArg_ParseTuple(item, "niiK", &offset, &bits, &op, &key)) goto fail;
        if (!field(&buf, words, offset, bits, &filters[k].field) ||
            op < EQ || op > GE || (bits < 64 && (key >> bits))) goto invalid;
        filters[k].op = op;
        filters[k].key = key;
    }
    Stats r = compute(n, words, x, y, filters, (int)length);
    PyBuffer_Release(&buf);
    return Py_BuildValue("(KKKKKK)", (unsigned long long)r.count, (unsigned long long)r.sum,
                         (unsigned long long)r.low, (unsigned long long)r.high,
                         (unsigned long long)r.sum_y, (unsigned long long)r.dot);
invalid:
    PyErr_SetString(PyExc_ValueError, "Invalid FRQ aggregate parameters");
fail:
    PyBuffer_Release(&buf);
    return NULL;
}

static PyMethodDef methods[] = {
    {"aggregate", aggregate, METH_VARARGS, "Aggregate an FRQ block in offset space."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_foldbits", NULL, -1, methods};
PyMODINIT_FUNC PyInit__foldbits(void) {
    unsigned int a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_POPCNT)) {
        PyErr_SetString(PyExc_ImportError, "FRQ native acceleration requires POPCNT");
        return NULL;
    }
    return PyModule_Create(&module);
}
