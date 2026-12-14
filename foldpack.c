/* Optional Windows x64 FRQ writer, stable Python ABI. The byte layout and
 * zero-padded tail match foldquery._encode, including 64-bit delta spans. */
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030B0000
#include <Python.h>
#include <stdint.h>
#include <string.h>

enum { ROWS = 65536, COLS = 256 };

static inline int64_t value(const void *src, size_t index, int packed32) {
    if (packed32) {
        int32_t v;
        memcpy(&v, (const unsigned char *)src + 4 * index, 4);
        return v;
    }
    return ((const int64_t *)src)[index];
}

/* The eight bytes become eight planes, one bit per row, row 0 in bit 0. */
static inline uint64_t transpose(uint64_t x) {
    uint64_t t = (x ^ (x >> 7)) & UINT64_C(0x00AA00AA00AA00AA);
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & UINT64_C(0x0000CCCC0000CCCC);
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & UINT64_C(0x00000000F0F0F0F0);
    return x ^ t ^ (t << 28);
}

static PyObject *pack(const void *src, int n, int width, int packed32) {
    int64_t base[COLS];
    int bits[COLS];
    int stride = (n + 63) / 64 * 8;
    Py_ssize_t size = 0;
    for (int c = 0; c < width; c++) {
        int64_t lo = INT64_MAX, hi = INT64_MIN;
        for (int i = 0; i < n; i++) {
            int64_t x = value(src, i * width + c, packed32);
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        base[c] = lo;
        uint64_t span = (uint64_t)hi - (uint64_t)lo;
        bits[c] = span ? 64 - __builtin_clzll(span) : 0;
        size += 9 + bits[c] * stride;
    }

    PyObject *result = PyBytes_FromStringAndSize(NULL, size);
    if (!result) return NULL;
    unsigned char *dst = (unsigned char *)PyBytes_AsString(result);
    for (int c = 0; c < width; c++) {
        memcpy(dst, &base[c], 8);
        dst[8] = (unsigned char)bits[c];
        dst += 9;
        if (!bits[c]) continue;
        if (n % 64) {
            for (int j = 0; j < bits[c]; j++)
                memset(dst + j * stride + stride - 8, 0, 8);
        }
        for (int row = 0; row < n; row += 8) {
            uint64_t delta[8] = {0};
            for (int i = 0; i < 8 && row + i < n; i++)
                delta[i] = (uint64_t)value(src, (row+i) * width + c, packed32) - (uint64_t)base[c];
            for (int bit = 0; bit < bits[c]; bit += 8) {
                uint64_t bytes = 0;
                for (int i = 0; i < 8; i++)
                    bytes |= ((delta[i] >> bit) & 255) << (8*i);
                uint64_t planes = transpose(bytes);
                for (int j = 0; j < 8 && bit + j < bits[c]; j++)
                    dst[(bit+j) * stride + row/8] = (unsigned char)(planes >> (8*j));
            }
        }
        dst += bits[c] * stride;
    }
    return result;
}

static int integer(PyObject *item, int64_t *out) {
    if (!PyLong_CheckExact(item)) return 0;
    int overflow;
    *out = PyLong_AsLongLongAndOverflow(item, &overflow);
    return !overflow && !PyErr_Occurred();
}

/* Preserve csv.reader for quoting and line numbers. Accept exactly the
 * ASCII signed decimal grammar after Python's Unicode strip operation. */
static int decimal(PyObject *item, int64_t *out) {
    PyObject *trimmed = NULL;
    Py_ssize_t length;
    const char *s = PyUnicode_AsUTF8AndSize(item, &length);
    if (!s) return -1;
    if (length && ((s[0] != '+' && s[0] != '-' && (s[0] < '0' || s[0] > '9')) ||
                   s[length-1] < '0' || s[length-1] > '9')) {
        trimmed = PyObject_CallMethod(item, "strip", NULL);
        if (!trimmed) return -1;
        s = PyUnicode_AsUTF8AndSize(trimmed, &length);
        if (!s) { Py_DECREF(trimmed); return -1; }
    }
    int negative = length && s[0] == '-';
    Py_ssize_t first = length && (s[0] == '+' || negative);
    int status = -1;
    if (length > first) {
        uint64_t magnitude = 0;
        for (Py_ssize_t i = first; i < length; i++) {
            if (s[i] < '0' || s[i] > '9') goto done;
            magnitude = magnitude * 10 + (s[i] - '0');
        }
        if (length - first > 19) {
            /* Long runs of leading zeros and Python's int digit limit. */
            PyObject *v = PyNumber_Long(trimmed ? trimmed : item);
            if (!v) goto done;
            status = integer(v, out);
            Py_DECREF(v);
        } else if (magnitude <= (uint64_t)INT64_MAX + negative) {
            *out = magnitude > INT64_MAX ? INT64_MIN :
                   (negative ? -(int64_t)magnitude : (int64_t)magnitude);
            status = 1;
        } else {
            status = 0;
        }
    }
done:
    Py_XDECREF(trimmed);
    return status;
}

static PyObject *rows(PyObject *self, PyObject *args) {
    PyObject *source, *row = NULL;
    Py_ssize_t first;
    int width, csv;
    if (!PyArg_ParseTuple(args, "Oinp", &source, &width, &first, &csv)) return NULL;
    if (width < 1 || width > COLS || first < 1 || first > PY_SSIZE_T_MAX - ROWS ||
        !PyIter_Check(source)) {
        PyErr_SetString(PyExc_ValueError, "Invalid FRQ row iterator or dimensions");
        return NULL;
    }
    int64_t *input = NULL;
    int n = 0, capacity = 0;
    while (n < ROWS && (row = PyIter_Next(source))) {
        if (n == capacity) {
            capacity = capacity ? 2 * capacity : ROWS / width;
            if (capacity > ROWS) capacity = ROWS;
            int64_t *p = PyMem_Realloc(input, (size_t)capacity * width * sizeof(int64_t));
            if (!p) { PyErr_NoMemory(); goto failed; }
            input = p;
        }
        int list = PyList_Check(row);
        if (list ? PyList_Size(row) != width :
            (!PyTuple_Check(row) || PyTuple_Size(row) != width)) goto bad_row;
        for (int i = 0; i < width; i++) {
            PyObject *v = list ? PyList_GetItem(row, i) : PyTuple_GetItem(row, i);
            int64_t *dest = input + n * width + i;
            if (!v) goto failed;
            int ok = csv ? decimal(v, dest) : integer(v, dest);
            if (ok <= 0) {
                if (PyErr_Occurred()) goto failed;
                if (ok < 0) {
                    PyObject *line = PyObject_GetAttrString(source, "line_num");
                    if (!line) goto failed;
                    PyErr_Format(PyExc_ValueError, "Expected decimal integers at CSV line %S", line);
                    Py_DECREF(line);
                    goto failed;
                }
                goto bad_row;
            }
        }
        Py_CLEAR(row);
        n++;
    }
    if (PyErr_Occurred()) goto failed;
    PyObject *data = n ? pack(input, n, width, 0) : PyBytes_FromStringAndSize(NULL, 0);
    PyMem_Free(input);
    if (!data) return NULL;
    return Py_BuildValue("(iN)", n, data);

bad_row:
    PyErr_Format(PyExc_ValueError, "Row %zd must contain %d signed 64-bit integers", first+n, width);
failed:
    Py_XDECREF(row);
    PyMem_Free(input);
    return NULL;
}

static PyObject *int32_rows(PyObject *self, PyObject *args) {
    Py_buffer buf;
    int width;
    if (!PyArg_ParseTuple(args, "y*i", &buf, &width)) return NULL;
    PyObject *data = NULL;
    if (width < 1 || width > COLS || buf.len <= 0 || buf.len > ROWS * width * 4 ||
        buf.len % (4 * width)) {
        PyErr_SetString(PyExc_ValueError, "Invalid FRQ int32 block size");
    } else {
        data = pack(buf.buf, (int)(buf.len / (4 * width)), width, 1);
    }
    PyBuffer_Release(&buf);
    return data;
}

static PyMethodDef methods[] = {
    {"rows", rows, METH_VARARGS, "Read and encode up to 65536 integer or CSV rows."},
    {"int32", int32_rows, METH_VARARGS, "Encode a block of little-endian int32 rows."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_foldpack", NULL, -1, methods};
PyMODINIT_FUNC PyInit__foldpack(void) { return PyModule_Create(&module); }
