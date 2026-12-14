/* Benchmark-only bridge to the official, unmodified Zstd v1.5.7
 * contrib/seekable_format reader. We pin the read-only compressed mapping
 * and let ZSTD_seekable_decompress write directly into the Python result. */
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030B0000
#include <Python.h>
#include <zstd.h>
#include <zstd_seekable.h>

typedef struct {
    ZSTD_seekable *reader;
    Py_buffer input;
    unsigned long long size;
} State;

static const char name[] = "native_seek.v157";

static void release(State *s) {
    ZSTD_seekable_free(s->reader);
    PyBuffer_Release(&s->input);
    PyMem_Free(s);
}

static void destroy(PyObject *capsule) {
    State *s = PyCapsule_GetPointer(capsule, name);
    if (s) release(s);
}

static PyObject *open_buffer(PyObject *self, PyObject *obj) {
    State *s = PyMem_Calloc(1, sizeof(*s));
    if (!s) return PyErr_NoMemory();
    if (PyObject_GetBuffer(obj, &s->input, PyBUF_SIMPLE) < 0) {
        PyMem_Free(s);
        return NULL;
    }
    s->reader = ZSTD_seekable_create();
    if (!s->reader) {
        PyBuffer_Release(&s->input);
        PyMem_Free(s);
        return PyErr_NoMemory();
    }
    size_t rc = ZSTD_seekable_initBuff(s->reader, s->input.buf, (size_t)s->input.len);
    if (ZSTD_isError(rc)) {
        release(s);
        PyErr_SetString(PyExc_ValueError, ZSTD_getErrorName(rc));
        return NULL;
    }
    unsigned n = ZSTD_seekable_getNumFrames(s->reader);
    if (n) {
        s->size = ZSTD_seekable_getFrameDecompressedOffset(s->reader, n-1) +
                  ZSTD_seekable_getFrameDecompressedSize(s->reader, n-1);
    }
    PyObject *capsule = PyCapsule_New(s, name, destroy);
    if (!capsule) { release(s); return NULL; }
    return Py_BuildValue("(NKI)", capsule, s->size, n);
}

static PyObject *read_at(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t offset, length;
    if (!PyArg_ParseTuple(args, "Onn", &capsule, &offset, &length)) return NULL;
    State *s = PyCapsule_GetPointer(capsule, name);
    if (!s) return NULL;
    if (offset < 0 || length < 0 || (size_t)offset > s->size ||
        (size_t)length > s->size - offset) {
        PyErr_SetString(PyExc_ValueError, "Invalid seekable byte range");
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, length);
    if (!out || !length) return out;
    size_t rc = ZSTD_seekable_decompress(s->reader, PyBytes_AsString(out),
                                          (size_t)length, (size_t)offset);
    if (ZSTD_isError(rc) || rc != (size_t)length) {
        Py_DECREF(out);
        PyErr_SetString(PyExc_ValueError, ZSTD_isError(rc) ?
                        ZSTD_getErrorName(rc) : "Short seekable read");
        return NULL;
    }
    return out;
}

/* Full table scans know the uncompressed byte count. One allocation, even
 * for a concatenation of frames ending in a skippable seek table. */
static PyObject *decode_all(PyObject *self, PyObject *args) {
    const char *src;
    Py_ssize_t len, expected;
    if (!PyArg_ParseTuple(args, "y#n", &src, &len, &expected)) return NULL;
    if (expected < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid decompressed length");
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, expected);
    if (!out) return NULL;
    size_t rc = ZSTD_decompress(PyBytes_AsString(out), (size_t)expected, src, (size_t)len);
    if (ZSTD_isError(rc) || rc != (size_t)expected) {
        Py_DECREF(out);
        PyErr_SetString(PyExc_ValueError, ZSTD_isError(rc) ?
                        ZSTD_getErrorName(rc) : "Unexpected decoded length");
        return NULL;
    }
    return out;
}

static PyMethodDef methods[] = {
    {"decode_all", decode_all, METH_VARARGS, "Decode all frames with a known output size."},
    {"open_buffer", open_buffer, METH_O, "Initialize on mapped compressed bytes."},
    {"read_at", read_at, METH_VARARGS, "Decode a byte range using ZSTD_seekable_decompress."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_zstdseek", NULL, -1, methods};
PyMODINIT_FUNC PyInit__zstdseek(void) { return PyModule_Create(&module); }
