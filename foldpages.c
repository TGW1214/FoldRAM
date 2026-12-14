/* Optional FRX page decoder. Reuse one bounded Zstd context per Image.
 * No borrowed mapping or Python references survive a decode call.
 * Build against the unmodified Zstandard sources with build_seek.ps1 -Pages. */
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030B0000
#include <Python.h>
#include <stdint.h>
#include <string.h>
#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>

#define DCTX "foldpages.context"
#define DDICT "foldpages.dictionary"
#define PAGE 4096
#define DICT_SIZE 65536

static void free_context(PyObject *capsule) {
    ZSTD_freeDCtx(PyCapsule_GetPointer(capsule, DCTX));
}
static void free_dictionary(PyObject *capsule) {
    ZSTD_freeDDict(PyCapsule_GetPointer(capsule, DDICT));
}

static PyObject *context(PyObject *self, PyObject *unused) {
    ZSTD_DCtx *ctx = ZSTD_createDCtx();
    if (!ctx) return PyErr_NoMemory();
    PyObject *result = PyCapsule_New(ctx, DCTX, free_context);
    if (!result) ZSTD_freeDCtx(ctx);
    return result;
}

static PyObject *dictionary(PyObject *self, PyObject *data) {
    char *src;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(data, &src, &size) < 0) return NULL;
    if (size != DICT_SIZE) {
        PyErr_SetString(PyExc_ValueError, "Wrong FRX dictionary size");
        return NULL;
    }
    /* Match the legacy Python encoder, including formatted dictionaries. */
    ZSTD_DDict *dict = ZSTD_createDDict(src, size);
    if (!dict) {
        PyErr_SetString(PyExc_ValueError, "Cannot load FRX dictionary");
        return NULL;
    }
    PyObject *result = PyCapsule_New(dict, DDICT, free_dictionary);
    if (!result) ZSTD_freeDDict(dict);
    return result;
}

static PyObject *inflate(ZSTD_DCtx *ctx, const char *src, Py_ssize_t n,
                         Py_ssize_t length, ZSTD_DDict *dict) {
    /* One frame exactly. In particular, a valid frame followed by a skippable
     * frame must be rejected even when its decoded bytes have the right CRC. */
    ZSTD_frameHeader hdr;
    if (length <= 0 || length > PAGE || n <= 0 || n > PAGE ||
        ZSTD_getFrameHeader(&hdr, src, n) != 0 || hdr.frameType != ZSTD_frame ||
        hdr.windowSize > (1U << 20) || ZSTD_findFrameCompressedSize(src, n) != (size_t)n) {
        PyErr_SetString(PyExc_ValueError, "Invalid FRX Zstd frame");
        return NULL;
    }
    PyObject *raw = PyBytes_FromStringAndSize(NULL, length);
    if (!raw) return NULL;
    char *out = PyBytes_AsString(raw);
    size_t written = dict ? ZSTD_decompress_usingDDict(ctx, out, length, src, n, dict)
                          : ZSTD_decompressDCtx(ctx, out, length, src, n);
    if (written != (size_t)length) {
        Py_DECREF(raw);
        PyErr_SetString(PyExc_ValueError, "Cannot decode FRX page");
        return NULL;
    }
    return raw;
}

static PyObject *inflate_page(PyObject *self, PyObject *args) {
    PyObject *state, *ref = Py_None;
    const char *src;
    Py_ssize_t n, length;
    if (!PyArg_ParseTuple(args, "Oy#n|O", &state, &src, &n, &length, &ref))
        return NULL;
    ZSTD_DCtx *ctx = PyCapsule_GetPointer(state, DCTX);
    if (!ctx) return NULL;
    ZSTD_DDict *dict = NULL;
    if (ref != Py_None) {
        dict = PyCapsule_GetPointer(ref, DDICT);
        if (!dict) return NULL;
    }
    return inflate(ctx, src, n, length, dict);
}

/* Direct path for independent full pages in a mapped FRX. The Python
 * reader retains ownership of the dictionary cache and short final page. */
static PyObject *mapped_page(PyObject *self, PyObject *args) {
    PyObject *state, *crc32, *rows;
    Py_buffer view;
    Py_ssize_t pos, start;
    if (!PyArg_ParseTuple(args, "Oy*nnOO", &state, &view, &pos, &start, &crc32, &rows))
        return NULL;
    PyObject *raw = NULL;
    ZSTD_DCtx *ctx = PyCapsule_GetPointer(state, DCTX);
    if (!ctx) goto done;
    if (start < 0 || pos < start || pos > view.len - 6) goto bad;
    const char *p = (const char *)view.buf + pos;
    uint16_t code;
    uint32_t crc;
    memcpy(&code, p, 2);
    memcpy(&crc, p+2, 4);
    int kind = code >> 13, n = code & 8191;
    if (!n || n > PAGE || n > view.len - pos - 6) goto bad;
    if (kind == 3) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    if (kind == 0 && n == PAGE) {
        raw = PyBytes_FromStringAndSize(p+6, PAGE);
    } else if (kind == 1) {
        raw = inflate(ctx, p+6, n, PAGE, NULL);
    } else if (kind == 2) {
        PyObject *payload = PyBytes_FromStringAndSize(p+6, n);
        if (!payload) goto done;
        raw = PyObject_CallFunctionObjArgs(rows, payload, NULL);
        Py_DECREF(payload);
    } else goto bad;
    if (!raw) goto done;
    if (!PyBytes_Check(raw) || PyBytes_Size(raw) != PAGE) goto bad;
    PyObject *value = PyObject_CallFunctionObjArgs(crc32, raw, NULL);
    if (!value) {
        Py_CLEAR(raw);
        goto done;
    }
    unsigned long actual = PyLong_AsUnsignedLong(value);
    Py_DECREF(value);
    if (PyErr_Occurred()) {
        Py_CLEAR(raw);
        goto done;
    }
    if (actual != crc) goto bad;
done:
    PyBuffer_Release(&view);
    return raw;
bad:
    Py_XDECREF(raw);
    PyErr_SetString(PyExc_ValueError, "Invalid FRX record or checksum");
    PyBuffer_Release(&view);
    return NULL;
}

static PyMethodDef methods[] = {
    {"mapped", mapped_page, METH_VARARGS, "Read and verify a full mapped FRX page."},
    {"context", context, METH_NOARGS, "Allocate an image decoder."},
    {"dictionary", dictionary, METH_O, "Copy a validated 64 KiB raw dictionary."},
    {"inflate", inflate_page, METH_VARARGS, "Decode one size-limited frame."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_foldpages", NULL, -1, methods};
PyMODINIT_FUNC PyInit__foldpages(void) { return PyModule_Create(&module); }
