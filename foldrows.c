/* Optional CPython accelerator for independent 4096-byte record pages.
 * No third-party library dependency. Payload layout is also decoded by foldfast.py.
 */
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030B0000
#include <Python.h>
#include <string.h>
#include <stdint.h>
#define PAGE 4096
typedef unsigned char u8;

/* For each column, predict (base + row * delta) modulo 256. Store the
 * exceptions if cheaper than a literal column. Coalesce adjacent literals. */
static int try_width(const u8 *src, int width, u8 *out, int best) {
    int rows=PAGE/width, spans=0, steps=0, patches=0, variable=0, last=0;
    u8 ranges[256], increments[512], exceptions[765];
    for (int j=0;j<width;j++) {
        u8 a=src[j], d=(u8)(src[j+width]-a);
        int saved=patches, is_raw=0;
        for (int i=2;i<rows;i++) {
            int p=i*width+j;
            if (src[p] != (u8)(a+i*d)) {
                if (patches>=255 || (patches-saved+1)*3+(d?2:0)>=rows-1) {
                    is_raw=1;
                    break;
                }
                exceptions[patches*3]=(u8)p;
                exceptions[patches*3+1]=(u8)(p>>8);
                exceptions[patches*3+2]=src[p];
                patches++;
            }
        }
        if (is_raw) {
            patches=saved;
            if (!last) {
                ranges[2*spans]=(u8)j;
                ranges[2*spans+1]=0;
                spans++;
            } else ranges[2*spans-1]++;
            variable++;
            if (width+variable*(rows-1)>=best) return best;
        } else if (d) {
            if (steps==255) return best;
            increments[2*steps]=(u8)j;
            increments[2*steps+1]=d;
            steps++;
        }
        last=is_raw;
    }
    int len=4+width+2*spans+2*steps+3*patches+(rows-1)*variable;
    if (len>=best) return best;
    out[0]=(u8)width; out[1]=(u8)spans; out[2]=(u8)steps; out[3]=(u8)patches;
    u8 *dst=out+4;
    memcpy(dst,src,width); dst+=width;
    memcpy(dst,ranges,spans*2); dst+=spans*2;
    memcpy(dst,increments,steps*2); dst+=steps*2;
    memcpy(dst,exceptions,patches*3); dst+=patches*3;
    for (int i=1;i<rows;i++)
        for (int k=0;k<spans;k++) {
            int n=ranges[2*k+1]+1;
            memcpy(dst,src+i*width+ranges[2*k],n); dst+=n;
        }
    return len;
}

static PyObject *encode(PyObject *self, PyObject *obj) {
    char *data; Py_ssize_t n;
    if (PyBytes_AsStringAndSize(obj,&data,&n)<0) return NULL;
    if (n!=PAGE) Py_RETURN_NONE;
    u8 best[PAGE];
    int size=PAGE*7/8;
    for(int width=8;width<=256;width*=2)
        size=try_width((const u8*)data,width,best,size);
    if(size==PAGE*7/8) Py_RETURN_NONE;
    return PyBytes_FromStringAndSize((char*)best,size);
}

static PyObject *decode(PyObject *self, PyObject *obj) {
    char *data; Py_ssize_t n;
    if (PyBytes_AsStringAndSize(obj,&data,&n)<0) return NULL;
    if (n<4 || n>PAGE) goto bad;
    const u8 *p=(u8*)data;
    int w=p[0]?p[0]:256, nr=p[1], nd=p[2], ne=p[3];
    int h=4+w+2*nr+2*nd+3*ne;
    if (w<8 || (w&(w-1)) || h>n) goto bad;
    const u8 *ranges=p+4+w, *deltas=ranges+2*nr, *fix=deltas+nd*2, *literal=p+h;
    int row_bytes=0, last=0;
    for(int j=0;j<nr;j++) {
        int off=ranges[2*j], len=ranges[2*j+1]+1;
        if(off<last || off+len>w) goto bad;
        last=off+len;
        row_bytes+=len;
    }
    int rows=PAGE/w;
    if(h+(rows-1)*row_bytes!=n) goto bad;
    for(int j=0;j<nd;j++) if(deltas[2*j]>=w) goto bad;
    for(int j=0;j<ne;j++) if(fix[j*3+1]>=16) goto bad;
    PyObject *result=PyBytes_FromStringAndSize(NULL,PAGE);
    if(!result) return NULL;
    u8 *dst=(u8*)PyBytes_AsString(result);
    memcpy(dst,p+4,w);
    for(int i=1;i<rows;i++) {
        u8 *row=dst+i*w;
        memcpy(row,dst,w);
        for(int j=0;j<nr;j++) {
            int len=ranges[2*j+1]+1;
            memcpy(row+ranges[2*j],literal,len); literal+=len;
        }
        for(int j=0;j<nd;j++) {
            int col=deltas[2*j];
            row[col]=(u8)(dst[col]+i*deltas[2*j+1]);
        }
    }
    for(int j=0;j<ne;j++)
        dst[fix[3*j]+256*fix[3*j+1]]=fix[3*j+2];
    return result;
bad:
    PyErr_SetString(PyExc_ValueError,"Invalid FoldRAM record page");
    return NULL;
}

static PyMethodDef methods[] = {
    {"encode",encode,METH_O,"Try column prediction on a page."},
    {"decode",decode,METH_O,"Reconstruct a page."},
    {NULL,NULL,0,NULL}
};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_foldrows",NULL,-1,methods};
PyMODINIT_FUNC PyInit__foldrows(void) { return PyModule_Create(&module); }
