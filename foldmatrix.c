/* FoldRAM local x86-64 kernel. A one bit means +1. Only activations in
 * the last layer leave the binary domain. Build for the machine running it. */
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

enum { PIXELS = 784, WIDTH = 1024, OUTPUT = 10, BLOCKS = 3 };
typedef unsigned char Byte;
typedef uint64_t Word;

static inline Word load64(const Byte *p) {
    Word x;
    memcpy(&x, p, sizeof(x));
    return x;
}

/* The first layer has 25 words of 32 bits, the last 16 bits are zero.
 * The inputs and weights use the same padding so those XORs never count. */
static inline int packed_dot(const Byte *x, const Byte *w, int first) {
    int mismatch = 0;
    if (first) {
        #pragma clang loop unroll(full)
        for (int k=0; k<12; ++k)
            mismatch += __builtin_popcountll(load64(x+k*8) ^ load64(w+k*8));
        uint32_t a,b;
        memcpy(&a, x+96, 4);
        memcpy(&b, w+96, 4);
        mismatch += __builtin_popcount(a ^ b);
        return PIXELS - 2*mismatch;
    }
    #pragma clang loop unroll(full)
    for (int k=0; k<16; ++k)
        mismatch += __builtin_popcountll(load64(x+k*8) ^ load64(w+k*8));
    return WIDTH - 2*mismatch;
}

/* Strong unpacked reference. With one byte per sign (0/1), AVX2's sum of
 * absolute differences counts unequal signs over 32 elements at a time. */
static inline int byte_dot(const Byte *x, const Byte *w, int first) {
    int n = first ? PIXELS : WIDTH;
    __m256i t = _mm256_setzero_si256();
    for (int k=0; k+32<=n; k+=32) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(x+k));
        __m256i b = _mm256_loadu_si256((const __m256i*)(w+k));
        t = _mm256_add_epi64(t, _mm256_sad_epu8(a,b));
    }
    __m128i s = _mm_add_epi64(_mm256_extracti128_si256(t,1), _mm256_castsi256_si128(t));
    if (first) {
        __m128i a = _mm_loadu_si128((const __m128i*)(x+768));
        __m128i b = _mm_loadu_si128((const __m128i*)(w+768));
        s = _mm_add_epi64(s, _mm_sad_epu8(a,b));
    }
    int mismatch = _mm_cvtsi128_si32(_mm_add_epi64(s, _mm_srli_si128(s,8)));
    return n - 2*mismatch;
}

static inline void binarize(const Byte *pixels, Byte *x, int packed) {
    if (packed) {
        for (int i=0; i<24; ++i) {
            uint32_t b = _mm256_movemask_epi8(_mm256_loadu_si256((const __m256i*)(pixels+i*32)));
            memcpy(x+4*i, &b, 4);
        }
        uint32_t last = _mm_movemask_epi8(_mm_loadu_si128((const __m128i*)(pixels+768)));
        memcpy(x+96, &last, 4);
    } else {
        for (int j=0; j<PIXELS; ++j) x[j] = pixels[j] >> 7;
    }
}

static inline const Byte *hidden(const Byte *weights, const Byte *x, Byte *y,
                                  const int32_t *thresholds, int packed, int first) {
    int stride = packed ? (first ? 100 : 128) : (first ? PIXELS : WIDTH);
    if (packed) {
        for (int j=0; j<WIDTH; j+=32) {
            uint32_t word=0;
            for (int k=0; k<32; ++k) {
                unsigned bit = packed_dot(x, weights, first) >= thresholds[j+k];
                word |= bit << k;
                weights += stride;
            }
            memcpy(y+(j>>3), &word, 4);
        }
    } else {
        for (int j=0; j<WIDTH; ++j) {
            y[j] = byte_dot(x,weights,first) >= thresholds[j];
            weights += stride;
        }
    }
    return weights;
}

/* FMX payload = 4 row-major matrices, int32 hidden thresholds, float scales/biases.
 * Use memcpy for the small metadata section to allow unaligned byte buffers. */
static inline int forward(const Byte *model, size_t size, const Byte *images,
                           size_t batch, float *scores, int packed) {
    const size_t stride = packed ? 128 : WIDTH;
    const size_t metadata = WIDTH*(packed ? 100 : PIXELS) + (2*WIDTH+OUTPUT)*stride;
    if (size != metadata + (BLOCKS*WIDTH+2*OUTPUT)*4 || !model || !images || !scores)
        return 0;
    int32_t thresholds[BLOCKS*WIDTH];
    float scale[OUTPUT], bias[OUTPUT];
    memcpy(thresholds, model+metadata, sizeof(thresholds));
    memcpy(scale, model+metadata+sizeof(thresholds), sizeof(scale));
    memcpy(bias, model+metadata+sizeof(thresholds)+sizeof(scale), sizeof(bias));
    for (size_t i=0; i<batch; ++i) {
        Byte a[WIDTH], b[WIDTH];
        binarize(images+i*PIXELS,a,packed);
        const Byte *w = hidden(model, a, b, thresholds, packed, 1);
        w = hidden(w, b, a, thresholds+WIDTH, packed, 0);
        w = hidden(w, a, b, thresholds+2*WIDTH, packed, 0);
        for (int j=0; j<OUTPUT; ++j) {
            int dot = packed ? packed_dot(b,w,0) : byte_dot(b,w,0);
            scores[i*OUTPUT+j] = dot * scale[j] + bias[j];
            w += stride;
        }
    }
    return 1;
}

__declspec(dllexport) int fm_packed(const Byte *m, size_t size, const Byte *x,
                                     size_t batch, float *out) {
    return forward(m,size,x,batch,out,1);
}
__declspec(dllexport) int fm_byte(const Byte *m, size_t size, const Byte *x,
                                  size_t batch, float *out) {
    return forward(m,size,x,batch,out,0);
}

/* Each worker operates on independent images, sharing read-only compressed
 * parameters. Claim small tiles to balance different core speeds. */
typedef struct {
    const Byte *model, *images;
    float *out;
    size_t bytes;
    int count, packed, tile;
    volatile LONG next, error;
} Request;

static void CALLBACK chunk(PTP_CALLBACK_INSTANCE instance, PVOID context, PTP_WORK work) {
    Request *r = (Request *)context;
    for (;;) {
        int start = InterlockedExchangeAdd(&r->next, r->tile);
        if (start >= r->count) return;
        int n = r->count - start;
        if (n > r->tile) n = r->tile;
        const Byte *src = r->images + (size_t)start * PIXELS;
        float *dst = r->out + (size_t)start * OUTPUT;
        int ok = r->packed ? fm_packed(r->model, r->bytes, src, n, dst)
                           : fm_byte(r->model, r->bytes, src, n, dst);
        if (!ok) {
            InterlockedExchange(&r->error, 1);
            return;
        }
    }
}

__declspec(dllexport) int fm_batch(const Byte *model, size_t size, const Byte *images,
        size_t batch, float *scores, int packed, int threads) {
    if (!model || !images || !scores || !batch || batch > INT32_MAX/2 ||
        threads < 1 || threads > 32) return 0;
    if ((size_t)threads > batch) threads = (int)batch;
    Request req = {model, images, scores, size, (int)batch, packed,
                   batch >= 128 ? 4 : 1, 0, 0};
    PTP_WORK task = CreateThreadpoolWork(chunk, &req, NULL);
    if (!task) return 0;
    for (int i=1; i<threads; ++i) SubmitThreadpoolWork(task);
    chunk(NULL, &req, task);
    WaitForThreadpoolWorkCallbacks(task, FALSE);
    CloseThreadpoolWork(task);
    return !req.error;
}
