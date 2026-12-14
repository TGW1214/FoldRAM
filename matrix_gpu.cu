// FoldRAM's 784 -> 1024 -> 1024 -> 1024 -> 10 sign network.
// The packed row and neuron dimensions below follow the NVIDIA PTX ISA,
// "Matrix Fragments for mma.m16n8k256". No dense sign vectors are materialized.
typedef unsigned int Word;
typedef unsigned char Byte;
constexpr unsigned FULL = 0xffffffffu;

// One warp packs 32 pixels at a time. Unused bits at the end of a 784-bit
// row are zero, as are the matching weights, so they contribute no XOR.
extern "C" __global__ void pack(const Byte* pixels, Word* x) {
    const int lane = threadIdx.x % 32;
    const long long sample = blockIdx.x;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int k = j * 8 + threadIdx.x / 32;
        int pixel = k * 32 + lane;
        Word bits = __ballot_sync(FULL, pixel < 784 && pixels[sample * 784 + pixel] >= 128);
        if (!lane) x[sample * 32 + k] = bits;
    }
}

// Each warp holds 16 input rows and 8 neurons, with K split into 4 tiles.
// B has a prearranged layout [128,4,32,2], one uint2 per lane per tile.
extern "C" __global__ void hidden(const Word* x, const uint2* w, const int* thresholds,
                                  Byte* y, int n, int inputs) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int tile = warp % 128;
    int lane = threadIdx.x % 32;
    int row = warp / 128 * 16 + lane / 4;
    int k = lane % 4;
    int neuron = tile * 8 + 2*k;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int j = t * 8 + k;
        Word a0 = row < n ? x[(long long)row * 32 + j] : 0;
        Word a1 = row+8 < n ? x[(long long)(row+8) * 32 + j] : 0;
        Word a2 = row < n ? x[(long long)row * 32 + j+4] : 0;
        Word a3 = row+8 < n ? x[(long long)(row+8) * 32 + j+4] : 0;
        uint2 b = w[(tile * 4 + t) * 32 + lane];
        asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
    }
    int t0 = thresholds[neuron], t1 = thresholds[neuron + 1];
    Word out = Word(inputs - 2*c0 >= t0) | (Word(inputs - 2*c1 >= t1) << 1)
             | (Word(inputs - 2*c2 >= t0) << 8) | (Word(inputs - 2*c3 >= t1) << 9);
    out <<= 2*k;
    out |= __shfl_down_sync(FULL, out, 1, 4);
    out |= __shfl_down_sync(FULL, out, 2, 4);
    if (!k) {
        if (row < n) y[(long long)row * 128 + tile] = Byte(out);
        if (row+8 < n) y[(long long)(row+8) * 128 + tile] = Byte(out >> 8);
    }
}

// Ten warps per image. A separate multiply and add match the dense
// PyTorch reference even at decision boundaries.
extern "C" __global__ void classify(const Word* x, const Word* w, const float* scale,
                                    const float* bias, float* scores) {
    int lane = threadIdx.x % 32;
    int c = threadIdx.x / 32;
    long long row = blockIdx.x;
    int flips = __popc(x[row * 32 + lane] ^ w[threadIdx.x]);
    int dot = 1024 - 2 * __reduce_add_sync(FULL, flips);
    if (!lane) scores[row * 10 + c] = __fadd_rn(__fmul_rn(float(dot), scale[c]), bias[c]);
}
