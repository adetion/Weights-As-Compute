/*
 * SDQ hot-path kernels: MXFP4/FP32 matrix-vector products and the fused
 * SwiGLU expert FFN used by the MoE pager.
 *
 * Numeric conventions (must stay in lockstep with sdq/store/dequant.py):
 *   - E2M1 nibble order: even column -> low nibble, odd column -> high nibble.
 *   - Scales are per contiguous group of `group` elements over the row-major
 *     flattened tensor; requires cols % group == 0 and cols even (checked).
 *   - E8M0 scale byte 255 decodes to NaN; otherwise 2**(b - 127).
 *
 * Sums use a double accumulator and float32 operands, so results can differ
 * from BLAS by a few float32 ULPs; compare against the numpy path with a
 * tolerance, never bitwise.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define SDQ_ABI_VERSION 1

static const float SDQ_E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline float sdq_e8m0(uint8_t b)
{
    if (b == 255u) {
        return (float)NAN;
    }
    return ldexpf(1.0f, (int)b - 127);
}

static inline float sdq_silu(float x)
{
    if (x < -60.0f) x = -60.0f;
    if (x > 60.0f) x = 60.0f;
    return x / (1.0f + expf(-x));
}

static void sdq_mxfp4_matvec_kernel(const uint8_t *packed, const uint8_t *scales,
                                    const float *x, float *out,
                                    int rows, int cols, int group)
{
    const int packed_per_row = cols >> 1;
    const int scales_per_row = cols / group;
    int r;
    for (r = 0; r < rows; ++r) {
        const uint8_t *prow = packed + (size_t)r * (size_t)packed_per_row;
        const uint8_t *srow = scales + (size_t)r * (size_t)scales_per_row;
        double acc = 0.0;
        int c = 0;
        int g;
        for (g = 0; g < scales_per_row; ++g) {
            const float sf = sdq_e8m0(srow[g]);
            const int cend = c + group;
            for (; c < cend; ++c) {
                const uint8_t byte = prow[c >> 1];
                const uint8_t code = (uint8_t)((c & 1) ? (byte >> 4) : (byte & 0x0Fu));
                acc += (double)(SDQ_E2M1[code] * sf) * (double)x[c];
            }
        }
        out[r] = (float)acc;
    }
}

static void sdq_fp32_matvec_kernel(const float *w, const float *x, float *out,
                                   int rows, int cols)
{
    int r;
    for (r = 0; r < rows; ++r) {
        const float *wr = w + (size_t)r * (size_t)cols;
        double acc = 0.0;
        int c;
        for (c = 0; c < cols; ++c) {
            acc += (double)wr[c] * (double)x[c];
        }
        out[r] = (float)acc;
    }
}

int sdq_abi_version(void)
{
    return SDQ_ABI_VERSION;
}

int sdq_mxfp4_matvec(const uint8_t *packed, const uint8_t *scales,
                     const float *x, float *out,
                     int rows, int cols, int group)
{
    if (!packed || !scales || !x || !out) return -1;
    if (rows <= 0 || cols <= 0 || group <= 0) return -2;
    if ((cols & 1) || (cols % group) != 0) return -3;
    sdq_mxfp4_matvec_kernel(packed, scales, x, out, rows, cols, group);
    return 0;
}

int sdq_fp32_matvec(const float *w, const float *x, float *out, int rows, int cols)
{
    if (!w || !x || !out) return -1;
    if (rows <= 0 || cols <= 0) return -2;
    sdq_fp32_matvec_kernel(w, x, out, rows, cols);
    return 0;
}

int sdq_mxfp4_swiglu(const uint8_t *w1p, const uint8_t *w1s,
                     const uint8_t *w3p, const uint8_t *w3s,
                     const uint8_t *w2p, const uint8_t *w2s,
                     const float *x, float *out,
                     int hidden, int inter)
{
    float *gate;
    float *up;
    int i;
    int rc;

    if (hidden <= 0 || inter <= 0) return -2;
    gate = (float *)malloc(sizeof(float) * (size_t)inter);
    up = (float *)malloc(sizeof(float) * (size_t)inter);
    if (!gate || !up) {
        free(gate);
        free(up);
        return -4;
    }
    rc = sdq_mxfp4_matvec(w1p, w1s, x, gate, inter, hidden, 32);
    if (rc == 0) {
        rc = sdq_mxfp4_matvec(w3p, w3s, x, up, inter, hidden, 32);
    }
    if (rc == 0) {
        for (i = 0; i < inter; ++i) {
            gate[i] = sdq_silu(gate[i]) * up[i];
        }
        rc = sdq_mxfp4_matvec(w2p, w2s, gate, out, hidden, inter, 32);
    }
    free(gate);
    free(up);
    return rc;
}

int sdq_fp32_swiglu(const float *w1, const float *w3, const float *w2,
                    const float *x, float *out, int hidden, int inter)
{
    float *gate;
    float *up;
    int i;
    int rc;

    if (hidden <= 0 || inter <= 0) return -2;
    gate = (float *)malloc(sizeof(float) * (size_t)inter);
    up = (float *)malloc(sizeof(float) * (size_t)inter);
    if (!gate || !up) {
        free(gate);
        free(up);
        return -4;
    }
    rc = sdq_fp32_matvec(w1, x, gate, inter, hidden);
    if (rc == 0) {
        rc = sdq_fp32_matvec(w3, x, up, inter, hidden);
    }
    if (rc == 0) {
        for (i = 0; i < inter; ++i) {
            gate[i] = sdq_silu(gate[i]) * up[i];
        }
        rc = sdq_fp32_matvec(w2, gate, out, hidden, inter);
    }
    free(gate);
    free(up);
    return rc;
}
