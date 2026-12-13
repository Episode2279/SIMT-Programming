/* oplib/nn.cl -- the operator library of the neural-network compiler (python/simtlab/nn.py).
 *
 * Every layer of a model becomes one launch of one of these kernels.  Tensors are float
 * buffers in row-major order: [batch][features] or [channels][height][width] per image.
 *
 * Read the loops with the SIMT machine in mind: the threads of a warp execute neighbouring
 * work-items (global id 0 differs by one), so
 *   - an address that depends on get_global_id(0) with stride 1 gives the four lanes of a
 *     slice ONE memory line (good),
 *   - an address that does not depend on it is the same word for all lanes (also one line),
 *   - an address with a large stride in get_global_id(0) costs one line PER LANE (bad).
 * The weight layouts below are chosen by that rule; the compiler rearranges the framework's
 * weights accordingly before it uploads them (nn.py, "layout").
 */

/* ---- dense layer -----------------------------------------------------------------------------
 * y[n][j] = bias[j] + sum_k x[n][k] * wt[k][j]          NDRange (out_features, batch)
 * wt is the TRANSPOSED weight matrix [in][out]: for neighbouring j the lanes read neighbouring
 * words of wt, and all lanes read the same x[n][k]. */
#define DENSE(NAME, ACTIVATION)                                                                   \
__kernel void NAME(__global const float *x, __global const float *wt, __global const float *bias, \
                   __global float *y, int in_features, int out_features) {                        \
    int j = get_global_id(0), n = get_global_id(1);                                               \
    __global const float *row = x + n * in_features;                                              \
    __global const float *w = wt + j;                                                             \
    float v = bias[j];                                                                            \
    for (int k = 0; k < in_features; ++k, w += out_features) v += row[k] * *w;   /* fmadd.s */    \
    y[n * out_features + j] = (ACTIVATION);                                                       \
}

/* ---- activations: one expression each -----------------------------------------------------------
 * The *_hw variants use the hardware operators of rtl/ops (one instruction). */
#define ACT_IDENTITY      v
#define ACT_RELU          fmax(v, 0.0f)
#define ACT_RELU6         fmin(fmax(v, 0.0f), 6.0f)
#define ACT_RELU6_HW      simt_clamp(v, 0.0f, 6.0f)
#define ACT_LEAKY_RELU    fmax(v, 0.125f * v)
#define ACT_LEAKY_RELU_HW simt_leaky_relu(v)
#define ACT_SIGMOID       (1.0f / (1.0f + exp(-v)))
#define ACT_SIGMOID_HW    simt_sigmoid(v)
#define ACT_TANH          tanh(v)

#define ELEMENTWISE(NAME, ACTIVATION)                                                             \
__kernel void NAME(__global const float *x, __global float *y) {                                  \
    uint i = get_global_id(0);                                                                    \
    float v = x[i];                                                                               \
    y[i] = (ACTIVATION);                                                                          \
}

/* For each activation: the stand-alone kernel and the dense layer with it fused in. */
#define ACTIVATION_KERNELS(NAME, ACTIVATION) ELEMENTWISE(NAME, ACTIVATION) DENSE(linear_##NAME, ACTIVATION)

DENSE(linear, ACT_IDENTITY)
ACTIVATION_KERNELS(relu, ACT_RELU)
ACTIVATION_KERNELS(relu6, ACT_RELU6)
ACTIVATION_KERNELS(relu6_hw, ACT_RELU6_HW)
ACTIVATION_KERNELS(leaky_relu, ACT_LEAKY_RELU)
ACTIVATION_KERNELS(leaky_relu_hw, ACT_LEAKY_RELU_HW)
ACTIVATION_KERNELS(sigmoid, ACT_SIGMOID)
ACTIVATION_KERNELS(sigmoid_hw, ACT_SIGMOID_HW)
ACTIVATION_KERNELS(tanh_, ACT_TANH)

__kernel void add(__global const float *a, __global const float *b, __global float *y) {
    uint i = get_global_id(0);
    y[i] = a[i] + b[i];
}

/* ---- softmax over the last dimension: one work-item per row -------------------------------------
 * Subtracting the row maximum first keeps exp() in range.  The loop is sequential per row:
 * with few rows this layer uses few threads (look at threads/instruction in the report). */
__kernel void softmax(__global const float *x, __global float *y, int classes) {
    int n = get_global_id(0);
    __global const float *row = x + n * classes;
    __global float *out = y + n * classes;
    float largest = row[0];
    for (int c = 1; c < classes; ++c) largest = fmax(largest, row[c]);
    float sum = 0.0f;
    for (int c = 0; c < classes; ++c) {
        float e = exp(row[c] - largest);
        out[c] = e;
        sum += e;
    }
    float inverse = 1.0f / sum;
    for (int c = 0; c < classes; ++c) out[c] *= inverse;
}

/* ---- convolution, one image per launch ------------------------------------------------------------
 * y[oc][oy][ox] = bias[oc] + sum x[ic][oy*stride+ky-pad][ox*stride+kx-pad] * w[oc][ic][ky][kx]
 * NDRange (out_width, out_height, out_channels); `image` selects the image of the batch.
 * Neighbouring lanes = neighbouring ox: they share every weight and read neighbouring inputs. */
__kernel void conv2d(__global const float *x, __global const float *w, __global const float *bias,
                     __global float *y, int image, int in_channels, int in_height, int in_width,
                     int out_channels, int out_height, int out_width, int kernel_size, int stride, int pad) {
    int ox = get_global_id(0), oy = get_global_id(1), oc = get_global_id(2);
    __global const float *in = x + image * in_channels * in_height * in_width;
    __global const float *weights = w + oc * in_channels * kernel_size * kernel_size;
    float acc = bias[oc];
    for (int ic = 0; ic < in_channels; ++ic) {
        for (int ky = 0; ky < kernel_size; ++ky) {
            int iy = oy * stride + ky - pad;
            for (int kx = 0; kx < kernel_size; ++kx, ++weights) {
                int ix = ox * stride + kx - pad;
                /* Zero padding: border work-items skip taps, so the lanes of a warp briefly
                 * follow different paths there (divergence); the interior stays together. */
                if (iy >= 0 && iy < in_height && ix >= 0 && ix < in_width)
                    acc += in[(ic * in_height + iy) * in_width + ix] * *weights;
            }
        }
    }
    y[((image * out_channels + oc) * out_height + oy) * out_width + ox] = acc;
}

/* ---- max pooling with a square window, stride = window ----------------------------------------- */
__kernel void maxpool2d(__global const float *x, __global float *y, int image, int channels, int in_height,
                        int in_width, int out_height, int out_width, int window) {
    int ox = get_global_id(0), oy = get_global_id(1), c = get_global_id(2);
    __global const float *in = x + ((image * channels + c) * in_height + oy * window) * in_width + ox * window;
    float largest = in[0];
    for (int ky = 0; ky < window; ++ky)
        for (int kx = 0; kx < window; ++kx) largest = fmax(largest, in[ky * in_width + kx]);
    y[((image * channels + c) * out_height + oy) * out_width + ox] = largest;
}
