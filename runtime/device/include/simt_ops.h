/* simt_ops.h -- the software names of the hardware operators in rtl/ops/.
 *
 * A hardware operator has three parts that must describe the same function:
 *   1. the RTL            rtl/ops/Op*.sv           (what the chip does)
 *   2. the C binding      this file                 (how a program asks for it)
 *   3. the reference model python/simtlab/ops.py    (what the result must be; tests compare 1 and 3)
 * Add a line here when you add an operator (lab5).
 */
#ifndef SIMT_OPS_H
#define SIMT_OPS_H

/* slot 0 (OpClamp.sv): min(max(x, lo), hi).  ReLU6(x) = simt_clamp(x, 0.0f, 6.0f). */
SIMT_INLINE float simt_clamp(float x, float lo, float hi) { return simt_user_op(0, x, lo, hi); }

/* slot 1 (OpLeakyRelu.sv): x >= 0 ? x : x / 8. */
SIMT_INLINE float simt_leaky_relu(float x) { return simt_user_op(1, x, x, x); }

/* slot 2 (OpSigmoid.sv): piecewise-linear sigmoid (PLAN), |error| < 0.019. */
SIMT_INLINE float simt_sigmoid(float x) { return simt_user_op(2, x, x, x); }

/* slot 3 (OpUser3.sv): yours.  Until implemented it returns NaN. */

#endif
