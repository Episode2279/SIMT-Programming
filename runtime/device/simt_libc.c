/* The few library routines a freestanding program needs: the functions GCC may call on its
 * own (memcpy, memset, memmove) and a tiny console.  No malloc, no stdio, no errno. */
#include <stdarg.h>
#include "simt.h"

void *memcpy(void *dst, const void *src, __SIZE_TYPE__ n) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    while (n--) *d++ = *s++;
    return dst;
}

void *memset(void *dst, int value, __SIZE_TYPE__ n) {
    unsigned char *d = dst;
    while (n--) *d++ = (unsigned char)value;
    return dst;
}

void *memmove(void *dst, const void *src, __SIZE_TYPE__ n) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    if (d < s) {
        while (n--) *d++ = *s++;
    } else {
        while (n--) d[n] = s[n];
    }
    return dst;
}

void simt_puts(const char *text) {
    while (*text) simt_putc(*text++);
}

void simt_put_uint(unsigned value) {
    char digits[10];
    int n = 0;
    do {
        digits[n++] = (char)('0' + value % 10u);   /* software division: the core has no divider */
        value /= 10u;
    } while (value);
    while (n) simt_putc(digits[--n]);
}

void simt_put_int(int value) {
    if (value < 0) {
        simt_putc('-');
        simt_put_uint(0u - (unsigned)value);
    } else {
        simt_put_uint((unsigned)value);
    }
}

void simt_put_hex(unsigned value) {
    for (int shift = 28; shift >= 0; shift -= 4) simt_putc("0123456789abcdef"[(value >> shift) & 15u]);
}

void simt_put_float(float value) {
    if (value != value) { simt_puts("nan"); return; }
    if (value < 0.0f) { simt_putc('-'); value = -value; }
    if (value > 4.0e9f) { simt_puts("inf"); return; }
    unsigned whole = (unsigned)value;
    unsigned frac = (unsigned)((value - (float)whole) * 10000.0f + 0.5f);
    if (frac >= 10000u) { whole += 1u; frac -= 10000u; }
    simt_put_uint(whole);
    simt_putc('.');
    simt_putc((char)('0' + frac / 1000u));
    simt_putc((char)('0' + frac / 100u % 10u));
    simt_putc((char)('0' + frac / 10u % 10u));
    simt_putc((char)('0' + frac % 10u));
}

void simt_printf(const char *format, ...) {
    va_list args;
    va_start(args, format);
    for (; *format; ++format) {
        if (*format != '%') { simt_putc(*format); continue; }
        switch (*++format) {
        case 'd': simt_put_int(va_arg(args, int)); break;
        case 'u': simt_put_uint(va_arg(args, unsigned)); break;
        case 'x': simt_put_hex(va_arg(args, unsigned)); break;
        case 'c': simt_putc(va_arg(args, int)); break;
        case 's': simt_puts(va_arg(args, const char *)); break;
        case '%': simt_putc('%'); break;
        case 0: va_end(args); return;
        default: simt_putc('%'); simt_putc(*format); break;
        }
    }
    va_end(args);
}
