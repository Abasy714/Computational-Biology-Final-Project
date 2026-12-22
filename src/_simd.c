#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>

/* Keep the SIMD code x86-only. */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define HAVE_X86 1
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#define AVX2_FUNCTION
#define AVX2_ENTRY __declspec(noinline)
#else
#define AVX2_FUNCTION __attribute__((target("avx2")))
#define AVX2_ENTRY AVX2_FUNCTION
#endif
#endif

#define GOLDEN 0x9E3779B9u

/* MurmurHash3 finalizer, shared with the NumPy sampler. */
static uint32_t mix32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

static int64_t count_plain(uint32_t key, int64_t copies, uint64_t threshold)
{
    int64_t count = 0;
    for (int64_t i = 0; i < copies; i++)
        count += mix32(key + (uint32_t)i * GOLDEN) < threshold;
    return count;
}

#ifdef HAVE_X86
AVX2_FUNCTION static __m256i mix32_avx2(__m256i x)
{
    x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 16));
    x = _mm256_mullo_epi32(x, _mm256_set1_epi32((int)0x85EBCA6Bu));
    x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 13));
    x = _mm256_mullo_epi32(x, _mm256_set1_epi32((int)0xC2B2AE35u));
    x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 16));
    return x;
}

AVX2_ENTRY static int64_t count_avx2(uint32_t key, int64_t copies, uint64_t threshold)
{
    if (threshold > 0xFFFFFFFFu)
        return copies;

    /* Flip sign bits for an unsigned comparison. */
    const __m256i flip = _mm256_set1_epi32((int)0x80000000u);
    const __m256i limit = _mm256_xor_si256(_mm256_set1_epi32((int)(uint32_t)threshold), flip);
    const __m256i step = _mm256_set1_epi32((int)(8u * GOLDEN));
    __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i x = _mm256_add_epi32(_mm256_set1_epi32((int)key),
                                 _mm256_mullo_epi32(lanes, _mm256_set1_epi32((int)GOLDEN)));
    __m256i totals = _mm256_setzero_si256();

    int64_t i = 0;
    for (; i + 8 <= copies; i += 8) {
        __m256i r = _mm256_xor_si256(mix32_avx2(x), flip);
        __m256i below = _mm256_cmpgt_epi32(limit, r); /* True lanes contain -1. */
        totals = _mm256_sub_epi32(totals, below);
        x = _mm256_add_epi32(x, step);
    }

    int32_t per_lane[8];
    _mm256_storeu_si256((__m256i *)per_lane, totals);
    int64_t count = 0;
    for (int k = 0; k < 8; k++)
        count += per_lane[k];
    for (; i < copies; i++) /* Scalar tail. */
        count += mix32(key + (uint32_t)i * GOLDEN) < threshold;
    return count;
}
#endif

static int cpu_has_avx2(void)
{
#if defined(HAVE_X86) && defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7)
        return 0;
    __cpuid(info, 1);
    int os_saves_avx = (info[2] >> 27) & 1;
    int has_avx = (info[2] >> 28) & 1;
    if (!os_saves_avx || !has_avx || (_xgetbv(0) & 6) != 6)
        return 0;
    __cpuidex(info, 7, 0);
    return (info[1] >> 5) & 1;
#elif defined(HAVE_X86)
    return __builtin_cpu_supports("avx2");
#else
    return 0;
#endif
}

static PyObject *has_avx2(PyObject *self, PyObject *args)
{
    return PyBool_FromLong(cpu_has_avx2());
}

/* Fill the output array in place and return the selected AVX2 flag. */
static PyObject *drift(PyObject *self, PyObject *args)
{
    PyObject *seed_object, *out_object;
    long long copies, start;
    int generations, replicates, use_avx2;
    Py_buffer out;
    if (!PyArg_ParseTuple(args, "OLLiiOp", &seed_object, &copies, &start, &generations, &replicates, &out_object, &use_avx2))
        return NULL;
    unsigned long seed_value = PyLong_AsUnsignedLong(seed_object);
    if (PyErr_Occurred())
        return NULL;
    if ((uint64_t)seed_value > UINT32_MAX || copies < 1 || copies > UINT32_MAX ||
        start < 0 || start > copies || generations < 0 || generations == INT_MAX || replicates < 1) {
        PyErr_SetString(PyExc_ValueError, "invalid seed, gene-copy count, initial count, generations or replicates");
        return NULL;
    }
    uint32_t seed = (uint32_t)seed_value;
    Py_ssize_t rows = (Py_ssize_t)generations + 1;
    if (rows > PY_SSIZE_T_MAX / replicates / (Py_ssize_t)sizeof(int64_t)) {
        PyErr_SetString(PyExc_OverflowError, "output array is too large");
        return NULL;
    }
    if (PyObject_GetBuffer(out_object, &out, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
        return NULL;
    if (out.ndim != 2 || out.shape[0] != rows || out.shape[1] != replicates ||
        out.itemsize != sizeof(int64_t) || !out.format ||
        (strcmp(out.format, "q") != 0 && strcmp(out.format, "l") != 0) ||
        (uintptr_t)out.buf % sizeof(int64_t) != 0 ||
        out.len != rows * replicates * (Py_ssize_t)sizeof(int64_t)) {
        PyBuffer_Release(&out);
        PyErr_SetString(PyExc_ValueError, "out must be a contiguous native int64 array of shape (generations + 1, replicates)");
        return NULL;
    }
    int64_t *counts = (int64_t *)out.buf;
    use_avx2 = use_avx2 && cpu_has_avx2();

    Py_BEGIN_ALLOW_THREADS
    for (int rep = 0; rep < replicates; rep++)
        counts[rep] = start;
    for (int gen = 1; gen <= generations; gen++) {
        for (int rep = 0; rep < replicates; rep++) {
            uint64_t parents = (uint64_t)counts[(int64_t)(gen - 1) * replicates + rep];
            if (parents == 0 || parents == (uint64_t)copies) {
                counts[(int64_t)gen * replicates + rep] = (int64_t)parents;
                continue;
            }
            uint64_t threshold = (parents << 32) / (uint64_t)copies; /* 32-bit probability threshold. */
            uint32_t key = mix32((uint32_t)seed ^ mix32((uint32_t)gen ^ mix32((uint32_t)rep)));
            int64_t count;
#ifdef HAVE_X86
            if (use_avx2)
                count = count_avx2(key, copies, threshold);
            else
#endif
                count = count_plain(key, copies, threshold);
            counts[(int64_t)gen * replicates + rep] = count;
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&out);
    return PyBool_FromLong(use_avx2);
}

static PyMethodDef methods[] = {
    {"drift", drift, METH_VARARGS, "Wright-Fisher drift on allele counts (plain C or AVX2)."},
    {"has_avx2", has_avx2, METH_NOARGS, "True if this CPU supports AVX2."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_simd", NULL, -1, methods};

PyMODINIT_FUNC PyInit__simd(void)
{
    return PyModule_Create(&module);
}
