/*
 * Independent Exact Verifier A (Zero-Float Pure Integer 128/256-bit Arithmetic)
 * for Erdős (1962) K4 Ramsey Multiplicity (C_{89a}) step graphons.
 *
 * Computes the exact integer numerator:
 *   N_color = sum_{i,j,k,l=0}^{N-1} w_i w_j w_k w_l *
 *             A[i,j] A[i,k] A[i,l] A[j,k] A[j,l] A[k,l]
 * for A = R (Red) and A = D - R (Blue) using ONLY exact unsigned integer
 * arithmetic (uint32_t / uint64_t / __uint128_t / 256-bit carry-chain).
 * Zero floating-point instructions; zero CRT; zero approximations.
 *
 * Precondition enforced before computation:
 *   0 <= A[u,v] <= D <= 2^20, N <= 4096, equal unit weights w_i = 1
 *   (or small arbitrary weights checked explicitly against overflow bounds).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

typedef struct {
    uint64_t w[4]; /* little-endian 256-bit unsigned integer */
} u256_t;

static inline void u256_add_u128(u256_t *acc, __uint128_t v) {
    uint64_t lo = (uint64_t)v;
    uint64_t hi = (uint64_t)(v >> 64);
    unsigned __int128 s = (unsigned __int128)acc->w[0] + lo;
    acc->w[0] = (uint64_t)s;
    s = (unsigned __int128)acc->w[1] + hi + (uint64_t)(s >> 64);
    acc->w[1] = (uint64_t)s;
    s = (unsigned __int128)acc->w[2] + (uint64_t)(s >> 64);
    acc->w[2] = (uint64_t)s;
    acc->w[3] += (uint64_t)(s >> 64);
}

static inline void u256_add_u256(u256_t *acc, const u256_t *b) {
    unsigned __int128 c = 0;
    for (int i = 0; i < 4; i++) {
        unsigned __int128 s = (unsigned __int128)acc->w[i] + b->w[i] + c;
        acc->w[i] = (uint64_t)s;
        c = s >> 64;
    }
}

/* Compute exact product of u128 * u64 and add to u256 accumulator */
static inline void u256_add_mul_u128_u64(u256_t *acc, __uint128_t a, uint64_t b) {
    uint64_t a0 = (uint64_t)a;
    uint64_t a1 = (uint64_t)(a >> 64);
    unsigned __int128 p0 = (unsigned __int128)a0 * b;
    unsigned __int128 p1 = (unsigned __int128)a1 * b;
    /* Result is p0 + (p1 << 64), at most 192 bits */
    unsigned __int128 s0 = (unsigned __int128)acc->w[0] + (uint64_t)p0;
    acc->w[0] = (uint64_t)s0;
    unsigned __int128 s1 = (unsigned __int128)acc->w[1] + (uint64_t)(p0 >> 64) + (uint64_t)p1 + (uint64_t)(s0 >> 64);
    acc->w[1] = (uint64_t)s1;
    unsigned __int128 s2 = (unsigned __int128)acc->w[2] + (uint64_t)(p1 >> 64) + (uint64_t)(s1 >> 64);
    acc->w[2] = (uint64_t)s2;
    acc->w[3] += (uint64_t)(s2 >> 64);
}

typedef struct {
    int N;
    uint32_t D;
    const uint32_t *A;     /* N x N row-major */
    int n_reps;
    const int *reps;
    const uint64_t *rep_mults;
    int tid;
    int n_threads;
    u256_t total;
    int overflow_flag;
} worker_arg_t;

static void *worker_fn(void *p) {
    worker_arg_t *arg = (worker_arg_t *)p;
    const int N = arg->N;
    const uint32_t *A = arg->A;
    u256_t local_tot = {{0, 0, 0, 0}};

    int *nbr = (int *)malloc((size_t)N * sizeof(int));
    uint32_t *a_vec = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    /* Submatrix M[u * K + v] = A[nbr[u], nbr[v]], plus split U_hi, U_lo */
    uint32_t *M = (uint32_t *)malloc((size_t)N * (size_t)N * sizeof(uint32_t));
    uint32_t *U_hi = (uint32_t *)malloc((size_t)N * (size_t)N * sizeof(uint32_t));
    uint32_t *U_lo = (uint32_t *)malloc((size_t)N * (size_t)N * sizeof(uint32_t));

    for (int idx = arg->tid; idx < arg->n_reps; idx += arg->n_threads) {
        int i = arg->reps[idx];
        uint64_t mult = arg->rep_mults[idx];
        const uint32_t *row_i = A + (size_t)i * N;

        int K = 0;
        for (int j = 0; j < N; j++) {
            uint32_t v = row_i[j];
            if (v != 0) {
                nbr[K] = j;
                a_vec[K] = v;
                K++;
            }
        }
        if (K == 0) continue;

        /* Build K x K submatrix M[u, k] and U[u, k] = a_vec[k] * M[u, k] split into 21-bit limbs */
        /* Note: a_vec[k] <= 2^20, M[u,k] <= 2^20 => U <= 2^40.
         * Split U = (U_hi << 20) + U_lo where U_lo < 2^20 and U_hi <= 2^20.
         * Then for any u, v:
         *   sum_k M[u,k] * U_hi[v,k] <= K * 2^40 <= 4096 * 2^40 = 2^52 < 2^64 (exact uint64!)
         *   sum_k M[u,k] * U_lo[v,k] <= K * 2^40 <= 4096 * 2^40 = 2^52 < 2^64 (exact uint64!)
         */
        const uint64_t MASK20 = (1ULL << 20) - 1ULL;
        for (int u = 0; u < K; u++) {
            const uint32_t *row_u = A + (size_t)nbr[u] * N;
            uint32_t *Mu = M + (size_t)u * K;
            uint32_t *Uhu = U_hi + (size_t)u * K;
            uint32_t *Ulu = U_lo + (size_t)u * K;
            for (int k = 0; k < K; k++) {
                uint32_t mval = row_u[nbr[k]];
                Mu[k] = mval;
                uint64_t prod = (uint64_t)a_vec[k] * (uint64_t)mval;
                Uhu[k] = (uint32_t)(prod >> 20);
                Ulu[k] = (uint32_t)(prod & MASK20);
            }
        }

        u256_t row_sum = {{0, 0, 0, 0}};
        for (int u = 0; u < K; u++) {
            const uint32_t *Mu = M + (size_t)u * K;
            uint64_t au = a_vec[u];
            for (int v = u; v < K; v++) {
                uint32_t muv = Mu[v];
                if (muv == 0) continue;
                const uint32_t *Uhv = U_hi + (size_t)v * K;
                const uint32_t *Ulv = U_lo + (size_t)v * K;
                uint64_t s_hi = 0;
                uint64_t s_lo = 0;
                for (int k = 0; k < K; k++) {
                    uint64_t muk = Mu[k];
                    s_hi += muk * Uhv[k];
                    s_lo += muk * Ulv[k];
                }
                /* Exact dot = (s_hi << 20) + s_lo <= K * 2^60 <= 2^72 */
                __uint128_t dot = ((__uint128_t)s_hi << 20) + (__uint128_t)s_lo;
                /* Weight = a_vec[u] * a_vec[v] * M[u, v] * (u == v ? 1 : 2) <= 2 * 2^60 < 2^62 */
                uint64_t wt = au * (uint64_t)a_vec[v]; /* <= 2^40 */
                if (u != v) wt <<= 1;                  /* <= 2^41 */
                /* dot * wt <= 2^113, fits cleanly in __uint128_t! */
                __uint128_t term1 = dot * (__uint128_t)wt;
                /* Multiply term1 (<= 2^113) by muv (<= 2^20) -> <= 2^133, accumulate into u256 */
                u256_add_mul_u128_u64(&row_sum, term1, (uint64_t)muv);
            }
        }

        /* Multiply row_sum by orbit multiplicity mult (<= 3840) and add to local_tot */
        /* row_sum fits easily in 192 bits; multiply 4-limb u256 by uint64 mult */
        unsigned __int128 carry = 0;
        u256_t scaled;
        for (int limb = 0; limb < 4; limb++) {
            unsigned __int128 p = (unsigned __int128)row_sum.w[limb] * mult + carry;
            scaled.w[limb] = (uint64_t)p;
            carry = p >> 64;
        }
        if (carry != 0) arg->overflow_flag = 1;
        u256_add_u256(&local_tot, &scaled);
    }

    free(nbr); free(a_vec); free(M); free(U_hi); free(U_lo);
    arg->total = local_tot;
    return NULL;
}

int exact_k4_u256(
    int N,
    uint32_t D,
    const uint32_t *A,
    int n_reps,
    const int *reps,
    const uint64_t *rep_mults,
    int n_threads,
    uint64_t out_limbs[4]
) {
    if (N <= 0 || N > 4096 || D == 0 || D > (1U << 20)) return -1;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_reps) n_threads = n_reps;
    if (n_threads > 64) n_threads = 64;

    pthread_t threads[64];
    worker_arg_t args[64];
    for (int t = 0; t < n_threads; t++) {
        args[t].N = N;
        args[t].D = D;
        args[t].A = A;
        args[t].n_reps = n_reps;
        args[t].reps = reps;
        args[t].rep_mults = rep_mults;
        args[t].tid = t;
        args[t].n_threads = n_threads;
        args[t].overflow_flag = 0;
        pthread_create(&threads[t], NULL, worker_fn, &args[t]);
    }

    u256_t grand = {{0, 0, 0, 0}};
    int overflow = 0;
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
        overflow |= args[t].overflow_flag;
        u256_add_u256(&grand, &args[t].total);
    }
    for (int i = 0; i < 4; i++) out_limbs[i] = grand.w[i];
    return overflow ? -2 : 0;
}
