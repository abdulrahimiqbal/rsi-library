/*
 * Independent Exact Verifier B (Zero-Float Multi-Prime Modular CRT)
 * for Erdős (1962) K4 Ramsey Multiplicity (C_{89a}) step graphons.
 *
 * Completely independent algorithm and implementation from verify_int128.c:
 * computes the exact integer monochromatic K4 numerator modulo each prime p < 3.2e7
 * using pure 64-bit unsigned integer modular arithmetic (zero floating-point ops),
 * skipping strictly zero entries via per-row compact index lists (exact for any matrix).
 *
 * Overflow proof:
 *   For p < 32,000,000 and N <= 4096:
 *     max dot product sum_{k=0}^{N-1} a_k * b_k <= 4096 * (p - 1)^2 < 4.2e18 < 2^64 (1.84e19).
 *   Therefore every inner loop accumulates in uint64_t with ZERO overflow and reduces mod p once.
 */
#include <stdint.h>
#include <stdlib.h>
#include <pthread.h>

int verify_generators_c(int N, const uint32_t *R, int n_gens, const int *gens) {
    for (int g = 0; g < n_gens; g++) {
        const int *gp = gens + (size_t)g * N;
        for (int i = 0; i < N; i++) {
            int gi = gp[i];
            if (gi < 0 || gi >= N) return -(g + 1);
            const uint32_t *ri = R + (size_t)i * N;
            const uint32_t *rgi = R + (size_t)gi * N;
            for (int j = 0; j < N; j++) {
                if (rgi[gp[j]] != ri[j]) return -(g + 1);
            }
        }
    }
    return 0;
}

typedef struct {
    int N;
    uint32_t prime;
    const uint32_t *A_mod;  /* N x N entries already reduced mod prime */
    int n_reps;
    const int *reps;
    const uint32_t *rep_mults_mod;
    int tid;
    int n_threads;
    uint64_t result_mod;
} crt_arg_t;

static void *crt_worker(void *arg_p) {
    crt_arg_t *arg = (crt_arg_t *)arg_p;
    const int N = arg->N;
    const uint64_t P = (uint64_t)arg->prime;
    const uint32_t *A = arg->A_mod;

    int *nbr = (int *)malloc((size_t)N * sizeof(int));
    uint32_t *ai = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *M = (uint32_t *)malloc((size_t)N * (size_t)N * sizeof(uint32_t));
    uint32_t *Q = (uint32_t *)malloc((size_t)N * (size_t)N * sizeof(uint32_t));
    int *nz_off = (int *)malloc(((size_t)N + 1) * sizeof(int));
    int *nz_col = (int *)malloc((size_t)N * (size_t)N * sizeof(int));
    uint32_t *nz_val = (uint32_t *)malloc((size_t)N * (size_t)N * sizeof(uint32_t));

    uint64_t total_mod = 0;

    for (int idx = arg->tid; idx < arg->n_reps; idx += arg->n_threads) {
        int i = arg->reps[idx];
        uint64_t mult = (uint64_t)arg->rep_mults_mod[idx];
        const uint32_t *row_i = A + (size_t)i * N;

        int K = 0;
        for (int j = 0; j < N; j++) {
            uint32_t v = row_i[j];
            if (v != 0) {
                nbr[K] = j;
                ai[K] = v;
                K++;
            }
        }
        if (K == 0) continue;

        /* Build dense Q[v, k] = (M[v, k] * ai[k]) % P and compact nonzero CSR for M[u, k] */
        int pos = 0;
        for (int u = 0; u < K; u++) {
            nz_off[u] = pos;
            const uint32_t *row_u = A + (size_t)nbr[u] * N;
            uint32_t *Mu = M + (size_t)u * K;
            uint32_t *Qu = Q + (size_t)u * K;
            for (int k = 0; k < K; k++) {
                uint32_t mval = row_u[nbr[k]];
                Mu[k] = mval;
                if (mval != 0) {
                    Qu[k] = (uint32_t)(((uint64_t)mval * (uint64_t)ai[k]) % P);
                    nz_col[pos] = k;
                    nz_val[pos] = mval;
                    pos++;
                } else {
                    Qu[k] = 0;
                }
            }
        }
        nz_off[K] = pos;

        uint64_t row_mod = 0;
        for (int u = 0; u < K; u++) {
            const uint32_t *Mu = M + (size_t)u * K;
            const int s = nz_off[u];
            const int e = nz_off[u + 1];
            const int *cols = nz_col + s;
            const uint32_t *vals = nz_val + s;
            const int len = e - s;
            uint64_t au = (uint64_t)ai[u];
            uint64_t u_acc = 0;

            for (int v = u; v < K; v++) {
                uint32_t muv = Mu[v];
                if (muv == 0) continue;
                const uint32_t *Qv = Q + (size_t)v * K;
                uint64_t dot = 0;
                int t = 0;
                for (; t + 3 < len; t += 4) {
                    dot += (uint64_t)vals[t]     * (uint64_t)Qv[cols[t]];
                    dot += (uint64_t)vals[t + 1] * (uint64_t)Qv[cols[t + 1]];
                    dot += (uint64_t)vals[t + 2] * (uint64_t)Qv[cols[t + 2]];
                    dot += (uint64_t)vals[t + 3] * (uint64_t)Qv[cols[t + 3]];
                }
                for (; t < len; t++) {
                    dot += (uint64_t)vals[t] * (uint64_t)Qv[cols[t]];
                }
                dot %= P;
                uint64_t term = (dot * (uint64_t)muv) % P;
                term = (term * (uint64_t)ai[v]) % P;
                if (u != v) {
                    term += term;
                    if (term >= P) term -= P;
                }
                u_acc += term;
                if (u_acc >= P) u_acc -= P;
            }
            row_mod = (row_mod + (au * u_acc) % P) % P;
        }
        total_mod = (total_mod + (row_mod * mult) % P) % P;
    }

    free(nbr); free(ai); free(M); free(Q); free(nz_off); free(nz_col); free(nz_val);
    arg->result_mod = total_mod;
    return NULL;
}

int exact_k4_mod_prime(
    int N,
    uint32_t prime,
    const uint32_t *A_mod,
    int n_reps,
    const int *reps,
    const uint32_t *rep_mults_mod,
    int n_threads,
    uint64_t *out_mod
) {
    if (N <= 0 || N > 4096 || prime < 3 || prime >= 32000000U) return -1;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_reps) n_threads = n_reps;
    if (n_threads > 64) n_threads = 64;

    pthread_t threads[64];
    crt_arg_t args[64];
    for (int t = 0; t < n_threads; t++) {
        args[t].N = N;
        args[t].prime = prime;
        args[t].A_mod = A_mod;
        args[t].n_reps = n_reps;
        args[t].reps = reps;
        args[t].rep_mults_mod = rep_mults_mod;
        args[t].tid = t;
        args[t].n_threads = n_threads;
        args[t].result_mod = 0;
        pthread_create(&threads[t], NULL, crt_worker, &args[t]);
    }

    uint64_t total = 0;
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
        total = (total + args[t].result_mod) % (uint64_t)prime;
    }
    *out_mod = total;
    return 0;
}
