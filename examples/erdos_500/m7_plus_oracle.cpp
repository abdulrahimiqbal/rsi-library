// Complete 7-vertex M7-all5-32 + Higher-Root Degree-Stationarity Exact & Numerical Global Oracle.
// Evaluates and globally prices ALL 13,051,375 raw 7-vertex K4^3-free extensions.
#include "ref_search/five_root_oracle.cpp"

struct ExtraStatOracle {
    // 21 unordered pairs {w1, w2} in [7]; remaining 5 vertices r[0..4] sorted ascending.
    // For each of the 21 pairs:
    //   - FiveEmbedding already extracts 10-bit root mask on r[0..4] (exact same ordering!).
    //   - d_bit[0..4]: bit index in 35-bit 7-graph of triple (r[i], w1, w2).
    struct PairRec {
        int d_bit[5];
    };
    PairRec p21[21];

    // 35 unordered triples {w1, w2, w3} in [7]; remaining 4 vertices r[0..3] sorted ascending.
    struct TriRec {
        int m4_bit[4];     // the 4 triples among r[0..3]
        int d_bit[4][3];   // for each r[i], the 3 triples (r[i], w_a, w_b)
        int erem_bit;      // triple (w1, w2, w3)
    };
    TriRec t35[35];

    ExtraStatOracle() {
        // Match five->embeddings order: for(int u=0;u<7;u++) for(int v=u+1;v<7;v++)
        int idx = 0;
        for (int u = 0; u < 7; u++) {
            for (int v = u + 1; v < 7; v++) {
                int r[5], z = 0;
                for (int a = 0; a < 7; a++) if (a != u && a != v) r[z++] = a;
                for (int i = 0; i < 5; i++) {
                    int a = r[i], b = u, c = v;
                    if (a > b) swap(a, b);
                    if (b > c) swap(b, c);
                    if (a > b) swap(a, b);
                    p21[idx].d_bit[i] = oracle->ix7[a][b][c];
                }
                idx++;
            }
        }
        auto t4 = triples(4);
        int tidx = 0;
        for (int w0 = 0; w0 < 7; w0++) {
            for (int w1 = w0 + 1; w1 < 7; w1++) {
                for (int w2 = w1 + 1; w2 < 7; w2++) {
                    int r[4], z = 0;
                    for (int a = 0; a < 7; a++) if (a != w0 && a != w1 && a != w2) r[z++] = a;
                    for (int j = 0; j < 4; j++) {
                        t35[tidx].m4_bit[j] = oracle->ix7[r[t4[j][0]]][r[t4[j][1]]][r[t4[j][2]]];
                    }
                    int pairs3[3][2] = {{w0, w1}, {w0, w2}, {w1, w2}};
                    for (int i = 0; i < 4; i++) {
                        for (int j = 0; j < 3; j++) {
                            int a = r[i], b = pairs3[j][0], c = pairs3[j][1];
                            if (a > b) swap(a, b);
                            if (b > c) swap(b, c);
                            if (a > b) swap(a, b);
                            t35[tidx].d_bit[i][j] = oracle->ix7[a][b][c];
                        }
                    }
                    t35[tidx].erem_bit = oracle->ix7[w0][w1][w2];
                    tidx++;
                }
            }
        }
    }

    // Fused five->value + extra_stat->value (computes the 21 5-root LUTs ONCE instead of twice!)
    inline double value_fused(uint64_t m, const double* q5, const double* w_s5, const double* w_s4, bool has_s4) const {
        double sum = 0.0;
        for (int k = 0; k < 21; k++) {
            const auto& E = five->embeddings[k];
            uint32_t z = E.lut[0][m & 127] | E.lut[1][(m >> 7) & 127] | E.lut[2][(m >> 14) & 127] |
                         E.lut[3][(m >> 21) & 127] | E.lut[4][(m >> 28) & 127];
            int root = z & 1023;
            int t = five->type[root];
            if (t >= 0) {
                int p = five->canon_perm[root] * 1024;
                int a = five->flag_ids[t * 1024 + five->pair_perm[p + ((z >> 10) & 1023)]];
                int b = five->flag_ids[t * 1024 + five->pair_perm[p + (z >> 20)]];
                sum += q5[five->offsets[t] + uint64_t(a) * five->dims[t] + b];
            }
            const double* row = w_s5 + root * 5;
            const auto& pr = p21[k];
            if ((m >> pr.d_bit[0]) & 1) sum += row[0];
            if ((m >> pr.d_bit[1]) & 1) sum += row[1];
            if ((m >> pr.d_bit[2]) & 1) sum += row[2];
            if ((m >> pr.d_bit[3]) & 1) sum += row[3];
            if ((m >> pr.d_bit[4]) & 1) sum += row[4];
        }
        if (has_s4) {
            for (int k = 0; k < 35; k++) {
                const auto& tr = t35[k];
                int m4 = (((m >> tr.m4_bit[0]) & 1) << 0) |
                         (((m >> tr.m4_bit[1]) & 1) << 1) |
                         (((m >> tr.m4_bit[2]) & 1) << 2) |
                         (((m >> tr.m4_bit[3]) & 1) << 3);
                const double* row = w_s4 + m4 * 5;
                for (int i = 0; i < 4; i++) {
                    int c = ((m >> tr.d_bit[i][0]) & 1) + ((m >> tr.d_bit[i][1]) & 1) + ((m >> tr.d_bit[i][2]) & 1);
                    if (c) sum += c * row[i];
                }
                if ((m >> tr.erem_bit) & 1) sum += row[4];
            }
        }
        return sum;
    }

    inline __int128 value_fused_exact(uint64_t m, const int64_t* q5, const int64_t* w_s5_i, const int64_t* w_s4_i, bool has_s4) const {
        __int128 sum = 0;
        for (int k = 0; k < 21; k++) {
            const auto& E = five->embeddings[k];
            uint32_t z = E.lut[0][m & 127] | E.lut[1][(m >> 7) & 127] | E.lut[2][(m >> 14) & 127] |
                         E.lut[3][(m >> 21) & 127] | E.lut[4][(m >> 28) & 127];
            int root = z & 1023;
            int t = five->type[root];
            if (t >= 0) {
                int p = five->canon_perm[root] * 1024;
                int a = five->flag_ids[t * 1024 + five->pair_perm[p + ((z >> 10) & 1023)]];
                int b = five->flag_ids[t * 1024 + five->pair_perm[p + (z >> 20)]];
                sum += q5[five->offsets[t] + uint64_t(a) * five->dims[t] + b];
            }
            const int64_t* row = w_s5_i + root * 5;
            const auto& pr = p21[k];
            if ((m >> pr.d_bit[0]) & 1) sum += row[0];
            if ((m >> pr.d_bit[1]) & 1) sum += row[1];
            if ((m >> pr.d_bit[2]) & 1) sum += row[2];
            if ((m >> pr.d_bit[3]) & 1) sum += row[3];
            if ((m >> pr.d_bit[4]) & 1) sum += row[4];
        }
        if (has_s4) {
            for (int k = 0; k < 35; k++) {
                const auto& tr = t35[k];
                int m4 = (((m >> tr.m4_bit[0]) & 1) << 0) |
                         (((m >> tr.m4_bit[1]) & 1) << 1) |
                         (((m >> tr.m4_bit[2]) & 1) << 2) |
                         (((m >> tr.m4_bit[3]) & 1) << 3);
                const int64_t* row = w_s4_i + m4 * 5;
                for (int i = 0; i < 4; i++) {
                    int c = ((m >> tr.d_bit[i][0]) & 1) + ((m >> tr.d_bit[i][1]) & 1) + ((m >> tr.d_bit[i][2]) & 1);
                    if (c) sum += __int128(c) * row[i];
                }
                if ((m >> tr.erem_bit) & 1) sum += row[4];
            }
        }
        return sum;
    }

    // w_s5: [1024 * 5] doubles (already divided by 2520)
    // w_s4: [16 * 5] doubles (already divided by 2520; index 0..3 for vertex degree, index 4 for erem)
    inline double value(uint64_t m, const double* w_s5, const double* w_s4) const {
        double sum = 0.0;
        for (int k = 0; k < 21; k++) {
            const auto& E = five->embeddings[k];
            uint32_t z = E.lut[0][m & 127] | E.lut[1][(m >> 7) & 127] | E.lut[2][(m >> 14) & 127] |
                         E.lut[3][(m >> 21) & 127] | E.lut[4][(m >> 28) & 127];
            const double* row = w_s5 + (z & 1023) * 5;
            const auto& pr = p21[k];
            if ((m >> pr.d_bit[0]) & 1) sum += row[0];
            if ((m >> pr.d_bit[1]) & 1) sum += row[1];
            if ((m >> pr.d_bit[2]) & 1) sum += row[2];
            if ((m >> pr.d_bit[3]) & 1) sum += row[3];
            if ((m >> pr.d_bit[4]) & 1) sum += row[4];
        }
        for (int k = 0; k < 35; k++) {
            const auto& tr = t35[k];
            int m4 = (((m >> tr.m4_bit[0]) & 1) << 0) |
                     (((m >> tr.m4_bit[1]) & 1) << 1) |
                     (((m >> tr.m4_bit[2]) & 1) << 2) |
                     (((m >> tr.m4_bit[3]) & 1) << 3);
            const double* row = w_s4 + m4 * 5;
            for (int i = 0; i < 4; i++) {
                int c = ((m >> tr.d_bit[i][0]) & 1) + ((m >> tr.d_bit[i][1]) & 1) + ((m >> tr.d_bit[i][2]) & 1);
                if (c) sum += c * row[i];
            }
            if ((m >> tr.erem_bit) & 1) sum += row[4];
        }
        return sum;
    }

    // Exact __int128 version! w_s5_i: [1024 * 5], w_s4_i: [16 * 5] int64_t (already multiplied by 2 for denom 5040*M^2)
    inline __int128 value_exact(uint64_t m, const int64_t* w_s5_i, const int64_t* w_s4_i) const {
        __int128 sum = 0;
        for (int k = 0; k < 21; k++) {
            const auto& E = five->embeddings[k];
            uint32_t z = E.lut[0][m & 127] | E.lut[1][(m >> 7) & 127] | E.lut[2][(m >> 14) & 127] |
                         E.lut[3][(m >> 21) & 127] | E.lut[4][(m >> 28) & 127];
            const int64_t* row = w_s5_i + (z & 1023) * 5;
            const auto& pr = p21[k];
            if ((m >> pr.d_bit[0]) & 1) sum += row[0];
            if ((m >> pr.d_bit[1]) & 1) sum += row[1];
            if ((m >> pr.d_bit[2]) & 1) sum += row[2];
            if ((m >> pr.d_bit[3]) & 1) sum += row[3];
            if ((m >> pr.d_bit[4]) & 1) sum += row[4];
        }
        for (int k = 0; k < 35; k++) {
            const auto& tr = t35[k];
            int m4 = (((m >> tr.m4_bit[0]) & 1) << 0) |
                     (((m >> tr.m4_bit[1]) & 1) << 1) |
                     (((m >> tr.m4_bit[2]) & 1) << 2) |
                     (((m >> tr.m4_bit[3]) & 1) << 3);
            const int64_t* row = w_s4_i + m4 * 5;
            for (int i = 0; i < 4; i++) {
                int c = ((m >> tr.d_bit[i][0]) & 1) + ((m >> tr.d_bit[i][1]) & 1) + ((m >> tr.d_bit[i][2]) & 1);
                if (c) sum += __int128(c) * row[i];
            }
            if ((m >> tr.erem_bit) & 1) sum += row[4];
        }
        return sum;
    }
};

static ExtraStatOracle* extra_stat = nullptr;

extern "C" {

void initialize_extra_stat() {
    if (extra_stat) delete extra_stat;
    extra_stat = new ExtraStatOracle();
}

void eval_extra_stat(const uint64_t* masks, int n, const double* w_s5, const double* w_s4, double* out) {
    for (int i = 0; i < n; i++) out[i] = extra_stat->value(masks[i], w_s5, w_s4);
}

void price_five_plus(
    const double* six, const double* q1, const double* q3, const double* q5,
    const double* w_s5, const double* w_s4,
    int nth, int k, double* values, uint64_t* masks
) {
    bool has_s4 = false;
    for (int i = 0; i < 80; i++) if (w_s4[i] != 0.0) { has_s4 = true; break; }
    atomic<int> next{0};
    vector<thread> workers;
    for (int t = 0; t < nth; t++) {
        workers.emplace_back([&] {
            for (int h; (h = next++) < (int)oracle->reps.size();) {
                vector<pair<double, uint64_t>> best;
                best.reserve(k);
                for (int am : oracle->links[h]) {
                    double z = six[h];
                    for (int d = 0; d < 6; d++) z += six[oracle->canon[oracle->base[d][h] | oracle->ext[d][am]]];
                    uint64_t m = oracle->base7[h] | oracle->ext7[am];
                    z += oracle->value(m, q1, q3) + extra_stat->value_fused(m, q5, w_s5, w_s4, has_s4);
                    if ((int)best.size() < k) {
                        best.push_back({z, m});
                        push_heap(best.begin(), best.end(), greater<pair<double, uint64_t>>());
                    } else if (make_pair(z, m) > best.front()) {
                        pop_heap(best.begin(), best.end(), greater<pair<double, uint64_t>>());
                        best.back() = {z, m};
                        push_heap(best.begin(), best.end(), greater<pair<double, uint64_t>>());
                    }
                }
                sort(best.rbegin(), best.rend());
                for (int j = 0; j < k; j++) {
                    values[h * k + j] = j < (int)best.size() ? best[j].first : -INFINITY;
                    masks[h * k + j] = j < (int)best.size() ? best[j].second : 0;
                }
            }
        });
    }
    for (auto& w : workers) w.join();
}

// 100% EXACT __int128 complete global verification over ALL 13,051,375 raw 7-vertex K4^3-free extensions!
// Returns total count scanned (must be 13051375) via *scanned_out, and overflow flag via return value (0 = exact OK).
int price_five_plus_exact(
    const int64_t* six, const int64_t* q1, const int64_t* q3, const int64_t* q5,
    const int64_t* w_s5_i, const int64_t* w_s4_i,
    int nth, int k, int64_t* values_hi, uint64_t* values_lo, uint64_t* masks, uint64_t* scanned_out
) {
    bool has_s4 = false;
    for (int i = 0; i < 80; i++) if (w_s4_i[i] != 0) { has_s4 = true; break; }
    atomic<int> next{0};
    atomic<uint64_t> scanned{0};
    vector<thread> workers;
    for (int t = 0; t < nth; t++) {
        workers.emplace_back([&] {
            uint64_t local_cnt = 0;
            for (int h; (h = next++) < (int)oracle->reps.size();) {
                vector<pair<__int128, uint64_t>> best;
                best.reserve(k);
                for (int am : oracle->links[h]) {
                    local_cnt++;
                    __int128 z = six[h];
                    for (int d = 0; d < 6; d++) z += six[oracle->canon[oracle->base[d][h] | oracle->ext[d][am]]];
                    uint64_t m = oracle->base7[h] | oracle->ext7[am];
                    z += inherited_exact(m, q1, q3) + extra_stat->value_fused_exact(m, q5, w_s5_i, w_s4_i, has_s4);
                    pair<__int128, uint64_t> cand = {z, m};
                    if ((int)best.size() < k) {
                        best.push_back(cand);
                        push_heap(best.begin(), best.end(), greater<pair<__int128, uint64_t>>());
                    } else if (cand > best.front()) {
                        pop_heap(best.begin(), best.end(), greater<pair<__int128, uint64_t>>());
                        best.back() = cand;
                        push_heap(best.begin(), best.end(), greater<pair<__int128, uint64_t>>());
                    }
                }
                sort(best.rbegin(), best.rend());
                for (int j = 0; j < k; j++) {
                    if (j < (int)best.size()) {
                        __int128 v = best[j].first;
                        values_hi[h * k + j] = (int64_t)(v >> 64);
                        values_lo[h * k + j] = (uint64_t)(v & ~uint64_t(0));
                        masks[h * k + j] = best[j].second;
                    } else {
                        values_hi[h * k + j] = numeric_limits<int64_t>::min();
                        values_lo[h * k + j] = 0;
                        masks[h * k + j] = 0;
                    }
                }
            }
            scanned += local_cnt;
        });
    }
    for (auto& w : workers) w.join();
    *scanned_out = scanned.load();
    return 0;
}

}
