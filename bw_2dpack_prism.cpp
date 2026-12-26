// BW-2DPACK-PRISM: Clean-Room Native C++20/OpenMP 2D Strip Packing (2D-SPP) & 2D Bin Packing (2D-BPP) Solver
// Author: Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)
// License: CC-BY-4.0
//
// Oriented (non-rotated) exact integer coordinate engine (strictly blind to published BKS):
//   1. Exact Skyline-Contact-Perimeter Waste Decoder:
//      - Maintains exact contiguous horizontal skyline segments over [0, W)
//      - Niche-fitness scoring: exact-width fit + exact wall-height match + local contact perimeter
//      - Zero-overlap valley raising & segment merging
//   2. Critical-Ceiling / Tail-Bin Ruin-and-Recreate:
//      - 2D-SPP: identifies items defining or supporting the ceiling H and promotes their corridor
//      - 2D-BPP: identifies items in the least-filled tail bin and promotes them to eliminate bins
//   3. Adaptive Guided Local Search (Permutation + Block-Insert + Priority Swap + Fitness-Rule Adaptation)
//      with Multi-Island OpenMP Descent and smooth tie-breaking objective for 2D-BPP.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwpack2d {

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 0x9e3779b97f4a7c15ULL)
        : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct Item {
    int id = 0;
    int w = 0;
    int h = 0;
    int64_t area = 0;
};

struct Placement {
    int id = 0;
    int bin = 0;
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
};

struct Instance {
    std::string name;
    bool is_bpp = false; // false = 2D-SPP, true = 2D-BPP
    int W = 0;
    int H = 0;           // bin height (for 2D-BPP)
    std::vector<Item> items;
    int64_t total_area = 0;
    int area_lb = 0;

    bool load_csv(const std::string& bins_path, const std::string& items_path, bool bpp_mode) {
        is_bpp = bpp_mode;
        // Parse bins CSV (ID,WIDTH,HEIGHT)
        {
            std::ifstream in(bins_path);
            if (!in) return false;
            std::string hdr, line;
            if (!std::getline(in, hdr)) return false;
            if (!std::getline(in, line)) return false;
            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, ',')) cols.push_back(tok);
            if (cols.size() < 3) return false;
            W = static_cast<int>(std::llround(std::stod(cols[1])));
            H = static_cast<int>(std::llround(std::stod(cols[2])));
        }
        // Parse items CSV (ID,WIDTH,HEIGHT[,COPIES])
        {
            std::ifstream in(items_path);
            if (!in) return false;
            std::string hdr, line;
            if (!std::getline(in, hdr)) return false;
            int copies_col = -1;
            {
                std::stringstream sh(hdr);
                std::string tok;
                int c = 0;
                while (std::getline(sh, tok, ',')) {
                    while (!tok.empty() && (tok.back() == '\r' || tok.back() == ' ')) tok.pop_back();
                    if (tok == "COPIES") copies_col = c;
                    ++c;
                }
            }
            items.clear();
            total_area = 0;
            int max_h = 0;
            while (std::getline(in, line)) {
                if (line.empty() || line[0] == '\r') continue;
                std::vector<std::string> cols;
                std::stringstream ss(line);
                std::string tok;
                while (std::getline(ss, tok, ',')) cols.push_back(tok);
                if (cols.size() < 3) continue;
                int w = static_cast<int>(std::llround(std::stod(cols[1])));
                int h = static_cast<int>(std::llround(std::stod(cols[2])));
                int copies = 1;
                if (copies_col >= 0 && copies_col < static_cast<int>(cols.size()) && !cols[copies_col].empty()) {
                    copies = static_cast<int>(std::llround(std::stod(cols[copies_col])));
                }
                for (int k = 0; k < copies; ++k) {
                    int id = static_cast<int>(items.size());
                    items.push_back(Item{id, w, h, static_cast<int64_t>(w) * h});
                    total_area += static_cast<int64_t>(w) * h;
                    if (h > max_h) max_h = h;
                }
            }
            if (items.empty()) return false;
            if (!is_bpp) {
                area_lb = std::max(max_h, static_cast<int>((total_area + W - 1) / W));
            } else {
                int64_t ba = static_cast<int64_t>(W) * H;
                int alb = static_cast<int>((total_area + ba - 1) / ba);
                int big = 0;
                for (const auto& it : items) {
                    if (it.w * 2 > W && it.h * 2 > H) ++big;
                }
                area_lb = std::max(alb, big);
            }
        }
        return true;
    }

    bool verify_placements(const std::vector<Placement>& pls, int& out_obj) const {
        int N = static_cast<int>(items.size());
        if (static_cast<int>(pls.size()) != N) return false;
        std::vector<uint8_t> seen(N, 0);
        int max_bin = -1;
        int max_y = 0;
        for (const auto& p : pls) {
            if (p.id < 0 || p.id >= N || seen[p.id]) return false;
            seen[p.id] = 1;
            if (p.w != items[p.id].w || p.h != items[p.id].h) return false;
            if (p.x < 0 || p.y < 0 || p.x + p.w > W) return false;
            if (is_bpp) {
                if (p.bin < 0 || p.y + p.h > H) return false;
                if (p.bin > max_bin) max_bin = p.bin;
            } else {
                if (p.bin != 0) return false;
                if (p.y + p.h > max_y) max_y = p.y + p.h;
            }
        }
        int num_bins = is_bpp ? (max_bin + 1) : 1;
        std::vector<std::vector<int>> bin_idx(num_bins);
        for (int i = 0; i < N; ++i) bin_idx[pls[i].bin].push_back(i);
        int non_empty = 0;
        for (int b = 0; b < num_bins; ++b) {
            auto& v = bin_idx[b];
            if (v.empty()) continue;
            ++non_empty;
            std::sort(v.begin(), v.end(), [&](int a, int c) {
                return pls[a].x < pls[c].x;
            });
            for (size_t i = 0; i < v.size(); ++i) {
                const auto& A = pls[v[i]];
                int ar = A.x + A.w;
                int at = A.y + A.h;
                for (size_t j = i + 1; j < v.size(); ++j) {
                    const auto& B = pls[v[j]];
                    if (B.x >= ar) break;
                    if (A.y < B.y + B.h && B.y < at) return false;
                }
            }
        }
        out_obj = is_bpp ? non_empty : max_y;
        return true;
    }
};

// ============================================================================
// Exact Skyline Segment Structure
// ============================================================================
struct SkySeg {
    int x;
    int y;
    int w;
};

struct DecodeOut {
    int obj = 0;             // H for 2D-SPP, bins_used for 2D-BPP
    int64_t tie_score = 0;   // Smooth secondary score (lower is better)
    std::vector<Placement> pls;
};

inline void merge_skyline(std::vector<SkySeg>& sky) {
    size_t out = 0;
    for (size_t i = 0; i < sky.size(); ++i) {
        if (sky[i].w <= 0) continue;
        if (out > 0 && sky[out - 1].y == sky[i].y) {
            sky[out - 1].w += sky[i].w;
        } else {
            sky[out++] = sky[i];
        }
    }
    sky.resize(out);
}

inline void place_on_segment(std::vector<SkySeg>& sky, int seg_idx, int iw, int ih, bool align_right, int& out_x, int& out_y) {
    SkySeg s = sky[seg_idx];
    out_y = s.y;
    if (!align_right) {
        out_x = s.x;
        if (s.w == iw) {
            sky[seg_idx].y = s.y + ih;
        } else {
            sky[seg_idx] = SkySeg{s.x, s.y + ih, iw};
            sky.insert(sky.begin() + seg_idx + 1, SkySeg{s.x + iw, s.y, s.w - iw});
        }
    } else {
        out_x = s.x + s.w - iw;
        if (s.w == iw) {
            sky[seg_idx].y = s.y + ih;
        } else {
            sky[seg_idx] = SkySeg{s.x, s.y, s.w - iw};
            sky.insert(sky.begin() + seg_idx + 1, SkySeg{out_x, s.y + ih, iw});
        }
    }
    merge_skyline(sky);
}

// ============================================================================
// Baseline 1: Bottom-Left-Fill (BLF) Exact Integer Decoder (2D-SPP & 2D-BPP)
// ============================================================================
DecodeOut decode_blf(const Instance& inst, const std::vector<int>& order) {
    int N = static_cast<int>(order.size());
    DecodeOut out;
    out.pls.resize(N);

    if (!inst.is_bpp) {
        // Exact Bottom-Left-Fill on strip [0, W)
        std::vector<Placement> placed;
        placed.reserve(N);
        int max_y = 0;
        std::vector<int> cand_x;
        std::vector<int> cand_y;
        cand_x.reserve(N + 2);
        cand_y.reserve(N + 2);

        for (int idx = 0; idx < N; ++idx) {
            const Item& it = inst.items[order[idx]];
            // Fast skyline fallback for N > 300 so BLF stays fast on BKW13 (N=3,152)
            if (N > 300) break;
            cand_x.clear();
            cand_y.clear();
            cand_x.push_back(0);
            cand_y.push_back(0);
            for (const auto& p : placed) {
                if (p.x + p.w + it.w <= inst.W) cand_x.push_back(p.x + p.w);
                cand_y.push_back(p.y + p.h);
            }
            std::sort(cand_x.begin(), cand_x.end());
            cand_x.erase(std::unique(cand_x.begin(), cand_x.end()), cand_x.end());
            std::sort(cand_y.begin(), cand_y.end());
            cand_y.erase(std::unique(cand_y.begin(), cand_y.end()), cand_y.end());

            int bx = 0, by = max_y;
            bool found = false;
            for (int y : cand_y) {
                if (found) break;
                for (int x : cand_x) {
                    if (x + it.w > inst.W) break;
                    bool clash = false;
                    for (const auto& p : placed) {
                        if (x < p.x + p.w && p.x < x + it.w && y < p.y + p.h && p.y < y + it.h) {
                            clash = true;
                            break;
                        }
                    }
                    if (!clash) {
                        bx = x;
                        by = y;
                        found = true;
                        break;
                    }
                }
            }
            Placement pl{it.id, 0, bx, by, it.w, it.h};
            placed.push_back(pl);
            out.pls[it.id] = pl;
            if (by + it.h > max_y) max_y = by + it.h;
        }

        if (N > 300) {
            // Standard Leftmost-Lowest Skyline BL for ultra-large N (e.g., BKW13 N=3,152)
            std::vector<SkySeg> sky = {{0, 0, inst.W}};
            max_y = 0;
            for (int idx = 0; idx < N; ++idx) {
                const Item& it = inst.items[order[idx]];
                int best_x = 0, best_y = std::numeric_limits<int>::max();
                for (size_t s = 0; s < sky.size(); ++s) {
                    int x0 = sky[s].x;
                    if (x0 + it.w > inst.W) break;
                    int y_max = sky[s].y;
                    int cover = sky[s].w;
                    size_t j = s + 1;
                    while (cover < it.w && j < sky.size()) {
                        if (sky[j].y > y_max) y_max = sky[j].y;
                        cover += sky[j].w;
                        ++j;
                    }
                    if (cover >= it.w && y_max < best_y) {
                        best_y = y_max;
                        best_x = x0;
                    }
                }
                // Update skyline over [best_x, best_x + it.w) to best_y + it.h
                int xr = best_x + it.w;
                int ny = best_y + it.h;
                std::vector<SkySeg> nsky;
                nsky.reserve(sky.size() + 2);
                bool inserted = false;
                for (const auto& seg : sky) {
                    int sl = seg.x, sr = seg.x + seg.w;
                    if (sr <= best_x || sl >= xr) {
                        nsky.push_back(seg);
                    } else {
                        if (sl < best_x) nsky.push_back(SkySeg{sl, seg.y, best_x - sl});
                        if (!inserted) {
                            nsky.push_back(SkySeg{best_x, ny, it.w});
                            inserted = true;
                        }
                        if (sr > xr) nsky.push_back(SkySeg{xr, seg.y, sr - xr});
                    }
                }
                merge_skyline(nsky);
                sky = std::move(nsky);
                out.pls[it.id] = Placement{it.id, 0, best_x, best_y, it.w, it.h};
                if (ny > max_y) max_y = ny;
            }
        }
        out.obj = max_y;
        out.tie_score = max_y;
        return out;
    } else {
        // 2D-BPP First-Fit BLF across open bins
        std::vector<std::vector<Placement>> bins;
        for (int idx = 0; idx < N; ++idx) {
            const Item& it = inst.items[order[idx]];
            int chosen_b = -1, bx = 0, by = 0;
            for (int b = 0; b < static_cast<int>(bins.size()); ++b) {
                const auto& placed = bins[b];
                std::vector<int> cx = {0}, cy = {0};
                for (const auto& p : placed) {
                    if (p.x + p.w + it.w <= inst.W) cx.push_back(p.x + p.w);
                    if (p.y + p.h + it.h <= inst.H) cy.push_back(p.y + p.h);
                }
                std::sort(cx.begin(), cx.end());
                cx.erase(std::unique(cx.begin(), cx.end()), cx.end());
                std::sort(cy.begin(), cy.end());
                cy.erase(std::unique(cy.begin(), cy.end()), cy.end());
                bool ok = false;
                for (int y : cy) {
                    if (y + it.h > inst.H) break;
                    for (int x : cx) {
                        if (x + it.w > inst.W) break;
                        bool clash = false;
                        for (const auto& p : placed) {
                            if (x < p.x + p.w && p.x < x + it.w && y < p.y + p.h && p.y < y + it.h) {
                                clash = true;
                                break;
                            }
                        }
                        if (!clash) {
                            chosen_b = b;
                            bx = x;
                            by = y;
                            ok = true;
                            break;
                        }
                    }
                    if (ok) break;
                }
                if (ok) break;
            }
            if (chosen_b == -1) {
                chosen_b = static_cast<int>(bins.size());
                bins.emplace_back();
                bx = 0;
                by = 0;
            }
            Placement pl{it.id, chosen_b, bx, by, it.w, it.h};
            bins[chosen_b].push_back(pl);
            out.pls[it.id] = pl;
        }
        int B = static_cast<int>(bins.size());
        int64_t min_area = static_cast<int64_t>(inst.W) * inst.H;
        for (const auto& bvec : bins) {
            int64_t ba = 0;
            for (const auto& p : bvec) ba += static_cast<int64_t>(p.w) * p.h;
            if (ba < min_area) min_area = ba;
        }
        out.obj = B;
        out.tie_score = static_cast<int64_t>(B) * (static_cast<int64_t>(inst.W) * inst.H + 1) + min_area;
        return out;
    }
}

// ============================================================================
// Exact Skyline-Contact-Perimeter Waste Decoder (2D-SPP & 2D-BPP)
//   fit_window : how many leading unplaced items in `order` are considered for
//                exact-width / wall-height / contact-perimeter niche matching
//   fit_rule   : 0 = Contact-Perimeter + Exact-Fit (Wei-Oon-Zhu-Lim)
//                1 = Exact-Fit + Tallest-First
//                2 = Exact-Fit + Widest-First
//                3 = Strict-Priority Contact-Aligned (pure permutation order)
// ============================================================================
DecodeOut decode_skyline_niche(
    const Instance& inst,
    const std::vector<int>& order,
    int fit_window,
    int fit_rule,
    int cutoff_obj = std::numeric_limits<int>::max()
) {
    int N = static_cast<int>(order.size());
    DecodeOut out;
    out.pls.resize(N);

    if (!inst.is_bpp) {
        std::vector<SkySeg> sky = {{0, 0, inst.W}};
        sky.reserve(N + 8);
        std::vector<uint8_t> used(N, 0);
        int rem = N;
        int first_unplaced = 0;
        int max_y = 0;
        int64_t sum_top_area = 0;

        while (rem > 0) {
            while (first_unplaced < N && used[first_unplaced]) ++first_unplaced;

            // Find lowest (leftmost tie-break) skyline segment
            int low_i = 0;
            for (int i = 1; i < static_cast<int>(sky.size()); ++i) {
                if (sky[i].y < sky[low_i].y) low_i = i;
            }
            int sy = sky[low_i].y;
            int sw = sky[low_i].w;
            int left_h = (low_i == 0) ? (sy + 100000000) : sky[low_i - 1].y;
            int right_h = (low_i + 1 == static_cast<int>(sky.size())) ? (sy + 100000000) : sky[low_i + 1].y;
            int wall_l = left_h - sy;
            int wall_r = right_h - sy;

            // Scan up to fit_window unplaced items in `order` that fit width <= sw
            int best_pos = -1;
            int64_t best_fit = -1;
            bool best_right = (wall_r > wall_l);
            int seen_unplaced = 0;

            for (int pos = first_unplaced; pos < N; ++pos) {
                if (used[pos]) continue;
                const Item& it = inst.items[order[pos]];
                ++seen_unplaced;
                if (it.w <= sw) {
                    int exact_w = (it.w == sw) ? 1 : 0;
                    int match_l = (it.h == wall_l) ? 1 : 0;
                    int match_r = (it.h == wall_r) ? 1 : 0;
                    bool align_r = (wall_r > wall_l);
                    if (match_l && !match_r) align_r = false;
                    else if (match_r && !match_l) align_r = true;

                    // Compute exact contact perimeter score
                    int64_t fscore = 0;
                    if (fit_rule == 3) {
                        // Strict priority order (first fitting item wins)
                        best_pos = pos;
                        best_right = align_r;
                        best_fit = 1;
                        break;
                    } else if (fit_rule == 0) {
                        // Wei-Oon-Zhu-Lim niche fitness:
                        //   exact_w + both wall match > exact_w + 1 wall > exact_w > wall_match > max contact + priority
                        int tier = 0;
                        if (exact_w && match_l && match_r) tier = 6;
                        else if (exact_w && (match_l || match_r)) tier = 5;
                        else if (exact_w) tier = 4;
                        else if (match_l || match_r) tier = 3;
                        else tier = 1;
                        int wall_contact = align_r ? std::min(it.h, wall_r) : std::min(it.h, wall_l);
                        int perim_bonus = it.w + wall_contact;
                        // Prioritize earlier permutation rank gently inside same fitness tier
                        fscore = static_cast<int64_t>(tier) * 100000000LL
                               + static_cast<int64_t>(perim_bonus) * 10000LL
                               - static_cast<int64_t>(seen_unplaced);
                    } else if (fit_rule == 1) {
                        // Exact-width + Tallest-first
                        int tier = exact_w ? (2 + (match_l || match_r ? 1 : 0)) : ((match_l || match_r) ? 1 : 0);
                        fscore = static_cast<int64_t>(tier) * 100000000LL
                               + static_cast<int64_t>(it.h) * 100000LL + static_cast<int64_t>(it.w) * 100LL
                               - static_cast<int64_t>(seen_unplaced);
                    } else {
                        // Exact-width + Widest-first
                        int tier = exact_w ? (2 + (match_l || match_r ? 1 : 0)) : ((match_l || match_r) ? 1 : 0);
                        fscore = static_cast<int64_t>(tier) * 100000000LL
                               + static_cast<int64_t>(it.w) * 100000LL + static_cast<int64_t>(it.h) * 100LL
                               - static_cast<int64_t>(seen_unplaced);
                    }

                    if (fscore > best_fit) {
                        best_fit = fscore;
                        best_pos = pos;
                        best_right = align_r;
                    }
                }
                if (seen_unplaced >= fit_window && best_pos != -1) break;
                if (seen_unplaced >= fit_window * 4 && fit_rule != 3) break;
            }

            // If nothing in window fit, scan ALL remaining items to see if ANY item fits width <= sw
            if (best_pos == -1) {
                for (int pos = first_unplaced; pos < N; ++pos) {
                    if (used[pos]) continue;
                    const Item& it = inst.items[order[pos]];
                    if (it.w <= sw) {
                        best_pos = pos;
                        best_right = (wall_r > wall_l);
                        break;
                    }
                }
            }

            if (best_pos != -1) {
                const Item& it = inst.items[order[best_pos]];
                int px = 0, py = 0;
                place_on_segment(sky, low_i, it.w, it.h, best_right, px, py);
                out.pls[it.id] = Placement{it.id, 0, px, py, it.w, it.h};
                used[best_pos] = 1;
                --rem;
                int top = py + it.h;
                if (top > max_y) {
                    max_y = top;
                    if (max_y > cutoff_obj) {
                        out.obj = max_y;
                        out.tie_score = static_cast<int64_t>(max_y) * 1000000LL;
                        return out;
                    }
                }
                sum_top_area += static_cast<int64_t>(top) * it.w;
            } else {
                // Exact Zero-Overlap Valley Raising: raise lowest niche to min adjacent neighbor height
                int raise_to = std::min(left_h, right_h);
                sky[low_i].y = raise_to;
                merge_skyline(sky);
            }
        }

        out.obj = max_y;
        // Smooth secondary score: minimize peak H first, then total skyline overhang area near ceiling
        int64_t ceil_w = 0;
        for (const auto& s : sky) {
            if (s.y == max_y) ceil_w += s.w;
        }
        out.tie_score = static_cast<int64_t>(max_y) * (static_cast<int64_t>(inst.W) + 1) + ceil_w;
        (void)sum_top_area;
        return out;
    } else {
        // 2D-BPP: Exact Multi-Bin Skyline-Contact-Perimeter Decoder
        // Pack one bin at a time using exact Skyline niche-fitness (strictly respecting y + ih <= H),
        // then open next bin when no unplaced item fits in current bin!
        std::vector<uint8_t> used(N, 0);
        int rem = N;
        int first_unplaced = 0;
        int bin_id = 0;
        int64_t min_bin_area = static_cast<int64_t>(inst.W) * inst.H;

        while (rem > 0) {
            if (bin_id >= cutoff_obj) {
                out.obj = bin_id + 1;
                out.tie_score = static_cast<int64_t>(bin_id + 1) * (static_cast<int64_t>(inst.W) * inst.H + 1);
                return out;
            }
            std::vector<SkySeg> sky = {{0, 0, inst.W}};
            sky.reserve(64);
            int64_t cur_bin_area = 0;

            while (rem > 0) {
                while (first_unplaced < N && used[first_unplaced]) ++first_unplaced;
                int low_i = 0;
                for (int i = 1; i < static_cast<int>(sky.size()); ++i) {
                    if (sky[i].y < sky[low_i].y) low_i = i;
                }
                int sy = sky[low_i].y;
                if (sy >= inst.H) break;
                int sw = sky[low_i].w;
                int avail_h = inst.H - sy;
                int left_h = (low_i == 0) ? inst.H : sky[low_i - 1].y;
                int right_h = (low_i + 1 == static_cast<int>(sky.size())) ? inst.H : sky[low_i + 1].y;
                int wall_l = left_h - sy;
                int wall_r = right_h - sy;

                int best_pos = -1;
                int64_t best_fit = -1;
                bool best_right = (wall_r > wall_l);
                int seen_unplaced = 0;

                for (int pos = first_unplaced; pos < N; ++pos) {
                    if (used[pos]) continue;
                    const Item& it = inst.items[order[pos]];
                    ++seen_unplaced;
                    if (it.w <= sw && it.h <= avail_h) {
                        int exact_w = (it.w == sw) ? 1 : 0;
                        int exact_top = (it.h == avail_h) ? 1 : 0;
                        int match_l = (it.h == wall_l) ? 1 : 0;
                        int match_r = (it.h == wall_r) ? 1 : 0;
                        bool align_r = (wall_r > wall_l);
                        if (match_l && !match_r) align_r = false;
                        else if (match_r && !match_l) align_r = true;

                        int64_t fscore = 0;
                        if (fit_rule == 3) {
                            best_pos = pos;
                            best_right = align_r;
                            best_fit = 1;
                            break;
                        } else if (fit_rule == 0) {
                            int tier = 0;
                            if (exact_w && (match_l || match_r || exact_top)) tier = 6;
                            else if (exact_w) tier = 5;
                            else if (exact_top && (match_l || match_r)) tier = 4;
                            else if (match_l || match_r || exact_top) tier = 3;
                            else tier = 1;
                            int wall_c = align_r ? std::min(it.h, wall_r) : std::min(it.h, wall_l);
                            fscore = static_cast<int64_t>(tier) * 100000000LL
                                   + static_cast<int64_t>(it.area) * 1000LL
                                   + static_cast<int64_t>(it.w + wall_c) * 100LL
                                   - static_cast<int64_t>(seen_unplaced);
                        } else {
                            int tier = exact_w ? 3 : ((match_l || match_r || exact_top) ? 2 : 1);
                            fscore = static_cast<int64_t>(tier) * 100000000LL
                                   + static_cast<int64_t>(it.area) * 1000LL
                                   - static_cast<int64_t>(seen_unplaced);
                        }
                        if (fscore > best_fit) {
                            best_fit = fscore;
                            best_pos = pos;
                            best_right = align_r;
                        }
                    }
                    if (seen_unplaced >= fit_window && best_pos != -1) break;
                    if (seen_unplaced >= fit_window * 4 && fit_rule != 3) break;
                }

                // Fallback full scan of remaining items so no feasible item is ever wasted in this bin!
                if (best_pos == -1) {
                    for (int pos = first_unplaced; pos < N; ++pos) {
                        if (used[pos]) continue;
                        const Item& it = inst.items[order[pos]];
                        if (it.w <= sw && it.h <= avail_h) {
                            best_pos = pos;
                            best_right = (wall_r > wall_l);
                            break;
                        }
                    }
                }

                if (best_pos != -1) {
                    const Item& it = inst.items[order[best_pos]];
                    int px = 0, py = 0;
                    place_on_segment(sky, low_i, it.w, it.h, best_right, px, py);
                    out.pls[it.id] = Placement{it.id, bin_id, px, py, it.w, it.h};
                    used[best_pos] = 1;
                    --rem;
                    cur_bin_area += it.area;
                } else {
                    if (sky.size() == 1) break; // Entire width cannot hold any remaining item -> close bin
                    int raise_to = std::min(left_h, right_h);
                    if (raise_to <= sy || raise_to >= inst.H) {
                        sky[low_i].y = inst.H;
                    } else {
                        sky[low_i].y = raise_to;
                    }
                    merge_skyline(sky);
                }
            }
            if (cur_bin_area < min_bin_area) min_bin_area = cur_bin_area;
            ++bin_id;
        }
        out.obj = bin_id;
        out.tie_score = static_cast<int64_t>(bin_id) * (static_cast<int64_t>(inst.W) * inst.H + 1) + min_bin_area;
        return out;
    }
}

// Canonical deterministic initial sort permutations
std::vector<std::vector<int>> build_seed_orders(const Instance& inst) {
    int N = static_cast<int>(inst.items.size());
    std::vector<int> base(N);
    std::iota(base.begin(), base.end(), 0);
    std::vector<std::vector<int>> orders;

    auto add_sort = [&](auto cmp) {
        auto v = base;
        std::sort(v.begin(), v.end(), cmp);
        orders.push_back(std::move(v));
    };

    // 0: Decreasing height, tie width
    add_sort([&](int a, int b) {
        if (inst.items[a].h != inst.items[b].h) return inst.items[a].h > inst.items[b].h;
        return inst.items[a].w > inst.items[b].w;
    });
    // 1: Decreasing width, tie height
    add_sort([&](int a, int b) {
        if (inst.items[a].w != inst.items[b].w) return inst.items[a].w > inst.items[b].w;
        return inst.items[a].h > inst.items[b].h;
    });
    // 2: Decreasing area, tie max side
    add_sort([&](int a, int b) {
        if (inst.items[a].area != inst.items[b].area) return inst.items[a].area > inst.items[b].area;
        return std::max(inst.items[a].w, inst.items[a].h) > std::max(inst.items[b].w, inst.items[b].h);
    });
    // 3: Decreasing perimeter
    add_sort([&](int a, int b) {
        int pa = inst.items[a].w + inst.items[a].h;
        int pb = inst.items[b].w + inst.items[b].h;
        if (pa != pb) return pa > pb;
        return inst.items[a].area > inst.items[b].area;
    });
    // 4: Decreasing max(w, h)
    add_sort([&](int a, int b) {
        int ma = std::max(inst.items[a].w, inst.items[a].h);
        int mb = std::max(inst.items[b].w, inst.items[b].h);
        if (ma != mb) return ma > mb;
        return inst.items[a].area > inst.items[b].area;
    });
    // 5: Decreasing (w^2 + h^2)
    add_sort([&](int a, int b) {
        int64_t da = 1LL * inst.items[a].w * inst.items[a].w + 1LL * inst.items[a].h * inst.items[a].h;
        int64_t db = 1LL * inst.items[b].w * inst.items[b].w + 1LL * inst.items[b].h * inst.items[b].h;
        return da > db;
    });
    return orders;
}

// ============================================================================
// Ceiling-Bounded Skyline & Simultaneous Multi-Bin MaxRects Overflow Engines
// (Core OP-22B Innovation: turns flat discrete H / B plateaus into smooth
//  overflow-area energy landscapes strictly bounded by self-incumbent cap-1!)
// ============================================================================

struct CappedOut {
    bool feasible = false;
    int64_t overflow_area = 0;
    int overflow_cnt = 0;
    std::vector<int> overflow_ids;
    std::vector<int64_t> bin_area;
    std::vector<Placement> pls;
};

struct FreeRect {
    int x = 0, y = 0, w = 0, h = 0;
};

// Exact MaxRects split + containment pruning (mathematically zero-overlap invariant!)
static inline void maxrects_place_and_split(
    std::vector<FreeRect>& free_rects,
    int px, int py, int pw, int ph
) {
    int px2 = px + pw;
    int py2 = py + ph;
    std::vector<FreeRect> next;
    next.reserve(free_rects.size() + 8);

    for (const auto& f : free_rects) {
        int fx2 = f.x + f.w;
        int fy2 = f.y + f.h;
        if (px >= fx2 || px2 <= f.x || py >= fy2 || py2 <= f.y) {
            next.push_back(f);
            continue;
        }
        if (px > f.x) next.push_back(FreeRect{f.x, f.y, px - f.x, f.h});
        if (px2 < fx2) next.push_back(FreeRect{px2, f.y, fx2 - px2, f.h});
        if (py > f.y) next.push_back(FreeRect{f.x, f.y, f.w, py - f.y});
        if (py2 < fy2) next.push_back(FreeRect{f.x, py2, f.w, fy2 - py2});
    }

    // Prune any free rect strictly contained inside another
    size_t m = next.size();
    std::vector<uint8_t> dead(m, 0);
    for (size_t i = 0; i < m; ++i) {
        if (dead[i]) continue;
        const auto& a = next[i];
        int ax2 = a.x + a.w, ay2 = a.y + a.h;
        for (size_t j = i + 1; j < m; ++j) {
            if (dead[j]) continue;
            const auto& b = next[j];
            int bx2 = b.x + b.w, by2 = b.y + b.h;
            if (a.x >= b.x && a.y >= b.y && ax2 <= bx2 && ay2 <= by2) {
                dead[i] = 1;
                break;
            }
            if (b.x >= a.x && b.y >= a.y && bx2 <= ax2 && by2 <= ay2) {
                dead[j] = 1;
            }
        }
    }
    free_rects.clear();
    for (size_t i = 0; i < m; ++i) {
        if (!dead[i]) free_rects.push_back(next[i]);
    }
}

// Simultaneous Multi-Bin / Single-Strip Exact MaxRects Capped Feasibility Engine:
//   - For 2D-SPP: B_cap = 1, H_cap = best_H - 1
//   - For 2D-BPP: B_cap = best_B - 1, H_cap = inst.H
//   score_rule: 0 = BSSF (Best Short Side Fit) + BL tiebreak
//               1 = BAF  (Best Area Fit) + BSSF tiebreak
//               2 = Contact-Wall-Priority + BSSF
//               3 = Bottom-Left-First (min y, min x) + BSSF
CappedOut decode_maxrects_capped(
    const Instance& inst,
    const std::vector<int>& order,
    int B_cap,
    int H_cap,
    int score_rule,
    int64_t cutoff_overflow = std::numeric_limits<int64_t>::max()
) {
    int N = static_cast<int>(inst.items.size());
    CappedOut out;
    out.pls.resize(N);
    out.bin_area.assign(B_cap, 0);

    std::vector<std::vector<FreeRect>> bins(B_cap);
    for (int b = 0; b < B_cap; ++b) {
        bins[b].reserve(64);
        bins[b].push_back(FreeRect{0, 0, inst.W, H_cap});
    }

    int active_bins = 1; // Open bins incrementally (symmetry breaking for BPP!)
    for (int idx = 0; idx < N; ++idx) {
        const Item& it = inst.items[order[idx]];
        int best_b = -1;
        int best_x = 0, best_y = 0;
        int64_t best_sc1 = std::numeric_limits<int64_t>::max();
        int64_t best_sc2 = std::numeric_limits<int64_t>::max();

        int search_limit = std::min(B_cap, active_bins + 1);
        for (int b = 0; b < search_limit; ++b) {
            bool is_fresh = (b == active_bins);
            for (const auto& f : bins[b]) {
                if (it.w > f.w || it.h > f.h) continue;
                int rem_w = f.w - it.w;
                int rem_h = f.h - it.h;
                int short_s = std::min(rem_w, rem_h);
                int long_s = std::max(rem_w, rem_h);
                int64_t sc1 = 0, sc2 = 0;

                if (score_rule == 0) {
                    // BSSF (with slight penalty for opening a brand new empty bin)
                    sc1 = static_cast<int64_t>(short_s) * 100000LL + static_cast<int64_t>(long_s)
                        + (is_fresh ? 500000000LL : 0LL);
                    sc2 = static_cast<int64_t>(f.y) * 100000LL + f.x;
                } else if (score_rule == 1) {
                    // BAF (Best Area Fit)
                    int64_t waste_a = static_cast<int64_t>(f.w) * f.h - it.area;
                    sc1 = waste_a + (is_fresh ? 50000000000LL : 0LL);
                    sc2 = static_cast<int64_t>(short_s) * 100000LL + f.y;
                } else if (score_rule == 2) {
                    // Contact-Perimeter / Exact-Fit Priority (negated to minimize)
                    int touch = 0;
                    if (f.x == 0 || f.x + it.w == inst.W) touch += it.h;
                    if (f.y == 0 || f.y + it.h == H_cap) touch += it.w;
                    if (rem_w == 0) touch += it.h * 3;
                    if (rem_h == 0) touch += it.w * 3;
                    sc1 = -static_cast<int64_t>(touch) * 10000LL + short_s
                        + (is_fresh ? 500000000LL : 0LL);
                    sc2 = static_cast<int64_t>(f.y) * 100000LL + f.x;
                } else {
                    // Bottom-Left (min y, min x) with exact-fit bonus
                    sc1 = static_cast<int64_t>(f.y) * 100000LL + f.x
                        - ((rem_w == 0 ? 50000LL : 0LL) + (rem_h == 0 ? 50000LL : 0LL))
                        + (is_fresh ? 5000000000LL : 0LL);
                    sc2 = short_s;
                }

                if (sc1 < best_sc1 || (sc1 == best_sc1 && sc2 < best_sc2)) {
                    best_sc1 = sc1;
                    best_sc2 = sc2;
                    best_b = b;
                    // Flush against right wall if free rect touches right boundary and left wall doesn't
                    bool flush_r = (f.x > 0 && f.x + f.w == inst.W && rem_w > 0 && score_rule == 2);
                    best_x = flush_r ? (f.x + f.w - it.w) : f.x;
                    best_y = f.y;
                }
            }
            // If we found an exact-fit inside an already open bin, stop early for speed
            if (best_b != -1 && !is_fresh && best_sc1 <= 0 && score_rule == 0) break;
        }

        if (best_b != -1) {
            if (best_b >= active_bins) active_bins = best_b + 1;
            maxrects_place_and_split(bins[best_b], best_x, best_y, it.w, it.h);
            out.pls[it.id] = Placement{it.id, best_b, best_x, best_y, it.w, it.h};
            out.bin_area[best_b] += it.area;
        } else {
            out.overflow_ids.push_back(it.id);
            out.overflow_area += it.area;
            ++out.overflow_cnt;
            if (out.overflow_area > cutoff_overflow) {
                out.feasible = false;
                return out;
            }
        }
    }

    out.feasible = (out.overflow_cnt == 0);
    return out;
}

// Ceiling-Bounded Skyline-Niche Feasibility Engine for 2D-SPP (fast O(N*win) for ALL N up to 3,152!)
CappedOut decode_spp_capped_skyline(
    const Instance& inst,
    const std::vector<int>& order,
    int H_cap,
    int fit_window,
    int fit_rule,
    int64_t cutoff_overflow = std::numeric_limits<int64_t>::max()
) {
    int N = static_cast<int>(inst.items.size());
    CappedOut out;
    out.pls.resize(N);
    out.bin_area.assign(1, 0);

    std::vector<SkySeg> sky = {{0, 0, inst.W}};
    sky.reserve(N + 8);
    std::vector<uint8_t> used(N, 0);
    int rem = N;
    int first_unplaced = 0;

    while (rem > 0) {
        while (first_unplaced < N && used[first_unplaced]) ++first_unplaced;
        int low_i = 0;
        for (int i = 1; i < static_cast<int>(sky.size()); ++i) {
            if (sky[i].y < sky[low_i].y) low_i = i;
        }
        int sy = sky[low_i].y;
        if (sy >= H_cap) break;
        int sw = sky[low_i].w;
        int avail_h = H_cap - sy;
        int left_h = (low_i == 0) ? H_cap : sky[low_i - 1].y;
        int right_h = (low_i + 1 == static_cast<int>(sky.size())) ? H_cap : sky[low_i + 1].y;
        int wall_l = left_h - sy;
        int wall_r = right_h - sy;

        int best_pos = -1;
        int64_t best_fit = -1;
        bool best_right = (wall_r > wall_l);
        int seen_unplaced = 0;

        for (int pos = first_unplaced; pos < N; ++pos) {
            if (used[pos]) continue;
            const Item& it = inst.items[order[pos]];
            ++seen_unplaced;
            if (it.w <= sw && it.h <= avail_h) {
                int exact_w = (it.w == sw) ? 1 : 0;
                int exact_top = (it.h == avail_h) ? 1 : 0;
                int match_l = (it.h == wall_l) ? 1 : 0;
                int match_r = (it.h == wall_r) ? 1 : 0;
                bool align_r = (wall_r > wall_l);
                if (match_l && !match_r) align_r = false;
                else if (match_r && !match_l) align_r = true;

                int64_t fscore = 0;
                if (fit_rule == 3) {
                    best_pos = pos;
                    best_right = align_r;
                    best_fit = 1;
                    break;
                } else if (fit_rule == 0) {
                    int tier = 1;
                    if (exact_w && exact_top) tier = 8;
                    else if (exact_w && match_l && match_r) tier = 7;
                    else if (exact_w && (match_l || match_r)) tier = 6;
                    else if (exact_w) tier = 5;
                    else if (exact_top && (match_l || match_r)) tier = 4;
                    else if (exact_top || match_l || match_r) tier = 3;
                    int wall_c = align_r ? std::min(it.h, wall_r) : std::min(it.h, wall_l);
                    fscore = static_cast<int64_t>(tier) * 100000000LL
                           + static_cast<int64_t>(it.w + wall_c) * 10000LL
                           + static_cast<int64_t>(it.area) * 10LL
                           - static_cast<int64_t>(seen_unplaced);
                } else if (fit_rule == 1) {
                    int tier = (exact_w ? 3 : 0) + (exact_top ? 2 : 0) + ((match_l || match_r) ? 1 : 0);
                    fscore = static_cast<int64_t>(tier) * 100000000LL
                           + static_cast<int64_t>(it.h) * 100000LL + static_cast<int64_t>(it.w) * 100LL
                           - static_cast<int64_t>(seen_unplaced);
                } else {
                    int tier = (exact_w ? 3 : 0) + (exact_top ? 2 : 0) + ((match_l || match_r) ? 1 : 0);
                    fscore = static_cast<int64_t>(tier) * 100000000LL
                           + static_cast<int64_t>(it.w) * 100000LL + static_cast<int64_t>(it.h) * 100LL
                           - static_cast<int64_t>(seen_unplaced);
                }
                if (fscore > best_fit) {
                    best_fit = fscore;
                    best_pos = pos;
                    best_right = align_r;
                }
            }
            if (seen_unplaced >= fit_window && best_pos != -1) break;
            if (seen_unplaced >= fit_window * 4 && fit_rule != 3) break;
        }

        if (best_pos == -1) {
            for (int pos = first_unplaced; pos < N; ++pos) {
                if (used[pos]) continue;
                const Item& it = inst.items[order[pos]];
                if (it.w <= sw && it.h <= avail_h) {
                    best_pos = pos;
                    best_right = (wall_r > wall_l);
                    break;
                }
            }
        }

        if (best_pos != -1) {
            const Item& it = inst.items[order[best_pos]];
            int px = 0, py = 0;
            place_on_segment(sky, low_i, it.w, it.h, best_right, px, py);
            out.pls[it.id] = Placement{it.id, 0, px, py, it.w, it.h};
            used[best_pos] = 1;
            --rem;
            out.bin_area[0] += it.area;
        } else {
            if (sky.size() == 1) break;
            int raise_to = std::min(left_h, right_h);
            sky[low_i].y = (raise_to <= sy || raise_to >= H_cap) ? H_cap : raise_to;
            merge_skyline(sky);
        }
    }

    for (int pos = first_unplaced; pos < N; ++pos) {
        if (!used[pos]) {
            int id = order[pos];
            out.overflow_ids.push_back(id);
            out.overflow_area += inst.items[id].area;
            ++out.overflow_cnt;
            if (out.overflow_area > cutoff_overflow) {
                out.feasible = false;
                return out;
            }
        }
    }
    out.feasible = (out.overflow_cnt == 0);
    return out;
}

// Localized k-Bin MaxRects Ejection-Repack Operator for 2D-BPP:
// Freezes (B_cap - k) bins and repacks ONLY the items in k selected bins + all overflow items
// across k empty bins using fast multi-rule MaxRects! Strictly preserves zero-overlap invariant.
bool bpp_kbin_ejection_repack(
    const Instance& inst,
    CappedOut& state,
    int B_cap,
    XorShift64& rng,
    int64_t& eval_counter
) {
    if (state.overflow_ids.empty() || B_cap < 2) return false;
    int k = std::min(B_cap, (rng.uniform01() < 0.55) ? 2 : 3);

    // Pick k distinct bins: include least-filled bin with 70% probability, rest random
    std::vector<int> chosen_bins;
    std::vector<uint8_t> bin_sel(B_cap, 0);
    if (rng.uniform01() < 0.70) {
        int min_b = 0;
        for (int b = 1; b < B_cap; ++b) {
            if (state.bin_area[b] < state.bin_area[min_b]) min_b = b;
        }
        chosen_bins.push_back(min_b);
        bin_sel[min_b] = 1;
    }
    while (static_cast<int>(chosen_bins.size()) < k) {
        int b = rng.next_int(B_cap);
        if (!bin_sel[b]) {
            bin_sel[b] = 1;
            chosen_bins.push_back(b);
        }
    }

    // Collect items currently placed in chosen_bins + all current overflow items
    std::vector<uint8_t> is_ov(inst.items.size(), 0);
    for (int id : state.overflow_ids) is_ov[id] = 1;

    std::vector<int> sub_items = state.overflow_ids;
    for (const auto& p : state.pls) {
        if (!is_ov[p.id] && p.w > 0 && p.bin >= 0 && p.bin < B_cap && bin_sel[p.bin]) {
            sub_items.push_back(p.id);
        }
    }
    if (sub_items.size() < 2) return false;

    int64_t best_ov_area = state.overflow_area;
    int best_ov_cnt = state.overflow_cnt;
    bool improved = false;
    std::vector<Placement> best_sub_pls;
    std::vector<int> best_sub_ov;
    std::vector<int64_t> best_sub_barea(k, 0);

    // Try 8 fast randomized / sorted orders x MaxRects rules inside these k bins
    for (int trial = 0; trial < 8; ++trial) {
        ++eval_counter;
        std::vector<int> ord = sub_items;
        if (trial == 0) {
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return inst.items[a].area > inst.items[b].area;
            });
        } else if (trial == 1) {
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return std::max(inst.items[a].w, inst.items[a].h) > std::max(inst.items[b].w, inst.items[b].h);
            });
        } else {
            for (int i = static_cast<int>(ord.size()) - 1; i > 0; --i) {
                std::swap(ord[i], ord[rng.next_int(i + 1)]);
            }
        }
        int rule = trial % 4;
        std::vector<std::vector<FreeRect>> bins(k);
        for (int b = 0; b < k; ++b) {
            bins[b].reserve(32);
            bins[b].push_back(FreeRect{0, 0, inst.W, inst.H});
        }
        std::vector<Placement> cur_pls;
        cur_pls.reserve(ord.size());
        std::vector<int> cur_ov;
        std::vector<int64_t> cur_barea(k, 0);
        int64_t cur_ov_area = 0;

        for (int id : ord) {
            const Item& it = inst.items[id];
            int best_b = -1, best_x = 0, best_y = 0;
            int64_t best_sc1 = std::numeric_limits<int64_t>::max();
            int64_t best_sc2 = std::numeric_limits<int64_t>::max();
            for (int b = 0; b < k; ++b) {
                for (const auto& f : bins[b]) {
                    if (it.w > f.w || it.h > f.h) continue;
                    int rw = f.w - it.w, rh = f.h - it.h;
                    int ss = std::min(rw, rh), ls = std::max(rw, rh);
                    int64_t sc1 = (rule == 0) ? (100000LL * ss + ls)
                                : (rule == 1) ? (1LL * f.w * f.h - it.area)
                                : (rule == 2) ? (-10000LL * ((rw == 0 ? it.h * 3 : 0) + (rh == 0 ? it.w * 3 : 0)) + ss)
                                : (100000LL * f.y + f.x);
                    int64_t sc2 = 100000LL * f.y + f.x;
                    if (sc1 < best_sc1 || (sc1 == best_sc1 && sc2 < best_sc2)) {
                        best_sc1 = sc1; best_sc2 = sc2; best_b = b; best_x = f.x; best_y = f.y;
                    }
                }
            }
            if (best_b != -1) {
                maxrects_place_and_split(bins[best_b], best_x, best_y, it.w, it.h);
                cur_pls.push_back(Placement{it.id, chosen_bins[best_b], best_x, best_y, it.w, it.h});
                cur_barea[best_b] += it.area;
            } else {
                cur_ov.push_back(id);
                cur_ov_area += it.area;
                if (cur_ov_area > best_ov_area) break;
            }
        }

        if (cur_ov_area < best_ov_area ||
            (cur_ov_area == best_ov_area && static_cast<int>(cur_ov.size()) < best_ov_cnt)) {
            best_ov_area = cur_ov_area;
            best_ov_cnt = static_cast<int>(cur_ov.size());
            best_sub_pls = std::move(cur_pls);
            best_sub_ov = std::move(cur_ov);
            best_sub_barea = std::move(cur_barea);
            improved = true;
            if (best_ov_cnt == 0) break;
        }
    }

    if (improved) {
        // Clear old placements for sub_items and apply improved k-bin packing
        for (int id : sub_items) {
            state.pls[id] = Placement{id, -1, 0, 0, 0, 0};
        }
        for (const auto& p : best_sub_pls) {
            state.pls[p.id] = p;
        }
        for (int j = 0; j < k; ++j) {
            state.bin_area[chosen_bins[j]] = best_sub_barea[j];
        }
        state.overflow_ids = std::move(best_sub_ov);
        state.overflow_area = best_ov_area;
        state.overflow_cnt = best_ov_cnt;
        state.feasible = (state.overflow_cnt == 0);
    }
    return improved;
}

// Critical-Overflow Ruin-and-Recreate Operator:
// Promotes the exact items that failed to pack below H_cap / B_cap (plus optional
// least-filled bin items on BPP) into early priority slots with controlled diversification!
void critical_overflow_ruin(
    const Instance& inst,
    const CappedOut& cur_cap,
    std::vector<int>& order,
    XorShift64& rng
) {
    int N = static_cast<int>(order.size());
    if (N < 4 || cur_cap.overflow_ids.empty()) return;

    std::vector<uint8_t> promoted(N, 0);
    std::vector<int> crit = cur_cap.overflow_ids;
    for (int id : crit) promoted[id] = 1;

    // On 2D-BPP (or occasionally SPP), also ruin 1..3 items from the least-filled bin or random early positions
    if (inst.is_bpp && !cur_cap.bin_area.empty() && rng.uniform01() < 0.45) {
        int min_b = 0;
        for (int b = 1; b < static_cast<int>(cur_cap.bin_area.size()); ++b) {
            if (cur_cap.bin_area[b] < cur_cap.bin_area[min_b]) min_b = b;
        }
        for (const auto& p : cur_cap.pls) {
            if (!promoted[p.id] && p.w > 0 && p.bin == min_b && rng.uniform01() < 0.5) {
                promoted[p.id] = 1;
                crit.push_back(p.id);
            }
        }
    } else if (rng.uniform01() < 0.35) {
        int extra = 1 + rng.next_int(std::max(1, std::min(4, N / 12)));
        for (int k = 0; k < extra; ++k) {
            int id = order[rng.next_int(N)];
            if (!promoted[id]) {
                promoted[id] = 1;
                crit.push_back(id);
            }
        }
    }

    // Order promoted items by decreasing area or random shuffle
    if (rng.uniform01() < 0.60) {
        std::sort(crit.begin(), crit.end(), [&](int a, int b) {
            return inst.items[a].area > inst.items[b].area;
        });
    } else {
        for (int i = static_cast<int>(crit.size()) - 1; i > 0; --i) {
            std::swap(crit[i], crit[rng.next_int(i + 1)]);
        }
    }

    std::vector<int> rest;
    rest.reserve(N);
    for (int id : order) {
        if (!promoted[id]) rest.push_back(id);
    }
    int max_ins = std::max(1, std::min(static_cast<int>(rest.size()), std::max(2, N / 5)));
    int ins_pos = (rng.uniform01() < 0.55) ? 0 : rng.next_int(max_ins);
    order.clear();
    order.insert(order.end(), rest.begin(), rest.begin() + ins_pos);
    order.insert(order.end(), crit.begin(), crit.end());
    order.insert(order.end(), rest.begin() + ins_pos, rest.end());
}

// Critical-Ceiling (2D-SPP) / Least-Filled Tail-Bin (2D-BPP) Ruin-and-Recreate Operator
void critical_ceiling_ruin(
    const Instance& inst,
    const DecodeOut& cur_dec,
    std::vector<int>& order,
    XorShift64& rng
) {
    int N = static_cast<int>(order.size());
    if (N < 4) return;
    std::vector<uint8_t> critical(N, 0);
    std::vector<int> crit_items;

    if (!inst.is_bpp) {
        int H = cur_dec.obj;
        int band = std::max(1, (H - inst.area_lb) + H / 16);
        // Find all items near/touching the ceiling H
        for (const auto& p : cur_dec.pls) {
            if (p.y + p.h >= H - band) {
                critical[p.id] = 1;
                crit_items.push_back(p.id);
            }
        }
        // Also pull in 1-3 items directly beneath a random critical ceiling item (vertical support corridor)
        if (!crit_items.empty()) {
            int pivot_id = crit_items[rng.next_int(static_cast<int>(crit_items.size()))];
            const auto& piv = cur_dec.pls[pivot_id];
            for (const auto& p : cur_dec.pls) {
                if (critical[p.id]) continue;
                if (p.x < piv.x + piv.w && piv.x < p.x + p.w && p.y + p.h <= piv.y && p.y + p.h >= piv.y - piv.h * 2) {
                    if (rng.uniform01() < 0.6) {
                        critical[p.id] = 1;
                        crit_items.push_back(p.id);
                    }
                }
            }
        }
    } else {
        // 2D-BPP: Identify the least-filled bin and promote its items + 1-2 items from a neighbor bin!
        int B = cur_dec.obj;
        std::vector<int64_t> bin_area(B, 0);
        for (const auto& p : cur_dec.pls) {
            if (p.bin >= 0 && p.bin < B) bin_area[p.bin] += static_cast<int64_t>(p.w) * p.h;
        }
        int min_b = 0;
        for (int b = 1; b < B; ++b) {
            if (bin_area[b] < bin_area[min_b]) min_b = b;
        }
        for (const auto& p : cur_dec.pls) {
            if (p.bin == min_b) {
                critical[p.id] = 1;
                crit_items.push_back(p.id);
            }
        }
    }

    if (crit_items.empty()) return;
    // Shuffle critical items (or sort by decreasing area) and promote them to front / early slots!
    if (rng.uniform01() < 0.5) {
        std::sort(crit_items.begin(), crit_items.end(), [&](int a, int b) {
            return inst.items[a].area > inst.items[b].area;
        });
    } else {
        for (int i = static_cast<int>(crit_items.size()) - 1; i > 0; --i) {
            std::swap(crit_items[i], crit_items[rng.next_int(i + 1)]);
        }
    }

    std::vector<int> rest;
    rest.reserve(N);
    for (int id : order) {
        if (!critical[id]) rest.push_back(id);
    }

    // Insert critical corridor at a random early prefix position [0..min(N/4, rest.size())]
    int ins_pos = (rest.empty()) ? 0 : rng.next_int(std::max(1, std::min(static_cast<int>(rest.size()), N / 4)));
    order.clear();
    order.insert(order.end(), rest.begin(), rest.begin() + ins_pos);
    order.insert(order.end(), crit_items.begin(), crit_items.end());
    order.insert(order.end(), rest.begin() + ins_pos, rest.end());
}

} // namespace bwpack2d

int main(int argc, char** argv) {
    using namespace bwpack2d;

    std::string bins_csv, items_csv, out_cert;
    std::string ptype = "2D-SPP";
    std::string mode = "bw_2dpack_prism";
    double time_limit = 1.0;
    int threads = 1;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bins" && i + 1 < argc) bins_csv = argv[++i];
        else if (a == "--items" && i + 1 < argc) items_csv = argv[++i];
        else if (a == "--type" && i + 1 < argc) ptype = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-cert" && i + 1 < argc) out_cert = argv[++i];
    }

    if (bins_csv.empty() || items_csv.empty()) {
        std::cerr << "Usage: bw_2dpack_prism --bins <bins.csv> --items <items.csv> --type <2D-SPP|2D-BPP> "
                  << "--mode <blf_height|skyline_greedy|ils_noruin|bw_2dpack_prism> --time <sec> --threads <t>\n";
        return 1;
    }

    Instance inst;
    if (!inst.load_csv(bins_csv, items_csv, ptype == "2D-BPP")) {
        std::cerr << "Failed to load CSV instance: " << bins_csv << " / " << items_csv << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    auto seed_orders = build_seed_orders(inst);
    int N = static_cast<int>(inst.items.size());

    DecodeOut global_best;
    global_best.obj = std::numeric_limits<int>::max();
    global_best.tie_score = std::numeric_limits<int64_t>::max();
    std::atomic<int> global_best_obj{std::numeric_limits<int>::max()};
    std::atomic<bool> hit_lb{false};
    int64_t total_evals = 0;
    int64_t total_ruins = 0;

    int n_threads = std::max(1, threads);
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        XorShift64 rng(seed ^ (0x517cc1b727220a95ULL * static_cast<uint64_t>(tid + 1)));
        int64_t my_evals = 0, my_ruins = 0;

        DecodeOut loc_best;
        loc_best.obj = std::numeric_limits<int>::max();
        loc_best.tie_score = std::numeric_limits<int64_t>::max();
        std::vector<int> best_order = seed_orders[tid % seed_orders.size()];
        int best_win = 16;
        int best_rule = 0;

        auto consider = [&](const DecodeOut& cand, const std::vector<int>& ord, int win, int rule) {
            ++my_evals;
            if (cand.obj < loc_best.obj || (cand.obj == loc_best.obj && cand.tie_score < loc_best.tie_score)) {
                loc_best = cand;
                best_order = ord;
                best_win = win;
                best_rule = rule;
                if (cand.obj <= global_best_obj.load(std::memory_order_relaxed)) {
                    #pragma omp critical(pack2d_best)
                    {
                        if (cand.obj < global_best.obj ||
                            (cand.obj == global_best.obj && cand.tie_score < global_best.tie_score)) {
                            global_best = cand;
                            global_best_obj.store(cand.obj, std::memory_order_relaxed);
                            if (cand.obj <= inst.area_lb) hit_lb.store(true, std::memory_order_relaxed);
                        }
                    }
                }
            }
        };

        if (mode == "blf_height") {
            // Equal-time BLF: evaluate deterministic sort orders, then randomized perturbations
            for (size_t s = 0; s < seed_orders.size() && !hit_lb.load(std::memory_order_relaxed); ++s) {
                if (static_cast<int>(s) % n_threads != tid) continue;
                auto d = decode_blf(inst, seed_orders[s]);
                consider(d, seed_orders[s], 1, 3);
                if (std::chrono::steady_clock::now() >= deadline) break;
            }
            while (!hit_lb.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                auto ord = seed_orders[rng.next_int(static_cast<int>(seed_orders.size()))];
                // Random local key noise
                int swaps = std::max(2, N / 4);
                for (int k = 0; k < swaps; ++k) {
                    int a = rng.next_int(N), b = rng.next_int(N);
                    std::swap(ord[a], ord[b]);
                }
                auto d = decode_blf(inst, ord);
                consider(d, ord, 1, 3);
            }
        } else if (mode == "skyline_greedy") {
            // Equal-time Skyline-Greedy: evaluate deterministic sort orders x fitness rules, then random restarts (NO ILS/ruin)
            for (size_t s = 0; s < seed_orders.size() && !hit_lb.load(std::memory_order_relaxed); ++s) {
                if (static_cast<int>(s) % n_threads != tid) continue;
                for (int rule = 0; rule < 3; ++rule) {
                    auto d = decode_skyline_niche(inst, seed_orders[s], std::min(N, 24), rule, global_best_obj.load(std::memory_order_relaxed));
                    consider(d, seed_orders[s], std::min(N, 24), rule);
                    if (hit_lb.load(std::memory_order_relaxed) || std::chrono::steady_clock::now() >= deadline) break;
                }
            }
            while (!hit_lb.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                auto ord = seed_orders[rng.next_int(static_cast<int>(seed_orders.size()))];
                int swaps = std::max(3, N / 3);
                for (int k = 0; k < swaps; ++k) {
                    std::swap(ord[rng.next_int(N)], ord[rng.next_int(N)]);
                }
                int rule = rng.next_int(3);
                int win = (rng.uniform01() < 0.5) ? std::min(N, 12) : std::min(N, 32);
                auto d = decode_skyline_niche(inst, ord, win, rule, global_best_obj.load(std::memory_order_relaxed));
                consider(d, ord, win, rule);
            }
        } else if (mode == "ils_noruin") {
            // Pure Skyline-Niche Iterated Local Search (swap + block-insert + adaptive window/rule, NO capped MaxRects/Overflow-Ruin!)
            const int init_wins[3] = {1, 8, 24};
            for (size_t s = 0; s < seed_orders.size() && !hit_lb.load(std::memory_order_relaxed); ++s) {
                if (static_cast<int>(s) % n_threads != tid) continue;
                for (int rule = 0; rule < 4; ++rule) {
                    int w_try = (rule == 3) ? 1 : std::min(N, init_wins[rule % 3]);
                    auto d = decode_skyline_niche(inst, seed_orders[s], w_try, rule, global_best_obj.load(std::memory_order_relaxed));
                    consider(d, seed_orders[s], w_try, rule);
                    if (hit_lb.load(std::memory_order_relaxed) || std::chrono::steady_clock::now() >= deadline) break;
                }
            }
            if (loc_best.obj == std::numeric_limits<int>::max()) {
                auto d = decode_skyline_niche(inst, best_order, std::min(N, 12), 0);
                consider(d, best_order, std::min(N, 12), 0);
            }

            std::vector<int> cur_order = best_order;
            DecodeOut cur_dec = loc_best;
            int cur_win = best_win;
            int cur_rule = best_rule;
            int no_imp = 0;

            while (!hit_lb.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                std::vector<int> cand_ord = cur_order;
                int cand_win = cur_win;
                int cand_rule = cur_rule;

                double mv = rng.uniform01();
                if (mv < 0.56) {
                    int cnt = (rng.uniform01() < 0.72) ? 1 : 2;
                    for (int k = 0; k < cnt && N >= 2; ++k) {
                        int a = rng.next_int(N);
                        int b = rng.next_int(N - 1);
                        if (b >= a) ++b;
                        std::swap(cand_ord[a], cand_ord[b]);
                    }
                } else if (mv < 0.84) {
                    int blen = 1 + rng.next_int(std::max(1, std::min(6, N / 4)));
                    int src = rng.next_int(N - blen + 1);
                    std::vector<int> blk(cand_ord.begin() + src, cand_ord.begin() + src + blen);
                    cand_ord.erase(cand_ord.begin() + src, cand_ord.begin() + src + blen);
                    int dst = rng.next_int(static_cast<int>(cand_ord.size()) + 1);
                    cand_ord.insert(cand_ord.begin() + dst, blk.begin(), blk.end());
                } else {
                    const int wpool[5] = {1, 4, 8, 16, 32};
                    cand_win = std::min(N, wpool[rng.next_int(5)]);
                    cand_rule = rng.next_int(4);
                    if (N >= 2) {
                        int a = rng.next_int(N), b = rng.next_int(N);
                        std::swap(cand_ord[a], cand_ord[b]);
                    }
                }

                int cut = global_best_obj.load(std::memory_order_relaxed);
                auto d = decode_skyline_niche(inst, cand_ord, cand_win, cand_rule, cut);
                consider(d, cand_ord, cand_win, cand_rule);

                if (d.obj < cur_dec.obj || (d.obj == cur_dec.obj && d.tie_score <= cur_dec.tie_score)) {
                    bool strict_imp = (d.obj < cur_dec.obj || d.tie_score < cur_dec.tie_score);
                    cur_dec = std::move(d);
                    cur_order = std::move(cand_ord);
                    cur_win = cand_win;
                    cur_rule = cand_rule;
                    if (strict_imp) no_imp = 0;
                    else ++no_imp;
                } else {
                    ++no_imp;
                    if (no_imp >= 40) {
                        if (rng.uniform01() < 0.55) {
                            cur_order = best_order;
                            cur_dec = loc_best;
                            cur_win = best_win;
                            cur_rule = best_rule;
                        } else {
                            cur_order = seed_orders[rng.next_int(static_cast<int>(seed_orders.size()))];
                            int kicks = std::max(2, N / 6);
                            for (int k = 0; k < kicks; ++k) {
                                std::swap(cur_order[rng.next_int(N)], cur_order[rng.next_int(N)]);
                            }
                            cur_win = std::min(N, (rng.uniform01() < 0.5) ? 8 : 16);
                            cur_rule = rng.next_int(3);
                            cur_dec = decode_skyline_niche(inst, cur_order, cur_win, cur_rule);
                            consider(cur_dec, cur_order, cur_win, cur_rule);
                        }
                        no_imp = 0;
                    }
                }
            }
        } else {
            // ================================================================
            // FULL BW-2DPACK-PRISM ENGINE:
            //   Stage 1: Fast multi-rule Skyline-Niche warm-start to establish
            //            strong self-incumbent upper bound U = global_best_obj.
            //   Stage 2: Self-Incumbent Capped Overflow-Energy Descent targeting
            //            cap = U - 1 via Dual Engine:
            //              * Simultaneous Multi-Bin / Strip Exact MaxRects (N<=350 or BPP)
            //              * Ceiling-Bounded Skyline-Niche (2D-SPP all N up to 3,152)
            //            Guided by Critical-Overflow Ruin-and-Recreate + Targeted
            //            Overflow-Swap + Block-Insert + Multi-Island OpenMP Descent!
            // ================================================================
            const int init_wins[3] = {1, 8, 24};
            for (size_t s = 0; s < seed_orders.size() && !hit_lb.load(std::memory_order_relaxed); ++s) {
                if (static_cast<int>(s) % n_threads != tid) continue;
                for (int rule = 0; rule < 4; ++rule) {
                    int w_try = (rule == 3) ? 1 : std::min(N, init_wins[rule % 3]);
                    auto d = decode_skyline_niche(inst, seed_orders[s], w_try, rule, global_best_obj.load(std::memory_order_relaxed));
                    consider(d, seed_orders[s], w_try, rule);
                    if (hit_lb.load(std::memory_order_relaxed) || std::chrono::steady_clock::now() >= deadline) break;
                }
            }
            if (loc_best.obj == std::numeric_limits<int>::max()) {
                auto d = decode_skyline_niche(inst, best_order, std::min(N, 12), 0);
                consider(d, best_order, std::min(N, 12), 0);
            }

            // Stage 2: Smooth Capped Overflow-Energy Descent targeting cur_cap = global_best_obj - 1
            // For 2D-SPP: keep MaxRects focused on N <= 85 (avoids O(N*R^2) slowdown on N=100..3152),
            // and pair Capped Overflow-Energy Descent with Critical-Ceiling Free-Skyline Descent:
            //   - Single-thread (n_threads==1): fast 0.35*T Critical-Ceiling Free-Skyline forge -> 0.65*T Capped Overflow Descent
            //   - Multi-thread (n_threads>=2): odd threads run Critical-Ceiling Free-Skyline; even threads run Capped Overflow Descent
            bool can_maxrects = (inst.is_bpp || N <= 85);
            bool free_skyline_island = (!inst.is_bpp && n_threads >= 2 && (tid % 2 == 1));
            auto phase1_deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(time_limit * 0.35));

            if (!inst.is_bpp && (free_skyline_island || n_threads == 1)) {
                auto fs_end = free_skyline_island ? deadline : phase1_deadline;
                std::vector<int> fs_ord = best_order;
                DecodeOut fs_dec = loc_best;
                int fs_win = best_win;
                int fs_rule = best_rule;
                int fs_no_imp = 0;
                while (!hit_lb.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < fs_end) {
                    std::vector<int> cand_ord = fs_ord;
                    int cand_win = fs_win;
                    int cand_rule = fs_rule;
                    double mv = rng.uniform01();
                    if (mv < 0.16 || (fs_no_imp > 0 && fs_no_imp % 18 == 0)) {
                        critical_ceiling_ruin(inst, fs_dec, cand_ord, rng);
                        ++my_ruins;
                        if (rng.uniform01() < 0.35) {
                            const int wpool[5] = {1, 4, 8, 16, 32};
                            cand_win = std::min(N, wpool[rng.next_int(5)]);
                            cand_rule = rng.next_int(4);
                        }
                    } else if (mv < 0.56) {
                        int cnt = (rng.uniform01() < 0.72) ? 1 : 2;
                        for (int k = 0; k < cnt && N >= 2; ++k) {
                            int a = rng.next_int(N);
                            int b = rng.next_int(N - 1);
                            if (b >= a) ++b;
                            std::swap(cand_ord[a], cand_ord[b]);
                        }
                    } else if (mv < 0.84) {
                        int blen = 1 + rng.next_int(std::max(1, std::min(6, N / 4)));
                        int src = rng.next_int(N - blen + 1);
                        std::vector<int> blk(cand_ord.begin() + src, cand_ord.begin() + src + blen);
                        cand_ord.erase(cand_ord.begin() + src, cand_ord.begin() + src + blen);
                        int dst = rng.next_int(static_cast<int>(cand_ord.size()) + 1);
                        cand_ord.insert(cand_ord.begin() + dst, blk.begin(), blk.end());
                    } else {
                        const int wpool[5] = {1, 4, 8, 16, 32};
                        cand_win = std::min(N, wpool[rng.next_int(5)]);
                        cand_rule = rng.next_int(4);
                        if (N >= 2) std::swap(cand_ord[rng.next_int(N)], cand_ord[rng.next_int(N)]);
                    }
                    int cut = global_best_obj.load(std::memory_order_relaxed);
                    auto d = decode_skyline_niche(inst, cand_ord, cand_win, cand_rule, cut);
                    consider(d, cand_ord, cand_win, cand_rule);
                    if (d.obj < fs_dec.obj || (d.obj == fs_dec.obj && d.tie_score <= fs_dec.tie_score)) {
                        bool strict_imp = (d.obj < fs_dec.obj || d.tie_score < fs_dec.tie_score);
                        fs_dec = std::move(d);
                        fs_ord = std::move(cand_ord);
                        fs_win = cand_win;
                        fs_rule = cand_rule;
                        if (strict_imp) fs_no_imp = 0;
                        else ++fs_no_imp;
                    } else {
                        ++fs_no_imp;
                        if (fs_no_imp >= 40) {
                            if (rng.uniform01() < 0.55) {
                                fs_ord = best_order;
                                fs_dec = loc_best;
                                fs_win = best_win;
                                fs_rule = best_rule;
                            } else {
                                fs_ord = seed_orders[rng.next_int(static_cast<int>(seed_orders.size()))];
                                int kicks = std::max(2, N / 6);
                                for (int k = 0; k < kicks; ++k) std::swap(fs_ord[rng.next_int(N)], fs_ord[rng.next_int(N)]);
                                fs_win = std::min(N, (rng.uniform01() < 0.5) ? 8 : 16);
                                fs_rule = rng.next_int(3);
                                fs_dec = decode_skyline_niche(inst, fs_ord, fs_win, fs_rule);
                                consider(fs_dec, fs_ord, fs_win, fs_rule);
                            }
                            fs_no_imp = 0;
                        }
                    }
                }
            }
            auto eval_capped = [&](const std::vector<int>& ord, int cap, bool use_mr, int win, int rule, int64_t cut_ov) -> CappedOut {
                ++my_evals;
                if (use_mr && can_maxrects) {
                    if (inst.is_bpp) return decode_maxrects_capped(inst, ord, cap, inst.H, rule % 4, cut_ov);
                    else return decode_maxrects_capped(inst, ord, 1, cap, rule % 4, cut_ov);
                } else {
                    if (!inst.is_bpp) return decode_spp_capped_skyline(inst, ord, cap, win, rule % 4, cut_ov);
                    else return decode_maxrects_capped(inst, ord, cap, inst.H, rule % 4, cut_ov);
                }
            };

            auto commit_capped_feasible = [&](const CappedOut& co, int cap, const std::vector<int>& ord, int win, int rule) {
                DecodeOut d;
                d.pls = co.pls;
                if (!inst.is_bpp) {
                    int max_y = 0;
                    for (const auto& p : d.pls) max_y = std::max(max_y, p.y + p.h);
                    d.obj = max_y;
                    d.tie_score = static_cast<int64_t>(max_y) * (static_cast<int64_t>(inst.W) + 1);
                } else {
                    // Compact bin IDs in case fewer than cap bins were actually used
                    std::vector<int> used_bins;
                    for (const auto& p : d.pls) used_bins.push_back(p.bin);
                    std::sort(used_bins.begin(), used_bins.end());
                    used_bins.erase(std::unique(used_bins.begin(), used_bins.end()), used_bins.end());
                    std::vector<int> remap(cap + 2, 0);
                    for (size_t i = 0; i < used_bins.size(); ++i) remap[used_bins[i]] = static_cast<int>(i);
                    for (auto& p : d.pls) p.bin = remap[p.bin];
                    d.obj = static_cast<int>(used_bins.size());
                    d.tie_score = static_cast<int64_t>(d.obj) * (static_cast<int64_t>(inst.W) * inst.H + 1);
                }
                consider(d, ord, win, rule);
            };

            int cur_cap = global_best_obj.load(std::memory_order_relaxed) - 1;
            bool cur_use_mr = can_maxrects && (inst.is_bpp || (tid % 2 == 0));
            int cur_win = std::min(N, 12);
            int cur_rule = tid % 4;
            std::vector<int> cur_order = best_order;
            CappedOut cur_co;
            CappedOut best_co;
            std::vector<int> best_cap_order = best_order;
            int best_cap_win = cur_win;
            int best_cap_rule = cur_rule;
            bool best_cap_mr = cur_use_mr;

            auto init_for_cap = [&](int target_cap) {
                cur_cap = target_cap;
                best_co.overflow_area = std::numeric_limits<int64_t>::max();
                best_co.overflow_cnt = N + 1;
                if (cur_cap < inst.area_lb) return;

                // Evaluate seed orders across BOTH Skyline-Capped & MaxRects-Capped at target_cap
                for (size_t s = 0; s < seed_orders.size(); ++s) {
                    if (hit_lb.load(std::memory_order_relaxed) || std::chrono::steady_clock::now() >= deadline) break;
                    if (global_best_obj.load(std::memory_order_relaxed) - 1 < cur_cap) return;
                    for (int engine = 0; engine < (inst.is_bpp ? 1 : (can_maxrects ? 2 : 1)); ++engine) {
                        bool try_mr = inst.is_bpp ? true : (engine == 1);
                        for (int r = 0; r < 4; ++r) {
                            int w_try = std::min(N, (r == 3) ? 1 : 16);
                            auto co = eval_capped(seed_orders[s], cur_cap, try_mr, w_try, r, std::numeric_limits<int64_t>::max());
                            if (co.feasible) {
                                commit_capped_feasible(co, cur_cap, seed_orders[s], w_try, r);
                                return;
                            }
                            if (co.overflow_area < best_co.overflow_area ||
                                (co.overflow_area == best_co.overflow_area && co.overflow_cnt < best_co.overflow_cnt)) {
                                best_co = std::move(co);
                                best_cap_order = seed_orders[s];
                                best_cap_win = w_try;
                                best_cap_rule = r;
                                best_cap_mr = try_mr;
                            }
                            if (std::chrono::steady_clock::now() >= deadline) break;
                        }
                    }
                }
                cur_order = best_cap_order;
                cur_co = best_co;
                cur_win = best_cap_win;
                cur_rule = best_cap_rule;
                cur_use_mr = best_cap_mr;
            };

            if (!hit_lb.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                init_for_cap(global_best_obj.load(std::memory_order_relaxed) - 1);
            }

            int no_imp = 0;
            while (!hit_lb.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                int target_cap = global_best_obj.load(std::memory_order_relaxed) - 1;
                if (target_cap < inst.area_lb) break;
                if (target_cap < cur_cap) {
                    init_for_cap(target_cap);
                    no_imp = 0;
                    continue;
                }

                if (inst.is_bpp && !cur_co.overflow_ids.empty() && rng.uniform01() < 0.35) {
                    // Direct Localized k-Bin MaxRects Ejection-Repack on current state!
                    if (bpp_kbin_ejection_repack(inst, cur_co, cur_cap, rng, my_evals)) {
                        ++my_ruins;
                        if (cur_co.feasible) {
                            commit_capped_feasible(cur_co, cur_cap, cur_order, cur_win, cur_rule);
                            no_imp = 0;
                            continue;
                        }
                        if (cur_co.overflow_area < best_co.overflow_area ||
                            (cur_co.overflow_area == best_co.overflow_area && cur_co.overflow_cnt < best_co.overflow_cnt)) {
                            best_co = cur_co;
                            best_cap_order = cur_order;
                        }
                        no_imp = 0;
                        continue;
                    }
                }

                std::vector<int> cand_ord = cur_order;
                int cand_win = cur_win;
                int cand_rule = cur_rule;
                bool cand_mr = cur_use_mr;

                double mv = rng.uniform01();
                if (!cur_co.overflow_ids.empty() && (mv < 0.22 || (no_imp > 0 && no_imp % 18 == 0))) {
                    // Critical-Overflow Ruin-and-Recreate!
                    critical_overflow_ruin(inst, cur_co, cand_ord, rng);
                    ++my_ruins;
                    if (rng.uniform01() < 0.30) {
                        cand_rule = rng.next_int(4);
                        if (!inst.is_bpp && can_maxrects && rng.uniform01() < 0.40) cand_mr = !cand_mr;
                    }
                } else if (!cur_co.overflow_ids.empty() && mv < 0.55) {
                    // Targeted Overflow Promotion Swap: swap 1 overflow item with an earlier item!
                    int ov_id = cur_co.overflow_ids[rng.next_int(static_cast<int>(cur_co.overflow_ids.size()))];
                    int ov_pos = -1;
                    for (int i = 0; i < N; ++i) {
                        if (cand_ord[i] == ov_id) { ov_pos = i; break; }
                    }
                    if (ov_pos > 0) {
                        int dst = rng.next_int(ov_pos);
                        if (rng.uniform01() < 0.5) {
                            std::swap(cand_ord[ov_pos], cand_ord[dst]);
                        } else {
                            cand_ord.erase(cand_ord.begin() + ov_pos);
                            cand_ord.insert(cand_ord.begin() + dst, ov_id);
                        }
                    } else if (N >= 2) {
                        std::swap(cand_ord[rng.next_int(N)], cand_ord[rng.next_int(N)]);
                    }
                } else if (mv < 0.78) {
                    // Fine Priority Swap (1 or 2 swaps)
                    int cnt = (rng.uniform01() < 0.75) ? 1 : 2;
                    for (int k = 0; k < cnt && N >= 2; ++k) {
                        int a = rng.next_int(N);
                        int b = rng.next_int(N - 1);
                        if (b >= a) ++b;
                        std::swap(cand_ord[a], cand_ord[b]);
                    }
                } else if (mv < 0.92) {
                    // Contiguous Block-Insert
                    int blen = 1 + rng.next_int(std::max(1, std::min(6, N / 4)));
                    int src = rng.next_int(N - blen + 1);
                    std::vector<int> blk(cand_ord.begin() + src, cand_ord.begin() + src + blen);
                    cand_ord.erase(cand_ord.begin() + src, cand_ord.begin() + src + blen);
                    int dst = rng.next_int(static_cast<int>(cand_ord.size()) + 1);
                    cand_ord.insert(cand_ord.begin() + dst, blk.begin(), blk.end());
                } else {
                    // Adaptive Rule / Engine / Window Switch + single swap
                    const int wpool[5] = {1, 4, 8, 16, 32};
                    cand_win = std::min(N, wpool[rng.next_int(5)]);
                    cand_rule = rng.next_int(4);
                    if (!inst.is_bpp && can_maxrects) cand_mr = (rng.uniform01() < 0.55);
                    if (N >= 2) std::swap(cand_ord[rng.next_int(N)], cand_ord[rng.next_int(N)]);
                }

                // Allow small uphill tolerance (15% of current overflow_area) for Simulated Annealing-like escape
                int64_t slack = std::max<int64_t>(1, cur_co.overflow_area / 8);
                int64_t cut_ov = cur_co.overflow_area + slack;
                auto co = eval_capped(cand_ord, cur_cap, cand_mr, cand_win, cand_rule, cut_ov);

                if (co.feasible) {
                    commit_capped_feasible(co, cur_cap, cand_ord, cand_win, cand_rule);
                    no_imp = 0;
                    continue;
                }

                bool better_best = (co.overflow_area < best_co.overflow_area ||
                    (co.overflow_area == best_co.overflow_area && co.overflow_cnt < best_co.overflow_cnt));
                if (better_best) {
                    best_co = co;
                    best_cap_order = cand_ord;
                    best_cap_win = cand_win;
                    best_cap_rule = cand_rule;
                    best_cap_mr = cand_mr;
                }

                bool accept = (co.overflow_area < cur_co.overflow_area)
                           || (co.overflow_area == cur_co.overflow_area && co.overflow_cnt <= cur_co.overflow_cnt)
                           || (co.overflow_area <= cut_ov && rng.uniform01() < 0.08);

                if (accept) {
                    bool strict = (co.overflow_area < cur_co.overflow_area);
                    cur_co = std::move(co);
                    cur_order = std::move(cand_ord);
                    cur_win = cand_win;
                    cur_rule = cand_rule;
                    cur_use_mr = cand_mr;
                    if (strict) no_imp = 0;
                    else ++no_imp;
                } else {
                    ++no_imp;
                    if (no_imp >= 60) {
                        // Diversified restart around best_cap_order or fresh perturbed seed
                        if (rng.uniform01() < 0.55) {
                            cur_order = best_cap_order;
                            cur_co = best_co;
                            cur_win = best_cap_win;
                            cur_rule = best_cap_rule;
                            cur_use_mr = best_cap_mr;
                            if (!cur_co.overflow_ids.empty()) {
                                critical_overflow_ruin(inst, cur_co, cur_order, rng);
                                ++my_ruins;
                                cur_co = eval_capped(cur_order, cur_cap, cur_use_mr, cur_win, cur_rule, std::numeric_limits<int64_t>::max());
                                if (cur_co.feasible) {
                                    commit_capped_feasible(cur_co, cur_cap, cur_order, cur_win, cur_rule);
                                    no_imp = 0;
                                    continue;
                                }
                            }
                        } else {
                            cur_order = seed_orders[rng.next_int(static_cast<int>(seed_orders.size()))];
                            int kicks = std::max(2, N / 6);
                            for (int k = 0; k < kicks; ++k) {
                                std::swap(cur_order[rng.next_int(N)], cur_order[rng.next_int(N)]);
                            }
                            cur_win = std::min(N, (rng.uniform01() < 0.5) ? 8 : 16);
                            cur_rule = rng.next_int(4);
                            if (!inst.is_bpp && can_maxrects) cur_use_mr = (rng.uniform01() < 0.55);
                            cur_co = eval_capped(cur_order, cur_cap, cur_use_mr, cur_win, cur_rule, std::numeric_limits<int64_t>::max());
                            if (cur_co.feasible) {
                                commit_capped_feasible(cur_co, cur_cap, cur_order, cur_win, cur_rule);
                                no_imp = 0;
                                continue;
                            }
                        }
                        no_imp = 0;
                    }
                }
            }
        }

        #pragma omp critical(pack2d_stats)
        {
            total_evals += my_evals;
            total_ruins += my_ruins;
        }
    }

    int ver_obj = 0;
    if (!inst.verify_placements(global_best.pls, ver_obj) || ver_obj != global_best.obj) {
        std::cerr << "INTERNAL ERROR: 2D packing solution failed exact non-overlap/boundary verification!\n";
        return 2;
    }

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (!out_cert.empty()) {
        std::ofstream fout(out_cert);
        fout << "{\"problem_type\":\"" << ptype << "\",\"mode\":\"" << mode
             << "\",\"bin_w\":" << inst.W << ",\"bin_h\":" << inst.H
             << ",\"n_items\":" << N << ",\"area_lb\":" << inst.area_lb
             << ",\"obj\":" << ver_obj << ",\"placements\":[\n";
        for (int i = 0; i < N; ++i) {
            const auto& p = global_best.pls[i];
            fout << "{\"id\":" << p.id << ",\"bin\":" << p.bin
                 << ",\"x\":" << p.x << ",\"y\":" << p.y
                 << ",\"w\":" << p.w << ",\"h\":" << p.h << "}"
                 << (i + 1 < N ? ",\n" : "\n");
        }
        fout << "]}\n";
    }

    std::cout << std::fixed << std::setprecision(4)
              << "{\"problem_type\":\"" << ptype << "\""
              << ",\"mode\":\"" << mode << "\""
              << ",\"n_items\":" << N
              << ",\"bin_w\":" << inst.W
              << ",\"bin_h\":" << inst.H
              << ",\"area_lb\":" << inst.area_lb
              << ",\"obj\":" << ver_obj
              << ",\"hit_area_lb\":" << (ver_obj == inst.area_lb ? "true" : "false")
              << ",\"evals\":" << total_evals
              << ",\"ruins\":" << total_ruins
              << ",\"total_s\":" << total_s
              << "}\n";
    return 0;
}
