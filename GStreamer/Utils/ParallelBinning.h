//
//  ParallelBinning.h
//  3d-gaussian-streaming-client
//
//  Order-preserving parallel tile binning (chunked two-pass count/scatter).
//
//  The globally depth-sorted gaussian list is split into K contiguous chunks.
//  count() tallies per-chunk per-tile overlaps in parallel and keeps the
//  per-chunk histograms; scatter() then gives every chunk a precomputed cursor
//  for each tile (the tile's global prefix offset plus the counts of all
//  earlier chunks) so all chunks write concurrently without atomics. Chunk
//  order equals sorted order, so each tile's list comes out bit-identical to
//  the sequential scatter loop it replaces.
//

#ifndef ParallelBinning_h
#define ParallelBinning_h

#include <vector>
#include <cstring>
#include <unistd.h>
#include <dispatch/dispatch.h>
#include "../ShaderTypes.h"

class ParallelBinner
{
    std::vector<uint32_t> chunk_counts;   // K x num_tiles
    std::vector<uint32_t> chunk_cursors;  // K x num_tiles
    size_t K = 0;
    uint32_t num_tiles = 0;
    int num_points = 0;

    static size_t chunkCount()
    {
        // over-decompose relative to core count: gaussian rect sizes vary a
        // lot, so more chunks give the GCD scheduler room to balance load
        static size_t k = [] {
            long n = sysconf(_SC_NPROCESSORS_ONLN);
            long c = (n > 0 ? n : 8) * 4;
            return (size_t)(c < 4 ? 4 : (c > 64 ? 64 : c));
        }();
        return k;
    }

public:
    // Pass 1. Fills tile_gaussians with per-tile totals (same output as the
    // sequential count loop) and remembers the per-chunk histograms.
    // sorted[i].index must be the gaussian id at depth-sorted rank i.
    void count(const zItem* sorted, int num_points_,
               const uint32_t* rect_min, const uint32_t* rect_max,
               uint32_t grid_x, uint32_t num_tiles_, uint32_t* tile_gaussians)
    {
        K = chunkCount();
        num_tiles = num_tiles_;
        num_points = num_points_;
        chunk_counts.assign(K * (size_t)num_tiles, 0);

        uint32_t* counts = chunk_counts.data();
        const size_t k = K;
        const int n = num_points;
        dispatch_apply(k, DISPATCH_APPLY_AUTO, ^(size_t c) {
            uint32_t* my = counts + c * (size_t)num_tiles_;
            const size_t begin = (size_t)n * c / k;
            const size_t end = (size_t)n * (c + 1) / k;
            for (size_t i = begin; i < end; i++) {
                uint32_t idx = sorted[i].index;
                uint32_t min_x = rect_min[2 * idx + 0], min_y = rect_min[2 * idx + 1];
                uint32_t max_x = rect_max[2 * idx + 0], max_y = rect_max[2 * idx + 1];
                for (uint32_t m = min_x; m < max_x; m++)
                    for (uint32_t t = min_y; t < max_y; t++)
                        my[t * grid_x + m] += 1;
            }
        });

        memset(tile_gaussians, 0, sizeof(uint32_t) * num_tiles);
        for (size_t c = 0; c < K; c++) {
            const uint32_t* my = counts + c * (size_t)num_tiles;
            for (uint32_t t = 0; t < num_tiles; t++) tile_gaussians[t] += my[t];
        }
    }

    // Pass 2. Must run after count() in the same frame with the same sorted
    // list. Leaves tile_offsets advanced past each tile's entries, exactly
    // like the sequential scatter.
    void scatter(const zItem* sorted,
                 const uint32_t* rect_min, const uint32_t* rect_max,
                 uint32_t grid_x, uint32_t* tile_offsets, uint32_t* point_list_values)
    {
        chunk_cursors.resize(K * (size_t)num_tiles);
        uint32_t* cursors = chunk_cursors.data();
        const uint32_t* counts = chunk_counts.data();
        for (uint32_t t = 0; t < num_tiles; t++) {
            uint32_t run = tile_offsets[t];
            for (size_t c = 0; c < K; c++) {
                cursors[c * num_tiles + t] = run;
                run += counts[c * num_tiles + t];
            }
            tile_offsets[t] = run;
        }

        const size_t k = K;
        const int n = num_points;
        const uint32_t nt = num_tiles;
        dispatch_apply(k, DISPATCH_APPLY_AUTO, ^(size_t c) {
            uint32_t* cur = cursors + c * (size_t)nt;
            const size_t begin = (size_t)n * c / k;
            const size_t end = (size_t)n * (c + 1) / k;
            for (size_t i = begin; i < end; i++) {
                uint32_t idx = sorted[i].index;
                uint32_t min_x = rect_min[2 * idx + 0], min_y = rect_min[2 * idx + 1];
                uint32_t max_x = rect_max[2 * idx + 0], max_y = rect_max[2 * idx + 1];
                for (uint32_t m = min_x; m < max_x; m++)
                    for (uint32_t t = min_y; t < max_y; t++)
                        point_list_values[cur[t * grid_x + m]++] = idx;
            }
        });
    }
};

#endif /* ParallelBinning_h */
