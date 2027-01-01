#pragma once
// Host-side encoders: turn a dense fp16 weight matrix (zeros included, as written by export_gpt2.py)
// into the compressed formats the kernels read. This runs once, offline, like Flash-LLM's
// "weight reformatting tool"; the kernel never sees the zeros' positions any other way.
//
// Both formats cut W [M x K] into 64 x 64 tiles. Tile (mt, kt) has id mt * (K/64) + kt, so the
// tiles of one thread block's 64 rows are stored back to back in k order.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

constexpr int M_TB = 64;  // weight rows per tile = rows per thread block
constexpr int K_TB = 64;  // weight columns per tile = depth of one k-iteration

// Where element (r, c) of a 64-wide tile lives in shared memory. Each row is eight 16-byte chunks;
// chunk c/8 is stored at position (c/8) ^ (r%8). Without this XOR, the 8 rows ldmatrix reads at once
// (128 B apart) would all hit the same 4 banks; with it they cover all 32 banks.
HD int swz(int r, int c) { return r * 64 + ((((c >> 3) ^ (r & 7)) << 3) | (c & 7)); }

inline bool is_zero(uint16_t h) { return (h & 0x7FFF) == 0; }  // +0.0 or -0.0

// ---------------------------------------------------------------------------------------------
// Tiled-CSL (Flash-LLM, Sec. 4.3.1). Every nonzero becomes one 32-bit word:
//     high 16 bits = fp16 value, low 16 bits = its position inside the tile's shared-memory buffer
// The position is already swizzled, so the kernel's scatter is a single store: tile[loc] = value.
// tile_off[t] .. tile_off[t+1] is tile t's slice of nz. Cost: 32 bits per nonzero.
// ---------------------------------------------------------------------------------------------
struct TiledCSL {
    std::vector<uint32_t> tile_off;  // numTiles + 1 entries, in words
    std::vector<uint32_t> nz;
    size_t bytes() const { return (tile_off.size() + nz.size()) * 4; }
};

// Flash-LLM's ahead-of-time reordering (Sec. 4.3.3). In the extract step, each warp stores 32
// consecutive words of a tile with one instruction. Order the words so each group of 32 targets
// 32 different shared-memory banks, taking from the banks with the most words left first.
inline void reorder_for_banks(std::vector<uint32_t>& words) {
    std::vector<uint32_t> bucket[32];
    for (uint32_t w : words) bucket[((w & 0xFFFF) & 63) >> 1].push_back(w);  // 64 halves per row = 32 banks
    std::vector<uint32_t> out;
    out.reserve(words.size());
    int order[32];
    while (out.size() < words.size()) {
        const size_t group_end = std::min(out.size() + 32, words.size());
        while (out.size() < group_end) {  // repeats a bank only when fewer than 32 banks have words left
            std::iota(order, order + 32, 0);
            std::sort(order, order + 32, [&](int a, int b) { return bucket[a].size() > bucket[b].size(); });
            for (int b : order) {
                if (out.size() == group_end || bucket[b].empty()) break;
                out.push_back(bucket[b].back());
                bucket[b].pop_back();
            }
        }
    }
    words.swap(out);
}

inline TiledCSL encode_tiled_csl(const uint16_t* W, int M, int K, bool reorder) {
    TiledCSL f;
    std::vector<uint32_t> tile;
    f.tile_off.push_back(0);
    for (int mt = 0; mt < M / M_TB; ++mt)
        for (int kt = 0; kt < K / K_TB; ++kt) {
            tile.clear();
            for (int r = 0; r < M_TB; ++r)
                for (int c = 0; c < K_TB; ++c) {
                    uint16_t v = W[(size_t)(mt * M_TB + r) * K + kt * K_TB + c];
                    if (!is_zero(v)) tile.push_back((uint32_t(v) << 16) | uint32_t(swz(r, c)));
                }
            if (reorder) reorder_for_banks(tile);
            f.nz.insert(f.nz.end(), tile.begin(), tile.end());
            f.tile_off.push_back((uint32_t)f.nz.size());
        }
    return f;
}

// ---------------------------------------------------------------------------------------------
// Bitmap (not in the paper; the low-sparsity alternative). Per tile:
//     bits: 128 words = 1 bit per weight. Word j covers row j/2, columns (j%2)*32 .. +31.
//     vals: the nonzero values only, in row-major order, padded to a multiple of 8 (16 bytes).
// Cost: 16 bits per nonzero + 1 bit per weight (vs 32 bits per nonzero for Tiled-CSL).
// ---------------------------------------------------------------------------------------------
struct BitmapFmt {
    std::vector<uint32_t> bits;     // numTiles * 128
    std::vector<uint32_t> val_off;  // numTiles + 1 entries, in halves
    std::vector<uint16_t> vals;
    size_t bytes() const { return bits.size() * 4 + val_off.size() * 4 + vals.size() * 2; }
};

inline BitmapFmt encode_bitmap(const uint16_t* W, int M, int K) {
    BitmapFmt f;
    f.val_off.push_back(0);
    for (int mt = 0; mt < M / M_TB; ++mt)
        for (int kt = 0; kt < K / K_TB; ++kt) {
            for (int r = 0; r < M_TB; ++r)
                for (int h = 0; h < 2; ++h) {
                    uint32_t word = 0;
                    for (int b = 0; b < 32; ++b) {
                        uint16_t v = W[(size_t)(mt * M_TB + r) * K + kt * K_TB + h * 32 + b];
                        if (!is_zero(v)) {
                            word |= 1u << b;
                            f.vals.push_back(v);
                        }
                    }
                    f.bits.push_back(word);
                }
            while (f.vals.size() % 8) f.vals.push_back(0);
            f.val_off.push_back((uint32_t)f.vals.size());
        }
    return f;
}
