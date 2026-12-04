#pragma once
#include <cstdint>
namespace dsv4 {
enum GgType : uint32_t {
    GG_F32 = 0, GG_F16 = 1, GG_Q8_0 = 8, GG_Q6_K = 14, GG_IQ2_XXS = 16, GG_IQ2_XS = 17, GG_IQ3_XXS = 18,
    GG_IQ3_S = 21, GG_IQ2_S = 22, GG_BF16 = 30
};
inline const char* gg_type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0"; case 3: return "Q4_1"; case 6: return "Q5_0";
        case 7: return "Q5_1"; case 8: return "Q8_0"; case 10: return "Q2_K"; case 11: return "Q3_K"; case 12: return "Q4_K";
        case 13: return "Q5_K"; case 14: return "Q6_K"; case 15: return "Q8_K"; case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS"; case 18: return "IQ3_XXS"; case 19: return "IQ1_S"; case 20: return "IQ4_NL";
        case 21: return "IQ3_S"; case 22: return "IQ2_S"; case 23: return "IQ4_XS"; case 24: return "I8"; case 25: return "I16";
        case 26: return "I32"; case 27: return "I64"; case 28: return "F64"; case 29: return "IQ1_M"; case 30: return "BF16";
        case 39: return "MXFP4";
    }
    return "?";
}
// (block weights, block bytes) of a ggml type; 0 when unknown here
inline void gg_type_block(uint32_t t, int& bw, int& bb) {
    bw = 256;
    switch (t) {
        case GG_F32: bw = 1; bb = 4; return;
        case GG_F16: case GG_BF16: bw = 1; bb = 2; return;
        case GG_Q8_0: bw = 32; bb = 34; return;
        case GG_Q6_K: bb = 210; return;
        case GG_IQ2_XXS: bb = 66; return;
        case GG_IQ2_XS: bb = 74; return;
        case GG_IQ3_XXS: bb = 98; return;
        case GG_IQ3_S: bb = 110; return;
        case GG_IQ2_S: bb = 82; return;
        case 2: bw = 32; bb = 18; return;
        case 3: bw = 32; bb = 20; return;
        case 6: bw = 32; bb = 22; return;
        case 7: bw = 32; bb = 24; return;
        case 10: bb = 84; return;
        case 11: bb = 110; return;
        case 12: bb = 144; return;
        case 13: bb = 176; return;
        case 20: bw = 32; bb = 18; return;
        case 23: bb = 136; return;
        case 29: bb = 56; return;
        case 19: bb = 50; return;
    }
    bw = 0;
    bb = 0;
}


} // namespace dsv4
