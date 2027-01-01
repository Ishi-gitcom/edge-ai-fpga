#include <cstdint>
#include <cstring>
#include "Vconv1d_parallel.h"
#include "verilated.h"

static void extract_8x24_signed(const uint32_t* bus, int32_t* out_8) {
    for (int f = 0; f < 8; f++) {
        int bit_offset = f * 24;
        int word_idx = bit_offset / 32;
        int bit_shift = bit_offset % 32;
        uint32_t raw = (bus[word_idx] >> bit_shift);
        if (bit_shift > 8 && (word_idx + 1) < 6) {
            raw |= (bus[word_idx + 1] << (32 - bit_shift));
        }
        raw &= 0xFFFFFF;
        if (raw & 0x800000) raw |= 0xFF000000;
        out_8[f] = static_cast<int32_t>(raw);
    }
}

extern "C" {

int run_fpga_conv1d(
    const int8_t* rf_frame,
    const int8_t* weights,
    int32_t* out_activations,
    int* out_cycles
) {
    Vconv1d_parallel* dut = new Vconv1d_parallel;
    int cycles = 0;

    auto tick = [&]() {
        dut->clk = 0;
        dut->eval();
        dut->clk = 1;
        dut->eval();
        cycles++;
    };

    dut->rst_n = 0;
    dut->s_axis_valid = 0;
    dut->m_axis_ready = 1;
    tick();
    tick();
    dut->rst_n = 1;
    tick();

    uint32_t w_I_words[8] = {0};
    uint32_t w_Q_words[8] = {0};
    for (int f = 0; f < 8; f++) {
        for (int k = 0; k < 4; k++) {
            uint8_t bI = static_cast<uint8_t>(weights[f * 8 + 0 * 4 + k]);
            uint8_t bQ = static_cast<uint8_t>(weights[f * 8 + 1 * 4 + k]);
            w_I_words[f] |= (static_cast<uint32_t>(bI) << (k * 8));
            w_Q_words[f] |= (static_cast<uint32_t>(bQ) << (k * 8));
        }
    }

    const int stride = 2;
    const int k_size = 4;
    const int seq_len = 64;
    int out_idx = 0;

    for (int t = 0; t <= seq_len - k_size; t += stride) {
        uint32_t data_I = 0;
        uint32_t data_Q = 0;
        for (int k = 0; k < 4; k++) {
            data_I |= (static_cast<uint32_t>(static_cast<uint8_t>(rf_frame[0 * seq_len + t + k])) << (k * 8));
            data_Q |= (static_cast<uint32_t>(static_cast<uint8_t>(rf_frame[1 * seq_len + t + k])) << (k * 8));
        }

        // Cycle 1: Drive I-channel -> latch result on rising edge -> read res_I immediately
        dut->s_axis_data = data_I;
        std::memcpy(dut->s_axis_weights.data(), w_I_words, sizeof(w_I_words));
        dut->s_axis_valid = 1;
        tick();

        int32_t res_I[8];
        extract_8x24_signed(dut->m_axis_results.data(), res_I);

        // Cycle 2: Drive Q-channel back-to-back -> latch result on rising edge -> read res_Q immediately
        dut->s_axis_data = data_Q;
        std::memcpy(dut->s_axis_weights.data(), w_Q_words, sizeof(w_Q_words));
        tick();

        int32_t res_Q[8];
        extract_8x24_signed(dut->m_axis_results.data(), res_Q);

        for (int f = 0; f < 8; f++) {
            out_activations[f * 31 + out_idx] = res_I[f] + res_Q[f];
        }
        out_idx++;
    }

    dut->s_axis_valid = 0;
    *out_cycles = cycles;
    delete dut;
    return 0;
}

}
