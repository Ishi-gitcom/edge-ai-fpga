import os
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import numpy as np

def pack_int8_vector(vec):
    """Packs 4 signed 8-bit integers into a 32-bit bus for AXI4-Stream."""
    val = 0
    for i, x in enumerate(vec):
        val |= (int(x) & 0xFF) << (i * 8)
    return val

@cocotb.test()
async def test_rf_conv1_hardware_accelerator(dut):
    # Load real trained INT8 weights & quantized RF IQ frames from Phase 2
    artifacts_dir = os.path.join(os.path.dirname(__file__), "../ml/artifacts")
    weights = np.load(os.path.join(artifacts_dir, "conv1_int8_weights.npy")) # (8, 2, 4)
    inputs  = np.load(os.path.join(artifacts_dir, "rf_int8_inputs.npy"))     # (20, 2, 64)
    labels  = np.load(os.path.join(artifacts_dir, "rf_labels.npy"))
    classes = ["BPSK", "QPSK", "16-QAM"]

    # Start 100 MHz FPGA clock (10 ns period)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    # Reset sequence
    dut.rst_n.value = 0
    dut.s_axis_valid.value = 0
    dut.m_axis_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    total_mac_ops = 0
    stride = 2
    kernel_size = 4

    # Stream 3 RF signal frames through the FPGA hardware accelerator
    for sample_idx in range(3):
        rf_frame = inputs[sample_idx] # shape (2, 64) -> [I_channel, Q_channel]
        mod_name = classes[labels[sample_idx]]
        
        # Compute full Conv1d layer: 8 filters x 31 sliding windows
        for out_ch in range(weights.shape[0]):
            w_I = weights[out_ch, 0, :] # 4 INT8 weights for In-phase (I)
            w_Q = weights[out_ch, 1, :] # 4 INT8 weights for Quadrature (Q)

            for t in range(0, rf_frame.shape[1] - kernel_size + 1, stride):
                win_I = rf_frame[0, t : t + kernel_size]
                win_Q = rf_frame[1, t : t + kernel_size]

                # 1. Stream I-channel window into FPGA MAC engine
                dut.s_axis_data.value    = pack_int8_vector(win_I)
                dut.s_axis_weights.value = pack_int8_vector(w_I)
                dut.s_axis_valid.value   = 1
                await RisingEdge(dut.clk)

                # 2. Stream Q-channel window on the very next clock cycle (back-to-back pipelining!)
                dut.s_axis_data.value    = pack_int8_vector(win_Q)
                dut.s_axis_weights.value = pack_int8_vector(w_Q)
                await RisingEdge(dut.clk)
                
                # Capture pipelined I-channel result while Q-channel is in flight
                hw_acc_I = dut.m_axis_result.value.to_signed()

                dut.s_axis_valid.value = 0
                await RisingEdge(dut.clk)
                hw_acc_Q = dut.m_axis_result.value.to_signed()

                hw_conv_out = hw_acc_I + hw_acc_Q
                sw_conv_out = int(np.sum(win_I.astype(np.int32) * w_I.astype(np.int32)) +
                                  np.sum(win_Q.astype(np.int32) * w_Q.astype(np.int32)))

                assert hw_conv_out == sw_conv_out, (
                    f"Hardware mismatch! Frame={sample_idx}, Filter={out_ch}, Pos={t}: "
                    f"FPGA={hw_conv_out} vs Python={sw_conv_out}"
                )
                total_mac_ops += 1

        dut._log.info(f"Frame {sample_idx} ({mod_name}) verified across all 8 Conv1D filters!")

    sim_time_ns = total_mac_ops * 2 * 10
    dut._log.info(f"SUCCESS: {total_mac_ops} hardware Conv1D windows verified | Total RTL latency: {sim_time_ns} ns")
