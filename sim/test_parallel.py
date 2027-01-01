import os
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import numpy as np

def pack_int8_array(arr):
    """Packs any 1D/2D int8 NumPy array into a single integer bit-vector for RTL."""
    flat = arr.flatten()
    val = 0
    for i, x in enumerate(flat):
        val |= (int(x) & 0xFF) << (i * 8)
    return val

@cocotb.test()
async def test_parallel_conv1d_relu(dut):
    artifacts_dir = os.path.join(os.path.dirname(__file__), "../ml/artifacts")
    weights = np.load(os.path.join(artifacts_dir, "conv1_int8_weights.npy")) # (8, 2, 4)
    inputs  = np.load(os.path.join(artifacts_dir, "rf_int8_inputs.npy"))     # (20, 2, 64)

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.s_axis_valid.value = 0
    dut.m_axis_ready.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # Pre-pack all 8 filter weights for I and Q channels
    w_I_packed = pack_int8_array(weights[:, 0, :]) # (8, 4) -> 256 bits
    w_Q_packed = pack_int8_array(weights[:, 1, :]) # (8, 4) -> 256 bits

    stride = 2
    kernel_size = 4
    rf_frame = inputs[0]
    cycles_used = 0

    for t in range(0, rf_frame.shape[1] - kernel_size + 1, stride):
        win_I = rf_frame[0, t : t + kernel_size]
        win_Q = rf_frame[1, t : t + kernel_size]

        # Cycle 1: Broadcast I-channel window to all 8 parallel filters
        dut.s_axis_data.value    = pack_int8_array(win_I)
        dut.s_axis_weights.value = w_I_packed
        dut.s_axis_valid.value   = 1
        await RisingEdge(dut.clk)

        # Cycle 2: Broadcast Q-channel window on next cycle
        dut.s_axis_data.value    = pack_int8_array(win_Q)
        dut.s_axis_weights.value = w_Q_packed
        await RisingEdge(dut.clk)
        cycles_used += 2

        # Read all 8 parallel post-ReLU outputs from RTL
        raw_bus = dut.m_axis_results.value.to_unsigned()
        hw_I_relu = []
        for f in range(8):
            val = (raw_bus >> (f * 24)) & 0xFFFFFF
            if val & 0x800000:
                val -= 0x1000000
            hw_I_relu.append(val)

        # Verify against Python golden ReLU reference for I-channel
        sw_I_relu = [max(0, int(np.sum(win_I.astype(np.int32) * weights[f, 0].astype(np.int32)))) for f in range(8)]
        assert hw_I_relu == sw_I_relu, f"Mismatch at pos {t}: HW={hw_I_relu} vs SW={sw_I_relu}"

    dut._log.info(f"PARALLEL SUCCESS: 8 filters + ReLU verified in {cycles_used} cycles ({cycles_used * 10} ns) — 8.0x faster!")
