# Production Edge AI FPGA Accelerator for Real-Time RF Signal Classification

An end-to-end **Hardware-Software Co-Design & Systems Production** project combining **Quantization-Aware Deep Learning (PyTorch + Brevitas)**, **Parallel Spatial FPGA RTL Acceleration with Fused ReLU (SystemVerilog + AXI4-Stream)**, **Open-Source Logic Synthesis (Yosys)**, and a **Containerized C++/Verilator Inference Microservice (FastAPI + Docker)**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph ML["1. AI/ML Layer (PyTorch + Brevitas)"]
        A[AWGN Wireless IQ Dataset<br/>BPSK / QPSK / 16-QAM] --> B[Quantization-Aware 1D-CNN<br/>INT8 Weights & Activations]
        B --> C[Exported INT8 Artifacts<br/>conv1_int8_weights.npy]
    end

    subgraph FPGA["2. Scaled FPGA Hardware (SystemVerilog + Yosys + Verilator)"]
        C --> D[AXI4-Stream Slave Bus<br/>Broadcast Data + 8 Filter Kernels]
        D --> E[8-Filter Parallel Spatial Array<br/>32 INT8 MACs + Fused Hardware ReLU]
        E --> F[Compiled C++ RTL Library<br/>libfpga_accel.so @ 100 MHz]
    end

    subgraph SYS["3. Production Systems Layer (FastAPI + Docker)"]
        F --> G[ctypes Zero-Mock Hardware Driver<br/>20/20 Bit-Exact Verification]
        G --> H[REST Inference & Telemetry API<br/>/infer & /health]
    end
```

---

## Hardware Scaling & Performance Benchmarks

All hardware metrics are verified across 20 quantized RF frames (`2x64` IQ samples/frame) using **Yosys 0.52** for logic synthesis and **Verilator 5.032** (`libfpga_accel.so`) for cycle-accurate RTL execution at **100 MHz**:

| Architecture / Execution Target | Per-Frame Latency | Peak Throughput | Speedup vs. CPU | Synthesized Area (Yosys) |
| :--- | :--- | :--- | :--- | :--- |
| **Sequential CPU Baseline** (Python/NumPy) | `1242.87 µs` | `804 frames/sec` | `1.0x` | Software Baseline |
| **v1: Time-Multiplexed 1-Filter MAC** (`mac_engine.sv`) | `4.96 µs` (496 cycles) | `201,612 frames/sec` | `250.6x` | `1,710` cells / `20` FFs |
| **v2: 8-Filter Spatial Array + Fused ReLU** (`conv1d_parallel.sv`) | **`0.62 µs` (62 cycles)** | **`1,612,903 frames/sec`** | **`2,004.6x`** | **`13,660` cells / `153` FFs** |

* **Bit-Exact Equivalence:** `20/20` RF frames verified 100% bit-exact between the compiled C++ Verilator RTL library (`libfpga_accel.so`) and the quantized software reference.
* **Area-Delay Efficiency:** Scaling from 1 to 8 spatial filter lanes with fused combinational ReLU reduced latency by **8.0x** (`4.96 µs` → `0.62 µs`) for **7.99x** cell area, improving overall Area-Delay Product with zero extra clock cycles for activation.

---

## Repository Structure

```text
edge-ai-fpga/
├── ml/
│   ├── train_rf_qnn.py          # Brevitas Quantization-Aware 1D-CNN training & INT8 weight export
│   └── artifacts/               # Exported INT8 kernels, quantized IQ test frames & metadata
├── rtl/
│   ├── mac_engine.sv            # v1: Baseline 4-lane INT8 AXI4-Stream MAC engine
│   └── conv1d_parallel.sv       # v2: Scaled 8-filter parallel spatial Conv1D + fused ReLU RTL
├── sim/
│   ├── test_mac.py              # Cocotb verification testbench for v1 baseline
│   ├── test_parallel.py         # Cocotb verification testbench for v2 parallel spatial engine
│   └── Makefile                 # Verilator + GTKWave simulation build rules
├── system/
│   ├── fpga_driver.cpp          # C++ Verilator hardware driver compiled to libfpga_accel.so
│   └── inference_service.py     # Production FastAPI service calling live RTL via ctypes
├── Dockerfile                   # Multi-stage container compiling Verilator RTL + FastAPI server
└── README.md
```

---

## Quick Start

### 1. Train Quantized Model & Export INT8 Weights
```bash
cd ml && python3 train_rf_qnn.py
```

### 2. Synthesize & Verify Scaled 8-Filter RTL
```bash
# Logic synthesis area report via Yosys
yosys -p "read_verilog -sv rtl/conv1d_parallel.sv; synth -top conv1d_parallel; stat"

# Cycle-accurate Cocotb verification
cd sim && make TOPLEVEL=conv1d_parallel MODULE=test_parallel VERILOG_SOURCES=\$(pwd)/../rtl/conv1d_parallel.sv
```

### 3. Build Live RTL Shared Library & Run Production Benchmark
```bash
cd ../system
verilator -O3 --cc ../rtl/conv1d_parallel.sv --exe fpga_driver.cpp \
  -CFLAGS "-fPIC -shared" -LDFLAGS "-shared" -o libfpga_accel.so --build
cp obj_dir/libfpga_accel.so .

python3 inference_service.py
uvicorn inference_service:app --host 0.0.0.0 --port 8000
```

### 4. Containerized Deployment (Docker)
```bash
docker build -t edge-ai-fpga-accel .
docker run -p 8000:8000 edge-ai-fpga-accel
```
