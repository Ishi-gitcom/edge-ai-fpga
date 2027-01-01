`timescale 1ns / 1ps

module conv1d_parallel #(
    parameter int DATA_WIDTH  = 8,
    parameter int ACC_WIDTH   = 24,
    parameter int VECTOR_LEN  = 4,
    parameter int NUM_FILTERS = 8
)(
    input  logic clk,
    input  logic rst_n,

    // AXI4-Stream Slave: Broadcasts 4-element input window to all 8 filters simultaneously
    input  logic signed [VECTOR_LEN-1:0][DATA_WIDTH-1:0]                  s_axis_data,
    input  logic signed [NUM_FILTERS-1:0][VECTOR_LEN-1:0][DATA_WIDTH-1:0] s_axis_weights,
    input  logic                                                          s_axis_valid,
    output logic                                                          s_axis_ready,

    // AXI4-Stream Master: Outputs 8 parallel post-ReLU feature activations
    output logic signed [NUM_FILTERS-1:0][ACC_WIDTH-1:0]                  m_axis_results,
    output logic                                                          m_axis_valid,
    input  logic                                                          m_axis_ready
);

    assign s_axis_ready = m_axis_ready || !m_axis_valid;

    logic signed [NUM_FILTERS-1:0][ACC_WIDTH-1:0] sum_comb;
    logic signed [NUM_FILTERS-1:0][ACC_WIDTH-1:0] relu_comb;

    // 8 Parallel Spatial Filter Lanes + Fused Hardware ReLU
    always_comb begin
        for (int f = 0; f < NUM_FILTERS; f++) begin
            sum_comb[f] = '0;
            for (int i = 0; i < VECTOR_LEN; i++) begin
                sum_comb[f] += s_axis_data[i] * s_axis_weights[f][i];
            end
            // Fused Combinational ReLU (zero extra clock cycles)
            relu_comb[f] = (sum_comb[f] < 0) ? '0 : sum_comb[f];
        end
    end

    // Output Pipeline Register
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axis_results <= '0;
            m_axis_valid   <= 1'b0;
        end else if (s_axis_ready) begin
            m_axis_results <= relu_comb;
            m_axis_valid   <= s_axis_valid;
        end
    end

endmodule
