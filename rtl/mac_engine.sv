`timescale 1ns / 1ps

module mac_engine #(
    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH  = 24,
    parameter int VECTOR_LEN = 4
)(
    input  logic clk,
    input  logic rst_n,

    // AXI4-Stream Slave Interface (Input Features & Weights)
    input  logic signed [VECTOR_LEN-1:0][DATA_WIDTH-1:0] s_axis_data,
    input  logic signed [VECTOR_LEN-1:0][DATA_WIDTH-1:0] s_axis_weights,
    input  logic                                         s_axis_valid,
    output logic                                         s_axis_ready,

    // AXI4-Stream Master Interface (Inference Output)
    output logic signed [ACC_WIDTH-1:0]                  m_axis_result,
    output logic                                         m_axis_valid,
    input  logic                                         m_axis_ready
);

    assign s_axis_ready = m_axis_ready || !m_axis_valid;

    logic signed [ACC_WIDTH-1:0] sum_comb;

    always_comb begin
        sum_comb = '0;
        for (int i = 0; i < VECTOR_LEN; i++) begin
            sum_comb += s_axis_data[i] * s_axis_weights[i];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axis_result <= '0;
            m_axis_valid  <= 1'b0;
        end else if (s_axis_ready) begin
            m_axis_result <= sum_comb;
            m_axis_valid  <= s_axis_valid;
        end
    end

endmodule
