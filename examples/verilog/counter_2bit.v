// 2-Bit Synchronous Binary Counter (00 -> 01 -> 10 -> 11 -> 00) for Yosys -> steric-eda.
// The `clk` wire is synthesized by Yosys into $_DFF_P_ cells and automatically replaced
// by steric's 4-phase mechanical power-clock (PDK-0 linear or PDK-1 Merkle rotary).
module counter_2bit (
    input  wire clk,
    output reg  q0,
    output reg  q1
);
    always @(posedge clk) begin
        q0 <= ~q0;
        q1 <= q1 ^ q0;
    end
endmodule
