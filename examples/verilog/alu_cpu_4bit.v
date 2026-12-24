// 4-Bit Programmable Mechanical ALU + Accumulator CPU (ADD, SUB, NOR, XOR).
// Opcodes (op = {op1, op0}):
//   2'b00: ACC <= ACC + IMM
//   2'b01: ACC <= ACC - IMM
//   2'b10: ACC <= ~(ACC | IMM)
//   2'b11: ACC <= ACC ^ IMM
module alu_cpu_4bit (
    input  wire       clk,
    input  wire       op0,
    input  wire       op1,
    input  wire [3:0] imm,
    output reg  [3:0] acc
);
    wire [3:0] b_eff = op0 ? ~imm : imm;
    wire [3:0] arith = acc + b_eff + {3'b000, op0};
    wire [3:0] logic_out = op0 ? (acc ^ imm) : ~(acc | imm);
    wire [3:0] next_acc = op1 ? logic_out : arith;

    always @(posedge clk) begin
        acc <= next_acc;
    end
endmodule
