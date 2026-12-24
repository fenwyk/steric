// Canonical 1-Bit Full Adder for Yosys -> steric-eda synthesis.
module full_adder_1bit (
    input  wire a,
    input  wire b,
    input  wire cin,
    output wire sum,
    output wire cout
);
    wire axb = a ^ b;
    assign sum  = axb ^ cin;
    assign cout = (a & b) | (cin & axb);
endmodule
