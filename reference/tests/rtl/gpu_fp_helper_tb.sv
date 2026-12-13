/* verilator lint_off DECLFILENAME */
// Directed checks of the GPU RV32F helper adapter (Gpu_fpHelper: the ISA mapping onto Common_fpHelper,
// destination register file and support), run by tools/checks/common/run_fp_helper_checks.py.
module Gpu_fpHelper_tb;
    logic [6:0] funct7;
    logic [2:0] funct3;
    logic [4:0] rs2_field;
    logic [31:0] fp_rs1;
    logic [31:0] fp_rs2;
    logic [31:0] int_rs1;
    logic supported;
    logic write_fp;
    logic write_int;
    logic [31:0] result;
    logic [4:0] fflags;

    Gpu_fpHelper dut (
        .i_funct7   (funct7),
        .i_funct3   (funct3),
        .i_rs2_field(rs2_field),
        .i_fp_rs1   (fp_rs1),
        .i_fp_rs2   (fp_rs2),
        .i_int_rs1  (int_rs1),
        .o_supported(supported),
        .o_write_fp (write_fp),
        .o_write_int(write_int),
        .o_result   (result),
        .o_fflags   (fflags)
    );

    task automatic expect_result(
        input logic expected_supported,
        input logic expected_write_fp,
        input logic expected_write_int,
        input logic [31:0] expected_result,
        input logic [4:0] expected_flags
    );
        begin
            #1;
            if ({supported, write_fp, write_int, result, fflags} !==
                {expected_supported, expected_write_fp, expected_write_int,
                 expected_result, expected_flags}) begin
                $fatal(1,
                    "helper mismatch: got sup/fp/int=%b%b%b result=%08x flags=%02x",
                    supported, write_fp, write_int, result, fflags);
            end
        end
    endtask

    initial begin
        funct7 = '0;
        funct3 = '0;
        rs2_field = '0;
        fp_rs1 = '0;
        fp_rs2 = '0;
        int_rs1 = '0;

        // FMV.W.X and FMV.X.W are bit-preserving, not numeric conversions.
        funct7 = 7'b1111000;
        int_rs1 = 32'hdead_beef;
        expect_result(1'b1, 1'b1, 1'b0, 32'hdead_beef, 5'b0);

        funct7 = 7'b1110000;
        fp_rs1 = 32'hc020_0000;
        expect_result(1'b1, 1'b0, 1'b1, 32'hc020_0000, 5'b0);

        // FSGNJ.S copies only rs2's sign.
        funct7 = 7'b0010000;
        funct3 = 3'b000;
        fp_rs1 = 32'h3fc0_0000;
        fp_rs2 = 32'h8000_0000;
        expect_result(1'b1, 1'b1, 1'b0, 32'hbfc0_0000, 5'b0);

        // FEQ.S and FLT.S write an integer predicate.
        funct7 = 7'b1010000;
        funct3 = 3'b010;
        fp_rs1 = 32'h3f80_0000;
        fp_rs2 = 32'h3f80_0000;
        expect_result(1'b1, 1'b0, 1'b1, 32'd1, 5'b0);

        funct3 = 3'b001;
        fp_rs1 = 32'hbf80_0000;
        fp_rs2 = 32'h0000_0000;
        expect_result(1'b1, 1'b0, 1'b1, 32'd1, 5'b0);

        // FLT.S and FLE.S of equal operands differ; a quiet NaN makes both signal NV.
        fp_rs1 = 32'h3f80_0000;
        fp_rs2 = 32'h3f80_0000;
        expect_result(1'b1, 1'b0, 1'b1, 32'd0, 5'b0);
        funct3 = 3'b000;
        expect_result(1'b1, 1'b0, 1'b1, 32'd1, 5'b0);
        fp_rs2 = 32'h7fc0_0000;
        expect_result(1'b1, 1'b0, 1'b1, 32'd0, 5'h10);

        // FMIN.S and FMAX.S: +0.0 above -0.0.
        funct7 = 7'b0010100;
        fp_rs1 = 32'h8000_0000;
        fp_rs2 = 32'h0000_0000;
        expect_result(1'b1, 1'b1, 1'b0, 32'h8000_0000, 5'b0);
        funct3 = 3'b001;
        expect_result(1'b1, 1'b1, 1'b0, 32'h0000_0000, 5'b0);

        // FCVT.W.S / FCVT.S.W are only classified here (supported, destination register
        // file); their values come from the pipelined Gpu_fpConvertBackend (since 11-07 the
        // helper has no combinational converter), so result and flags are zero.
        funct7 = 7'b1100000;
        funct3 = 3'b111;
        rs2_field = 5'd0;
        fp_rs1 = 32'h4060_0000;
        expect_result(1'b1, 1'b0, 1'b1, 32'd0, 5'b0);

        funct7 = 7'b1101000;
        funct3 = 3'b111;
        rs2_field = 5'd0;
        int_rs1 = 32'hffff_fffe;
        expect_result(1'b1, 1'b1, 1'b0, 32'd0, 5'b0);

        // FCLASS.S identifies a quiet NaN at bit 9.
        funct7 = 7'b1110000;
        funct3 = 3'b001;
        rs2_field = 5'd0;
        fp_rs1 = 32'h7fc0_0001;
        expect_result(1'b1, 1'b0, 1'b1, 32'h0000_0200, 5'b0);

        funct7 = 7'b0101010;
        funct3 = 3'b000;
        expect_result(1'b0, 1'b0, 1'b0, 32'b0, 5'b0);

        $display("Gpu_fpHelper_tb PASS");
        $finish;
    end
endmodule
/* verilator lint_on DECLFILENAME */
