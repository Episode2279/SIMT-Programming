// GPU metadata overlay on the three-architecture RV32D decode contract.
// Register pairs (FLEN 64, GpuCommonFpRf): a double operand or result lives in the pair {f[r+1], f[r]} of
// an even specifier r. A D instruction that names an odd register in a double position (rd of FLD and of
// every D result except FCVT.S.D, rs2 of FSD, every f source except that of FCVT.D.S) is illegal: it
// decodes with legal = 0 and no register use, so the core drains and halts its lanes as for any other
// illegal encoding (Gpu_types::gpu_memory_insn keeps such an FLD/FSD off the memory admission unit).
module Gpu_fp64Decoder(input logic [31:0] instr,
    input Gpu_types::gpu_decode_t base, output Gpu_types::gpu_decode_t dec);
    import Gpu_types::*;
    Common_fp64_types::fp64_op_t op;
    logic recognized,illegal,write_fp,write_int,load_d,store_d,signed_int,from_int,source_f32,dest_f32;
    logic odd_pair;
    logic [2:0] reads,unused_rm;
    logic [31:0] imm;
    // Dynamic rounding is resolved independently for each GPU lane by its CSR.
    CommonFp64Decode shared_decode(.i_insn(instr),.i_frm(3'b000),
        .o_recognized(recognized),.o_illegal(illegal),.o_op(op),.o_read_sources(reads),
        .o_write_fp(write_fp),.o_write_int(write_int),.o_load(load_d),.o_store(store_d),
        .o_rm(unused_rm),.o_signed(signed_int),.o_from_int(from_int),
        .o_source_f32(source_f32),.o_dest_f32(dest_f32),.o_imm(imm));
    // An odd specifier in a double position (the shared decode clears the register use of an illegal
    // encoding, so this only adds to its own illegal cases).
    assign odd_pair=(reads[0] && !source_f32 && instr[15]) || (reads[1] && instr[20]) ||
        (reads[2] && instr[27]) || (write_fp && !dest_f32 && instr[7]);
    always_comb begin
        dec=base;
        if(recognized)begin
            dec='0;dec.fp64=1;dec.legal=!illegal && !odd_pair;
            if(!odd_pair)begin
                dec.fp64_load=load_d;dec.fp64_store=store_d;
                dec.read_x_rs1=from_int||load_d||store_d;
                {dec.read_f_rs3,dec.read_f_rs2,dec.read_f_rs1}=reads;
                dec.write_f=write_fp;dec.write_x=write_int;
            end
            dec.fp64_op=op;dec.fp64_unsigned=!signed_int;dec.fp64_result_f32=dest_f32;
            dec.imm=imm;
            dec.rd=instr[11:7];dec.rs1=instr[19:15];dec.rs2=instr[24:20];dec.rs3=instr[31:27];
            dec.fp_rm=instr[14:12];
        end
        if(instr[6:0]==7'h73 && instr[31:20]>=1 && instr[31:20]<=3 &&
            instr[14:12]!=0 && instr[14:12]!=4)begin
            dec=base;dec.legal=1;dec.csr_fp=1;dec.write_x=1;dec.read_x_rs1=!instr[14];
        end
    end
endmodule
