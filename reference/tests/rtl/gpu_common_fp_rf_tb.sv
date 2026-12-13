module GpuCommonFpRfTb #(
    parameter int PARTITIONS=2, SLICE_COUNT=3, BANKS=8, FLEN=32,
    parameter int BANK_READ_PORTS=3, BANK_WRITE_PORTS=1, COLLECTOR_SLOTS=4, WB_DEPTH=2,
    // The SPLIT_WRITES load channel (always on in the GPU top) writes other registers in the same cycles
    // as the result channel.
    parameter bit SPLIT_WRITES=0,
    // Temporal warps (lane l reads warp w+l/4): BEATS 2, and 4 (16-lane commands of four warps).
    parameter int BEATS=1,
    localparam int LANES=4, SL=LANES*BEATS, ITEMS=3*SL,
    localparam int WW=(SLICE_COUNT>1)?$clog2(SLICE_COUNT):1
);
    // FLEN 64 register pairs: every register is one 32-bit word (memory_ref). A pair write stores
    // data[63:32] to register rd|1; a pair command (cmd_pair, one beat's lanes) also returns the odd word
    // r|1 of each pair source (done_high beside done_values); an FSD store read returns both words.
    logic clk=0,rst_n=0;
    logic [PARTITIONS-1:0] cmd_valid='0,cmd_ready,done_valid,done_ready='0;
    logic [PARTITIONS-1:0][WW-1:0] cmd_warp='0;
    logic [PARTITIONS-1:0][SL-1:0] cmd_mask='0;
    logic [PARTITIONS-1:0][2:0] cmd_read_sources='0,cmd_pair='0;
    logic [PARTITIONS-1:0][4:0] cmd_rs1='0,cmd_rs2='0,cmd_rs3='0;
    logic [PARTITIONS-1:0][15:0] cmd_meta='0,done_meta;
    logic [PARTITIONS-1:0][ITEMS-1:0][31:0] done_values,done_high;
    logic [PARTITIONS-1:0] wb_valid='0,wb_ready,wb_idle,wb_pair='0;
    logic [PARTITIONS-1:0][LANES-1:0] wb_mask='0,ack_valid;
    logic [PARTITIONS-1:0][WW-1:0] wb_warp='0;
    logic [PARTITIONS-1:0][4:0] wb_rd='0;
    logic [PARTITIONS-1:0][LANES-1:0][FLEN-1:0] wb_data='0;
    logic [PARTITIONS-1:0][LANES-1:0][WW-1:0] ack_warp;
    logic [PARTITIONS-1:0][LANES-1:0][4:0] ack_rd;
    // SPLIT_WRITES load channel (idle unless SPLIT_WRITES).
    logic [PARTITIONS-1:0] lw_valid='0,lw_ready,lw_pair='0;
    logic [PARTITIONS-1:0][LANES-1:0] lw_mask='0,ack2_valid;
    logic [PARTITIONS-1:0][WW-1:0] lw_warp='0;
    logic [PARTITIONS-1:0][4:0] lw_rd='0;
    logic [PARTITIONS-1:0][LANES-1:0][FLEN-1:0] lw_data='0;
    logic [PARTITIONS-1:0][LANES-1:0][WW-1:0] ack2_warp;
    logic [PARTITIONS-1:0][LANES-1:0][4:0] ack2_rd;
    // The store-read port of the memory admission unit (FSW; sr_double: FSD).
    logic [PARTITIONS-1:0] sr_valid='0,sr_double='0,sr_ready,sr_done_valid,sr_done_ready='0;
    logic [PARTITIONS-1:0][WW-1:0] sr_warp='0;
    logic [PARTITIONS-1:0][4:0] sr_reg='0;
    logic [PARTITIONS-1:0][LANES-1:0] sr_mask='0;
    logic [PARTITIONS-1:0][LANES-1:0][FLEN-1:0] sr_data;
    GpuCommonFpRf #(.PARTITIONS(PARTITIONS),.SLICE_COUNT(SLICE_COUNT),.BANKS(BANKS),.FLEN(FLEN),
        .BANK_READ_PORTS(BANK_READ_PORTS),.BANK_WRITE_PORTS(BANK_WRITE_PORTS),.COLLECTOR_SLOTS(COLLECTOR_SLOTS),
        .WB_DEPTH(WB_DEPTH),.SPLIT_WRITES(SPLIT_WRITES),.BEATS(BEATS)) dut(.*);
    logic [31:0] memory_ref[PARTITIONS][SLICE_COUNT][LANES][32];
    logic [ITEMS-1:0][31:0] expected[PARTITIONS][1024],expected_high[PARTITIONS][1024];
    logic [ITEMS-1:0] check_high[PARTITIONS][1024];
    bit live[PARTITIONS][1024];
    // Writes enqueued and not yet acknowledged, per partition, lane, channel and register (warp*32+rd).
    int outstanding[PARTITIONS][LANES][2][1024];
    int enqueued[PARTITIONS][LANES][2],acked[PARTITIONS][LANES][2],committed[PARTITIONS][LANES][2];
    logic [PARTITIONS-1:0] lw_fire,sr_fire;
    int accepted[PARTITIONS],completed[PARTITIONS];
    bit held[PARTITIONS];
    logic [15:0] held_meta[PARTITIONS];
    logic [ITEMS-1:0][31:0] held_values[PARTITIONS],held_high[PARTITIONS];
    // Store reads: one outstanding per partition, its expected data.
    bit sr_live[PARTITIONS];
    logic [LANES-1:0][63:0] sr_expected[PARTITIONS];
    logic [LANES-1:0] sr_lanes[PARTITIONS];
    bit sr_pair_q[PARTITIONS];
    int sr_reads,pair_items,pair_writes,pair_store_reads;
    logic [PARTITIONS-1:0] cmd_fire,wb_fire;
    int ticks=0,blocked_writes=0;
    task automatic record_write(input int p,l,c,w,r,input logic [31:0] value);
        int key;key=w*32+r;
        assert(outstanding[p][l][c][key]==0)else $fatal(1,"Test wrote a register with a write pending");
        outstanding[p][l][c][key]++;enqueued[p][l][c]++;memory_ref[p][w][l][r]=value;
    endtask
    task automatic record_ack(input int p,l,c,w,r);
        int key;key=w*32+r;
        assert(acked[p][l][c]<committed[p][l][c])
            else $fatal(1,"GPU common RF acknowledgement before a commit p=%0d lane=%0d channel=%0d",p,l,c);
        assert(outstanding[p][l][c][key]>0)
            else $fatal(1,"GPU common RF bad acknowledgement metadata p=%0d lane=%0d channel=%0d warp=%0d rd=%0d",p,l,c,w,r);
        outstanding[p][l][c][key]--;acked[p][l][c]++;
    endtask
    task automatic tick;
        #5;
        cmd_fire=cmd_valid&cmd_ready;wb_fire=wb_valid&wb_ready;lw_fire=lw_valid&lw_ready;sr_fire=sr_valid&sr_ready;
        if(rst_n)begin
            for(int p=0;p<PARTITIONS;p++)begin
                if(held[p])assert(done_valid[p]&&done_meta[p]==held_meta[p]&&done_values[p]===held_values[p]&&
                    done_high[p]===held_high[p])
                    else $fatal(1,"GPU common RF completion changed under backpressure");
                held[p]=done_valid[p]&&!done_ready[p];held_meta[p]=done_meta[p];held_values[p]=done_values[p];
                held_high[p]=done_high[p];
                if(done_valid[p])begin
                    assert(int'(done_meta[p])<1024&&live[p][int'(done_meta[p])])
                        else $fatal(1,"GPU common RF unexpected group p=%0d tag=%0d",p,done_meta[p]);
                    assert(done_values[p]===expected[p][int'(done_meta[p])])
                        else $fatal(1,"GPU common RF wrong operands p=%0d tag=%0d",p,done_meta[p]);
                    for(int i=0;i<ITEMS;i++)if(check_high[p][int'(done_meta[p])][i])
                        assert(done_high[p][i]===expected_high[p][int'(done_meta[p])][i])
                            else $fatal(1,"GPU common RF wrong odd word p=%0d tag=%0d item=%0d got=%h expected=%h",
                                p,done_meta[p],i,done_high[p][i],expected_high[p][int'(done_meta[p])][i]);
                    if(done_ready[p])begin live[p][int'(done_meta[p])]=0;completed[p]++;end
                end
                if(cmd_fire[p])begin
                    int tag;tag=int'(cmd_meta[p]);
                    if($test$plusargs("trace_cmd"))$display("cmd p=%0d tag=%0d warp=%0d mask=%b sources=%b pair=%b rs=%0d/%0d/%0d",
                        p,tag,cmd_warp[p],cmd_mask[p],cmd_read_sources[p],cmd_pair[p],cmd_rs1[p],cmd_rs2[p],cmd_rs3[p]);
                    assert(!live[p][tag])else $fatal(1,"Test reused live group tag");
                    live[p][tag]=1;expected[p][tag]='0;expected_high[p][tag]='0;check_high[p][tag]='0;accepted[p]++;
                    for(int s=0;s<3;s++)for(int l=0;l<SL;l++)begin
                        int r,w,j,partner;
                        r=(s==0)?int'(cmd_rs1[p]):((s==1)?int'(cmd_rs2[p]):int'(cmd_rs3[p]));
                        j=l/LANES;w=int'(cmd_warp[p])+j;partner=(j^1)*LANES+l%LANES;
                        if(cmd_read_sources[p][s]&&cmd_mask[p][l])begin
                            expected[p][tag][s*SL+l]=memory_ref[p][w][l%LANES][r];
                            if(cmd_pair[p][s])begin
                                expected_high[p][tag][s*SL+l]=memory_ref[p][w][l%LANES][r|1];
                                check_high[p][tag][s*SL+l]=1;pair_items++;
                            end
                        end else if(FLEN==64&&BEATS>1&&cmd_pair[p][s]&&cmd_mask[p][partner])
                            // The partner beat's item holds the odd word of the presented beat's pair.
                            expected[p][tag][s*SL+l]=memory_ref[p][int'(cmd_warp[p])+(j^1)][l%LANES][r|1];
                    end
                end
                // Store reads.
                if(sr_done_valid[p])begin
                    assert(sr_live[p])else $fatal(1,"GPU common RF unexpected store read p=%0d",p);
                    for(int l=0;l<LANES;l++)if(sr_lanes[p][l])
                        assert(sr_data[p][l][31:0]===sr_expected[p][l][31:0]&&
                               (!sr_pair_q[p]||FLEN==32||sr_data[p][l][FLEN-1-:32]===sr_expected[p][l][63:32]))
                            else $fatal(1,"GPU common RF wrong store read p=%0d lane=%0d got=%h expected=%h",
                                p,l,sr_data[p][l],sr_expected[p][l]);
                    if(sr_done_ready[p])begin sr_live[p]=0;sr_reads++;end
                end
                if(sr_fire[p])begin
                    assert(!sr_live[p])else $fatal(1,"GPU common RF accepted a second store read");
                    sr_live[p]=1;sr_lanes[p]=sr_mask[p];sr_pair_q[p]=sr_double[p];
                    if(sr_double[p])pair_store_reads++;
                    for(int l=0;l<LANES;l++)
                        sr_expected[p][l]={memory_ref[p][sr_warp[p]][l][sr_reg[p]|1],memory_ref[p][sr_warp[p]][l][sr_reg[p]]};
                end
                if(wb_valid[p]&&!wb_ready[p])blocked_writes++;
                for(int l=0;l<LANES;l++)begin
                    if(wb_fire[p]&&wb_mask[p][l])begin
                        record_write(p,l,0,int'(wb_warp[p]),int'(wb_rd[p]),wb_data[p][l][31:0]);
                        if(FLEN==64&&wb_pair[p])begin
                            record_write(p,l,0,int'(wb_warp[p]),int'(wb_rd[p])|1,wb_data[p][l][FLEN-1-:32]);pair_writes++;
                        end
                    end
                    if(lw_fire[p]&&lw_mask[p][l])begin
                        record_write(p,l,1,int'(lw_warp[p]),int'(lw_rd[p]),lw_data[p][l][31:0]);
                        if(FLEN==64&&lw_pair[p])begin
                            record_write(p,l,1,int'(lw_warp[p]),int'(lw_rd[p])|1,lw_data[p][l][FLEN-1-:32]);pair_writes++;
                        end
                    end
                    if(ack_valid[p][l])record_ack(p,l,0,int'(ack_warp[p][l]),int'(ack_rd[p][l]));
                    if(ack2_valid[p][l])begin
                        assert(SPLIT_WRITES)else $fatal(1,"GPU common RF load acknowledgement without the load channel");
                        record_ack(p,l,1,int'(ack2_warp[p][l]),int'(ack2_rd[p][l]));
                    end
                    // Result channel port p*LANES+l, load channel port PARTITIONS*LANES+p*LANES+l (each also
                    // carries its channel's odd words at FLEN 64).
                    if(dut.wr_valid[p*LANES+l]&&dut.wr_ready[p*LANES+l])committed[p][l][0]++;
                    if(SPLIT_WRITES)
                        if(dut.wr_valid[PARTITIONS*LANES+p*LANES+l]&&
                           dut.wr_ready[PARTITIONS*LANES+p*LANES+l])committed[p][l][1]++;
                end
                if(wb_idle[p])for(int l=0;l<LANES;l++)
                    assert((acked[p][l][0]==enqueued[p][l][0]||wb_fire[p])&&(acked[p][l][1]==enqueued[p][l][1]||lw_fire[p]))
                    else $fatal(1,"GPU common RF idle before write acknowledgement");
            end
        end
        clk=1;#5;clk=0;cmd_valid&=~cmd_fire;wb_valid&=~wb_fire;lw_valid&=~lw_fire;sr_valid&=~sr_fire;ticks++;
        assert(ticks<60000)else $fatal(1,"GPU common RF watchdog");
    endtask
    task automatic drain_writes;
        while((|wb_valid)||(|lw_valid)||!(&wb_idle))tick();
    endtask
    // Masks of the partial-mask phases: the historical patterns for BEATS 1 and 2; with BEATS 4 the
    // pattern is repeated in a rotating later beat, so the lanes of every beat are exercised.
    function automatic logic [SL-1:0] spread(input logic [SL-1:0] m,input int t);
        if(BEATS<=2)return m;
        return m|(m<<(LANES*(1+t%(BEATS-1))));
    endfunction
    // The lanes of one beat (an unsigned lane mask placed at beat j).
    function automatic logic [SL-1:0] beat_lanes(input logic [LANES-1:0] lanes,input int j);
        logic [SL-1:0] m;m='0;m[j*LANES+:LANES]=lanes;return m;
    endfunction
    // A read command of warp w (a multiple of BEATS: warps w .. w+BEATS-1).
    task automatic prepare_read(input int p,tag,w,r,input logic[2:0] sources,input logic[SL-1:0] mask,
                                input logic[2:0] pair='0);
        cmd_valid[p]=1;cmd_meta[p]=16'(tag);cmd_warp[p]=WW'(w);
        cmd_rs1[p]=5'(r);cmd_rs2[p]=5'((r+8)%32);cmd_rs3[p]=5'((r+20)%32);
        cmd_read_sources[p]=sources;cmd_mask[p]=mask;cmd_pair[p]=pair&sources;
    endtask
    function automatic logic [63:0] value(input int p,w,l,r,k);
        logic [31:0] lo,hi;
        lo=32'(p*65536+w*4096+l*64+r+k*7);hi=32'(p*7+w*3+l*5+r+k);
        return 64'hf012abcd12300000+{hi,lo};
    endfunction
    initial begin
        for(int p=0;p<PARTITIONS;p++)begin
            accepted[p]=0;completed[p]=0;held[p]=0;sr_live[p]=0;
            for(int t=0;t<1024;t++)live[p][t]=0;
            for(int l=0;l<LANES;l++)begin
                for(int c=0;c<2;c++)begin
                    enqueued[p][l][c]=0;acked[p][l][c]=0;committed[p][l][c]=0;
                    for(int k=0;k<1024;k++)outstanding[p][l][c][k]=0;
                end
                for(int w=0;w<SLICE_COUNT;w++)for(int r=0;r<32;r++)memory_ref[p][w][l][r]=0;
            end
        end
        sr_reads=0;pair_items=0;pair_writes=0;pair_store_reads=0;
        tick();tick();rst_n=1;tick();
        if($test$plusargs("bad_read_warp"))begin
            cmd_valid[0]=1;cmd_warp[0]=WW'(SLICE_COUNT);tick();$fatal(1,"Bad GPU read warp escaped");
        end
        if($test$plusargs("bad_write_warp"))begin
            wb_valid[0]=1;wb_warp[0]=WW'(SLICE_COUNT);tick();$fatal(1,"Bad GPU write warp escaped");
        end
        // FLEN 64 negative controls of the pair ordering checks (g_pair_checks): a read admitted in the cycle
        // a write of its word enters; a pair read of an odd word with a write of it pending; a pair write
        // whose odd word has an admitted read pending; a pair command with lanes in both beats of a pair.
        if($test$plusargs("read_beside_write"))begin
            wb_valid[0]=1;wb_mask[0]='1;wb_warp[0]='0;wb_rd[0]=5'd4;
            prepare_read(0,1,0,4,3'b001,'1);tick();tick();
            $fatal(1,"GPU read beside a write of its word escaped");
        end
        if($test$plusargs("pair_read_beside_write"))begin
            wb_valid[0]=1;wb_mask[0]='1;wb_warp[0]='0;wb_rd[0]=5'd5;
            prepare_read(0,1,0,4,3'b001,beat_lanes('1,0),3'b001);tick();tick();
            $fatal(1,"GPU pair read beside a write of its odd word escaped");
        end
        if($test$plusargs("pair_write_beside_read"))begin
            prepare_read(0,1,0,5,3'b001,SL'('1));
            wb_valid[0]=1;wb_mask[0]='1;wb_warp[0]='0;wb_rd[0]=5'd4;wb_pair[0]=1;tick();tick();
            $fatal(1,"GPU pair write beside a read of its odd word escaped");
        end
        if($test$plusargs("bad_pair_beats"))begin
            prepare_read(0,1,0,4,3'b001,'1,3'b001);tick();tick();
            $fatal(1,"GPU pair command of two beats escaped");
        end
        // Full architectural capacity, including writable f0 and every warp.
        // Concurrent partition bursts stress atomic group admission at B<P.
        // SPLIT_WRITES: odd registers through the load channel, offered in the same cycle as the even
        // register of the result channel.
        for(int w=0;w<SLICE_COUNT;w++)for(int r=0;r<32;r+=(SPLIT_WRITES?2:1))begin
            for(int p=0;p<PARTITIONS;p++)begin
                wb_valid[p]=1;wb_mask[p]='1;wb_warp[p]=WW'(w);wb_rd[p]=5'(r);
                for(int l=0;l<LANES;l++)wb_data[p][l]=FLEN'(value(p,w,l,r,0));
                if(SPLIT_WRITES)begin
                    lw_valid[p]=1;lw_mask[p]='1;lw_warp[p]=WW'(w);lw_rd[p]=5'(r+1);
                    for(int l=0;l<LANES;l++)lw_data[p][l]=FLEN'(value(p,w,l,r,1)^64'h5a5a3c3c00000001);
                end
            end
            while((|wb_valid)||(|lw_valid))tick();
        end
        drain_writes();
        // FLEN 64: pair writes of every even register on the result channel and, in the same cycles, on the
        // load channel (registers 16 apart), so the odd-word FIFOs of both channels share their ingresses.
        if(FLEN==64)begin
            for(int w=0;w<SLICE_COUNT;w++)for(int r=0;r<16;r+=2)begin
                for(int p=0;p<PARTITIONS;p++)begin
                    wb_valid[p]=1;wb_mask[p]='1;wb_warp[p]=WW'(w);wb_rd[p]=5'(r);wb_pair[p]=1;
                    for(int l=0;l<LANES;l++)wb_data[p][l]=FLEN'(value(p,w,l,r,2));
                    if(SPLIT_WRITES)begin
                        lw_valid[p]=1;lw_mask[p]='1;lw_warp[p]=WW'(w);lw_rd[p]=5'(r+16);lw_pair[p]=1;
                        for(int l=0;l<LANES;l++)lw_data[p][l]=FLEN'(value(p,w,l,r,3));
                    end
                end
                while((|wb_valid)||(|lw_valid))tick();
                // One channel: the other half of the registers right after.
                if(!SPLIT_WRITES)begin
                    for(int p=0;p<PARTITIONS;p++)begin
                        wb_valid[p]=1;wb_rd[p]=5'(r+16);
                        for(int l=0;l<LANES;l++)wb_data[p][l]=FLEN'(value(p,w,l,r,3));
                    end
                    while(|wb_valid)tick();
                end
            end
            wb_pair='0;lw_pair='0;
            drain_writes();
        end
        // Partial masks leave inactive lanes unchanged; zero masks commit no word (FLEN 64: every
        // other one a pair write; drained in between, as a pair and the next write may share a word).
        for(int k=0;k<16;k++)begin
            for(int p=0;p<PARTITIONS;p++)begin
                wb_valid[p]=1;wb_mask[p]=LANES'(k);wb_warp[p]=WW'(k%SLICE_COUNT);wb_rd[p]=5'(k);
                wb_pair[p]=FLEN==64&&k%2==0;
                for(int l=0;l<LANES;l++)wb_data[p][l]=FLEN'(value(p,k,l,k,4));
                if(SPLIT_WRITES)begin
                    lw_valid[p]=1;lw_mask[p]=~LANES'(k);lw_warp[p]=WW'(k%SLICE_COUNT);lw_rd[p]=5'(k+16);
                    lw_pair[p]=FLEN==64&&k%4==0;
                    for(int l=0;l<LANES;l++)lw_data[p][l]=FLEN'(value(p,k,l,k,5));
                end
            end
            while((|wb_valid)||(|lw_valid))tick();
            if(FLEN==64)drain_writes();
        end
        wb_pair='0;lw_pair='0;
        drain_writes();done_ready='1;sr_done_ready='1;
        for(int w=0;w<SLICE_COUNT;w+=BEATS)for(int r=0;r<32;r++)begin
            for(int p=0;p<PARTITIONS;p++)prepare_read(p,w*32+r,w,r,3'b111,'1);
            while(|cmd_valid)tick();
        end
        for(int p=0;p<PARTITIONS;p++)while(accepted[p]!=completed[p])tick();
        // FLEN 64: pair commands (one beat's lanes, every source a pair or a mix) of every even register
        // and beat, then partial masks beside ordinary commands of the other partitions' collectors.
        if(FLEN==64)begin
            for(int w=0;w<SLICE_COUNT;w+=BEATS)for(int j=0;j<BEATS;j++)for(int r=0;r<32;r+=2)begin
                for(int p=0;p<PARTITIONS;p++)
                    prepare_read(p,400+(w/BEATS*BEATS+j)*16+r/2,w,r,3'b111,beat_lanes('1,j),
                                 (r%6==2) ? 3'b101 : 3'b111);
                while(|cmd_valid)tick();
            end
            for(int p=0;p<PARTITIONS;p++)while(accepted[p]!=completed[p])tick();
            for(int t=0;t<24;t++)begin
                for(int p=0;p<PARTITIONS;p++)begin
                    if((t+p)%2==0)prepare_read(p,900+t,(t*BEATS)%SLICE_COUNT,(2*t)%32,3'((t+3)%8),
                                               beat_lanes(LANES'(t%16),t%BEATS),3'((t+5)%8));
                    else prepare_read(p,900+t,(t*BEATS)%SLICE_COUNT,t,3'((t+3)%8),spread(SL'(t*5),t));
                end
                while(|cmd_valid)tick();
                for(int p=0;p<PARTITIONS;p++)while(accepted[p]!=completed[p])tick();
            end
            assert(pair_items>0&&pair_writes>0)
                else $fatal(1,"GPU common RF pairs not exercised (items %0d writes %0d)",pair_items,pair_writes);
        end
        // Store reads (FSW; FLEN 64 also FSD pairs), partial masks, beside ordinary commands.
        for(int t=0;t<2*SLICE_COUNT*8;t++)begin
            for(int p=0;p<PARTITIONS;p++)begin
                sr_valid[p]=1;sr_warp[p]=WW'(t%SLICE_COUNT);sr_double[p]=FLEN==64&&t%2==0;
                sr_reg[p]=sr_double[p] ? 5'((t*6)%32) : 5'((t*3)%32);
                sr_mask[p]=(t%5==0) ? LANES'(t) : '1;
                prepare_read(p,980+(t%40),(t*BEATS)%SLICE_COUNT,t%32,3'b011,spread(SL'(t*3),t));
            end
            while((|sr_valid)||(|cmd_valid))tick();
            for(int p=0;p<PARTITIONS;p++)while(sr_live[p]||accepted[p]!=completed[p])tick();
        end
        // One partition's blocked completion must not block another collector.
        done_ready='0;
        for(int t=0;t<COLLECTOR_SLOTS;t++)begin
            for(int p=0;p<PARTITIONS;p++)prepare_read(p,200+t,(t*BEATS)%SLICE_COUNT,t,3'(t%8),spread(SL'(t%16),t));
            while(|cmd_valid)tick();
        end
        repeat(80)tick();assert(cmd_ready=='0&&done_valid=='1)
            else $fatal(1,"GPU common RF collector slot capacity not enforced");
        for(int p=1;p<PARTITIONS;p++)done_ready[p]=1;
        if(PARTITIONS>1)begin
            int completed0;completed0=completed[0];
            for(int t=0;t<32;t++)begin
                for(int p=1;p<PARTITIONS;p++)prepare_read(p,300+t,(t*BEATS)%SLICE_COUNT,t,3'(t%8),spread(SL'(t%16),t));
                while(|cmd_valid)tick();
            end
            for(int p=1;p<PARTITIONS;p++)while(completed[p]!=accepted[p])tick();
            assert(completed[0]==completed0 && done_valid[0]&&!cmd_ready[0])
                else $fatal(1,"GPU common RF partition isolation failed");
        end
        done_ready='1;
        for(int p=0;p<PARTITIONS;p++)while(completed[p]!=accepted[p])tick();
        assert(&wb_idle)else $fatal(1,"GPU common RF writes not drained");
        for(int p=0;p<PARTITIONS;p++)for(int l=0;l<LANES;l++)for(int c=0;c<2;c++)
            assert(acked[p][l][c]==enqueued[p][l][c])else $fatal(1,"GPU common RF write without acknowledgement");
        if(BANKS*BANK_WRITE_PORTS<PARTITIONS*LANES)assert(blocked_writes>0)
            else $fatal(1,"GPU common RF conflict case did not exercise write backpressure");
        if(SPLIT_WRITES)for(int p=0;p<PARTITIONS;p++)for(int l=0;l<LANES;l++)
            assert(enqueued[p][l][1]>0)else $fatal(1,"GPU common RF load channel not exercised");
        assert(sr_reads>0&&(FLEN==32||pair_store_reads>0))else $fatal(1,"GPU common RF store reads not exercised");
        $display("PASS GPU common FP RF flen=%0d partitions=%0d warps=%0d banks=%0d slots=%0d wb_depth=%0d split=%0d beats=%0d blocked_writes=%0d pair_items=%0d pair_writes=%0d store_reads=%0d pair_store_reads=%0d cycles=%0d",
            FLEN,PARTITIONS,SLICE_COUNT,BANKS,COLLECTOR_SLOTS,WB_DEPTH,SPLIT_WRITES,BEATS,blocked_writes,pair_items,
            pair_writes,sr_reads,pair_store_reads,ticks);
        $finish;
    end
endmodule
