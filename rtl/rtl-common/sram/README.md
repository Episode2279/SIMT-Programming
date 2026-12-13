# SRAM leaf arrays

Every storage array that may become an SRAM macro in synthesis is the whole content of a leaf
module whose name ends in `Sram`. These modules are vendor-neutral behavioural models (no
technology cells). Each carries all of its ports, write enables and write masks on its boundary, so
a synthesis flow can black-box exactly these modules and substitute a macro, a macro composition
(replication, time multiplexing) or an area model, without changing the rest of the design. The
registry [tools/lib/sram_arrays.py](../../tools/lib/sram_arrays.py) lists them with the shape of an
instance (words, bits, read and write ports, write-mask granularity, synchronous or combinational
read) as a function of its parameters, and whether the main synthesis flow makes the module a
macro (`default_macro`); `tests/assumption1/test_sram_arrays.py` checks the registry against the
RTL.

| Module | File | Ports | Read | Users | Macro in the main flow |
| --- | --- | --- | --- | --- | --- |
| `CommonIcacheSram` | `../icache/CommonIcacheSram.sv` | one read/write port | registered, held | instruction-cache data | yes |
| `Common_dcacheSram` | `../dcache/CommonDcacheSram.sv` | one read/write port, byte strobes | registered, held | data-cache data | yes |
| `CommonCacheTagSram` | `CommonCacheTagSram.sv` | one read port, one write port with a per-way mask | combinational (same cycle) | instruction- and data-cache tags | no (flip-flops) |
| `Common_tcdmSram` | `../tcdm/CommonTcdmSram.sv` | one read/write port, byte strobes | registered, held | TCDM banks | yes |

The macros of the main flow are the three single-port arrays with a registered read. A
combinational-read array cannot be implemented by a synchronous macro without moving its read
address one cycle earlier, which would change the pipeline. The cache tags are such an array (and
have separate read and write ports), so the main flow synthesizes them as flip-flops; they remain a
leaf module and can be black-boxed with an area model in a comparison run, like register-file
arrays. FIFOs and other small buffers (result FIFOs, FREP bodies, SSR buffers, DMA trackers) stay
flip-flops and are not `Sram` modules.
