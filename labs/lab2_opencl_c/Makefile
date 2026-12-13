# lab2: build the host programs against the OpenCL runtime of the selected configuration.
#   make -C labs/lab2_opencl_c            (or, from this directory, make)
SIMT := ../../toolchain/simt
FLAGS := $(shell $(SIMT) hostflags)

all: host solution/host solution/dot_host

%: %.c
	gcc -O2 -Wall $< $(FLAGS) -o $@

clean:
	rm -f host solution/host solution/dot_host
