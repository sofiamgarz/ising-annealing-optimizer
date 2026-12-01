CC ?= cc
CFLAGS := -std=c11 -O3 -Wall -Wextra -Werror -fPIC
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
    LIBNAME := libising.dylib
    LDFLAGS := -dynamiclib -lm
else
    LIBNAME := libising.so
    LDFLAGS := -shared -lm
endif

.PHONY: all test clean

all: $(LIBNAME)

$(LIBNAME): csrc/ising.c csrc/ising.h
	$(CC) $(CFLAGS) $(LDFLAGS) -o $(LIBNAME) csrc/ising.c

test_ising: csrc/test_ising.c csrc/ising.c csrc/ising.h
	$(CC) $(CFLAGS) -o test_ising csrc/test_ising.c csrc/ising.c -lm

test: all test_ising
	./test_ising

clean:
	rm -f $(LIBNAME) test_ising
