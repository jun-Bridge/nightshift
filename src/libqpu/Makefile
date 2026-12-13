CC ?= cc
CFLAGS ?= -O2 -g
CFLAGS += -std=c17 -Wall -Wextra -Werror -fPIC -D_GNU_SOURCE -Iinclude -Isrc -idirafter compat
BUILD ?= build

SRC := src/error.c src/device.c src/bo.c src/csd.c src/joblist.c
OBJ := $(SRC:src/%.c=$(BUILD)/%.o)

.PHONY: all clean
all: $(BUILD)/libqpu.a $(BUILD)/libqpu.so

$(BUILD)/%.o: src/%.c include/qpu.h src/internal.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/libqpu.a: $(OBJ)
	$(AR) rcs $@ $^

$(BUILD)/libqpu.so: $(OBJ)
	$(CC) -shared -o $@ $^

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
