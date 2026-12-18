// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Single render thread, two frame arenas. A slot must be retired before
// touching any of its GPU-visible storage, including completed job headers.
typedef struct {
	int fd;
	void *tracking;
	uint8_t *slots[2];
	const uint8_t *code;
	uint32_t arenaSize, codeSize;
	uint64_t sequence, pending[11];
	unsigned submissions, reads, errorCode;
	bool failed;
} Mali7Manager;

typedef struct {
	void *ptr;
	uint32_t size, address;
	uint64_t flags;
} Mali7Import;
bool mali7_import(Mali7Manager *jm, int fd, uint32_t bytes, Mali7Import *imported);
int mali7_stream(Mali7Manager *jm);
bool mali7_filtered(Mali7Manager *jm, unsigned slot, uint32_t tilerOffset,
		uint32_t fragmentOffset, uint32_t post, uint32_t address, int stream, int *fd);
int mali7_fenced(Mali7Manager *jm, unsigned slot, uint32_t tilerOffset,
		uint32_t fragmentOffset, uint32_t address, int stream);
bool mali7_present(Mali7Manager *jm, unsigned slot, uint32_t tilerOffset,
		uint32_t fragmentOffset, uint32_t address);

bool mali7_open(Mali7Manager *jm);
bool mali7_allocate(Mali7Manager *jm, uint32_t arenaBytes, const void *program, uint32_t programBytes);
bool mali7_wait(Mali7Manager *jm, unsigned slot);
bool mali7_submit(Mali7Manager *jm, unsigned slot, uint32_t tilerOffset,
		uint32_t fragmentOffset, bool compressed, bool separate);
bool mali7_close(Mali7Manager *jm);

#ifdef __cplusplus
}
#endif
