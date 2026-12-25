// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Cocoa <i@uwucocoa.moe>
// Comprehensive unit, security/fuzz, and integration tests for N1-N4:
//   N1: Direct-to-WebAssembly.Memory streaming & OPFS snapshot restore
//   N2: KWSNAP3 4 KiB page granularity + bounded LZ4 block compression
//   N3: Zero-probe lazy HttpBase / DistroDisk / HttpDiskSpec open
//   N4: Overlapping worker disk/snapshot open with Wasm compile + SMP CPU pre-warming

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

import { BaseDisk, CowDisk, HttpBase, SparseBase, ZeroBase, type OverlayStore } from "../js/core/block.ts";
import { coreDevices } from "../js/core/devices.ts";
import { DistroDisk, openDistro } from "../js/core/distro.ts";
import { createKernelOn } from "../js/core/create-kernel.ts";
import { ConsoleRing, newConsoleRing } from "../js/core/console-ring.ts";
import { GO_FAILED, GO_READY_INIT, GO_RUN, GO_WAIT_INIT, runCpu, type CpuInit, type CpuMessage } from "../js/core/cpu.ts";
import type { Fs } from "../js/core/fs.ts";
import { Kernel } from "../js/core/kernel.ts";
import { LZ4_MAX_BLOCK_BYTES, lz4CompressBlock, lz4DecompressBlock, lz4DecompressBlockJs } from "../js/core/lz4.ts";
import { MemoryFs } from "../js/core/memfs.ts";
import { decodeHeader, encodeHeaderSlot, type OpfsSyncFile } from "../js/core/opfs-disk.ts";
import {
	decodeSnapshot, encodeSnapshot, isSnapshotSource, openSnapshotSource, parseSnapshotHeader, restoreSnapshotMemory,
	snapshotDiskMismatch, type KernelSnapshot,
} from "../js/core/snapshot.ts";
import { serveKernel } from "../js/core/worker-serve.ts";
import type { FromWorker, ToWorker, WorkerEndpoint } from "../js/core/worker-protocol.ts";
import { createKernel, loadKernelModule } from "../js/node.ts";
import { FileDisk, openDistroDisk as openNodeDistroDisk } from "../js/node/disk.ts";
import { nodePlatform } from "../js/node/platform.ts";
import { webDevices } from "../js/web/devices.ts";
import { openDataDisk, openDistroDisk as openWebDistroDisk, openHttpDisk } from "../js/web/disk.ts";

const PAGE = 4096;
const CHUNK = 65536;
const DIST_WASM = path.resolve(import.meta.dirname, "../dist/unkernel.wasm");

const sha256Hex = (buf: Uint8Array): string => createHash("sha256").update(buf).digest("hex");

function makePrng(seed: number): () => number {
	let x = seed >>> 0;
	return () => {
		x ^= x << 13;
		x ^= x >>> 17;
		x ^= x << 5;
		return x >>> 0;
	};
}

function makeFakeSnapshot(memoryBytes = 4 * CHUNK): KernelSnapshot {
	const memory = new Uint8Array(memoryBytes);
	const rnd = makePrng(0x12345678);
	// Chunk 0: only 2 of its 16 pages non-zero (tests 4 KiB zero-page savings!)
	for (let i = 0; i < PAGE; i++) memory[i] = (i * 13 + 7) & 0xff; // page 0 (compressible)
	for (let i = 0; i < PAGE; i++) memory[5 * PAGE + i] = (i & 3) === 0 ? 0xaa : 0x00; // page 5 (highly compressible)
	// Chunk 1: completely zero!
	// Chunk 2: page 32 incompressible random, page 33 RLE zeros + tail, page 47 patterned
	for (let i = 0; i < PAGE; i++) memory[2 * CHUNK + i] = rnd() & 0xff;
	memory[2 * CHUNK + PAGE + 4095] = 0x5a;
	for (let i = 0; i < PAGE; i++) memory[2 * CHUNK + 15 * PAGE + i] = ((i >>> 4) ^ 0x3c) & 0xff;
	// Chunk 3: 16 contiguous non-zero pages (tests full 64 KiB LZ4 batch + coalesced scatter)
	for (let p = 0; p < 16; p++) {
		const base = 3 * CHUNK + p * PAGE;
		for (let i = 0; i < PAGE; i++) memory[base + i] = ((p * 37 + (i % 29)) & 0xff);
	}
	return {
		version: 1,
		fingerprint: "Linux version 7.3.8-test",
		cpus: 4,
		memory64: false,
		memory,
		freeBytes: CHUNK + 14 * PAGE,
		monotonicMs: 12345.678,
		consoleSize: (40 << 16) | 120,
		input: new TextEncoder().encode("echo hi\n"),
		disks: [],
		devices: { vsock: { guestCid: 3, rxMax: 32448 } },
		ttys: [{ id: "sess-1", pid: 42, pts: 0, cols: 120, rows: 40 }],
	};
}

/** In-memory mock FileSystemSyncAccessHandle for OPFS testing on Node. */
function mockOpfsSyncFile(data: Uint8Array): { file: OpfsSyncFile; reads: () => number; closed: () => boolean } {
	let reads = 0;
	let closed = false;
	const file: OpfsSyncFile = {
		getSize: () => data.byteLength,
		read(buf, opts) {
			if (closed) throw new Error("handle closed");
			reads++;
			const at = opts?.at ?? 0;
			if (at >= data.byteLength) return 0;
			const n = Math.min(buf.byteLength, data.byteLength - at);
			buf.set(data.subarray(at, at + n), 0);
			return n;
		},
		write() { throw new Error("read-only"); },
		flush() {},
		close() { closed = true; },
	};
	return { file, reads: () => reads, closed: () => closed };
}

function chunkedStream(data: Uint8Array, sizes: number[]): ReadableStream<Uint8Array> {
	let pos = 0;
	let idx = 0;
	return new ReadableStream<Uint8Array>({
		pull(controller) {
			if (pos >= data.byteLength) {
				controller.close();
				return;
			}
			const sz = sizes[idx++ % sizes.length]!;
			const end = Math.min(data.byteLength, pos + sz);
			controller.enqueue(data.slice(pos, end));
			pos = end;
		},
	});
}

async function startRangeServer(img: Uint8Array, opts: {
	etag?: () => string;
	reportedTotal?: () => number;
	delayMs?: number;
} = {}) {
	let requests = 0;
	const ranges: Array<[number, number]> = [];
	const srv = http.createServer(async (req, res) => {
		requests++;
		if (opts.delayMs) await new Promise((r) => setTimeout(r, opts.delayMs));
		const rh = req.headers.range;
		const m = typeof rh === "string" ? /^bytes=(\d+)-(\d+)$/.exec(rh) : null;
		const total = opts.reportedTotal ? opts.reportedTotal() : img.byteLength;
		const etag = opts.etag ? opts.etag() : '"v1"';
		if (!m) {
			res.writeHead(200, { "content-length": String(img.byteLength), ...(etag ? { etag } : {}) });
			res.end(img);
			return;
		}
		const start = Number(m[1]), end = Math.min(Number(m[2]), img.byteLength - 1);
		ranges.push([start, end + 1]);
		const slice = img.subarray(start, end + 1);
		res.writeHead(206, {
			"content-range": `bytes ${start}-${start + slice.byteLength - 1}/${total}`,
			"content-length": String(slice.byteLength),
			...(etag ? { etag } : {}),
		});
		res.end(slice);
	});
	await new Promise<void>((r) => srv.listen(0, "127.0.0.1", r));
	const { port } = srv.address() as AddressInfo;
	return {
		url: `http://127.0.0.1:${port}/asset.bin`,
		get requests() { return requests; },
		ranges,
		close: () => new Promise<void>((r) => srv.close(() => r())),
	};
}

// ===========================================================================
// N2: LZ4 block codec roundtrip, differential (Wasm vs JS), and fuzz/bounds
// ===========================================================================

test("N2 LZ4: roundtrips edge patterns and matches between Wasm and JS decoders", () => {
	const rnd = makePrng(0xabcdef01);
	const cases: Array<{ name: string; data: Uint8Array }> = [
		{ name: "empty", data: new Uint8Array(0) },
		{ name: "1-byte", data: Uint8Array.of(42) },
		{ name: "all-zero 4K", data: new Uint8Array(PAGE) },
		{ name: "all-zero 64K", data: new Uint8Array(LZ4_MAX_BLOCK_BYTES) },
		{ name: "RLE period 1 (0xaa)", data: new Uint8Array(8192).fill(0xaa) },
		{ name: "overlap period 2", data: Uint8Array.from({ length: 4096 }, (_, i) => i % 2 === 0 ? 0x12 : 0x34) },
		{ name: "overlap period 3", data: Uint8Array.from({ length: 4096 }, (_, i) => (i % 3) + 10) },
		{ name: "overlap period 5", data: Uint8Array.from({ length: 4096 }, (_, i) => (i % 5) + 20) },
		{ name: "overlap period 7", data: Uint8Array.from({ length: 4096 }, (_, i) => (i % 7) + 30) },
		{ name: "overlap period 8", data: Uint8Array.from({ length: 4096 }, (_, i) => (i % 8) + 40) },
		{ name: "long literal + match", data: (() => {
			const b = new Uint8Array(12000);
			for (let i = 0; i < 1500; i++) b[i] = rnd() & 0xff;
			b.set(b.subarray(0, 1500), 1500);
			b.fill(0x77, 3000, 9000);
			for (let i = 9000; i < 12000; i++) b[i] = rnd() & 0xff;
			return b;
		})() },
		{ name: "max distance 65535", data: (() => {
			const b = new Uint8Array(LZ4_MAX_BLOCK_BYTES);
			for (let i = 0; i < b.length; i++) b[i] = rnd() & 0xff;
			b.set(b.subarray(0, 20), 65500);
			return b;
		})() },
	];

	const comp = new Uint8Array(LZ4_MAX_BLOCK_BYTES + 1024);
	for (const { name, data } of cases) {
		const n = lz4CompressBlock(data, comp);
		assert.ok(n > 0, `${name}: expected compressed size > 0`);
		// Place output inside a larger buffer with canary guard bytes before and after!
		const pad = 64;
		const outWasm = new Uint8Array(pad + data.length + pad).fill(0xfe);
		const outJs = new Uint8Array(pad + data.length + pad).fill(0xfe);
		lz4DecompressBlock(comp, 0, n, outWasm, pad, data.length);
		lz4DecompressBlockJs(comp, 0, n, outJs, pad, data.length);
		assert.deepEqual(outWasm.subarray(pad, pad + data.length), data, `${name}: Wasm mismatch`);
		assert.deepEqual(outJs.subarray(pad, pad + data.length), data, `${name}: JS mismatch`);
		// Guard canaries MUST be untouched
		for (let i = 0; i < pad; i++) {
			assert.equal(outWasm[i], 0xfe, `${name}: Wasm wrote before dstOff`);
			assert.equal(outWasm[pad + data.length + i], 0xfe, `${name}: Wasm wrote past dEnd`);
			assert.equal(outJs[i], 0xfe, `${name}: JS wrote before dstOff`);
			assert.equal(outJs[pad + data.length + i], 0xfe, `${name}: JS wrote past dEnd`);
		}
	}

	// Random incompressible 4 KiB block must return -1 when dst is strictly smaller than src
	const random4k = Uint8Array.from({ length: PAGE }, () => rnd() & 0xff);
	assert.equal(lz4CompressBlock(random4k, new Uint8Array(PAGE - 1)), -1);
});

test("N2 LZ4 security: rejects corrupted/malicious streams without OOB writes in both Wasm and JS", () => {
	const badInputs: Array<{ name: string; src: Uint8Array; expectedLen: number }> = [
		{ name: "empty input for non-empty output", src: new Uint8Array(0), expectedLen: 16 },
		{ name: "truncated literal length continuation", src: Uint8Array.of(0xf0, 0xff), expectedLen: 1024 },
		{ name: "literal length overflow", src: new Uint8Array([0xf0, ...new Array(20).fill(0xff), 0x00]), expectedLen: 64 },
		{ name: "truncated literal bytes", src: Uint8Array.of(0x50, 1, 2, 3), expectedLen: 16 },
		{ name: "literal write overflow", src: Uint8Array.of(0x80, 1, 2, 3, 4, 5, 6, 7, 8), expectedLen: 4 },
		{ name: "truncated 1-byte offset", src: Uint8Array.of(0x10, 0xaa, 0x01), expectedLen: 16 },
		{ name: "zero match offset", src: Uint8Array.of(0x10, 0xaa, 0x00, 0x00), expectedLen: 16 },
		{ name: "match offset before start of output", src: Uint8Array.of(0x10, 0xaa, 0x05, 0x00), expectedLen: 16 },
		{ name: "truncated match length continuation", src: Uint8Array.of(0x1f, 0xaa, 0x01, 0x00, 0xff), expectedLen: 1024 },
		{ name: "match length overflow", src: Uint8Array.of(0x1f, 0xaa, 0x01, 0x00, 0xff, 0xff, 0x00), expectedLen: 32 },
		{ name: "match write overflow", src: Uint8Array.of(0x14, 0xaa, 0x01, 0x00), expectedLen: 6 },
		{ name: "output too short", src: Uint8Array.of(0x40, 1, 2, 3, 4), expectedLen: 8 },
		{ name: "trailing zero byte after full block", src: Uint8Array.of(0x40, 1, 2, 3, 4, 0x00), expectedLen: 4 },
		{ name: "trailing bytes after full block", src: Uint8Array.of(0x40, 1, 2, 3, 4, 0x10, 5), expectedLen: 4 },
		{ name: "non-empty input for zero-length block", src: Uint8Array.of(0x10, 1), expectedLen: 0 },
	];

	const pad = 32;
	for (const { name, src, expectedLen } of badInputs) {
		const dstW = new Uint8Array(pad + expectedLen + pad).fill(0xcd);
		const dstJ = new Uint8Array(pad + expectedLen + pad).fill(0xcd);
		assert.throws(() => lz4DecompressBlock(src, 0, src.length, dstW, pad, expectedLen), `${name}: Wasm must reject`);
		assert.throws(() => lz4DecompressBlockJs(src, 0, src.length, dstJ, pad, expectedLen), `${name}: JS must reject`);
		for (let i = 0; i < pad; i++) {
			assert.equal(dstW[i], 0xcd, `${name}: Wasm canary corrupted (before)`);
			assert.equal(dstW[pad + expectedLen + i], 0xcd, `${name}: Wasm canary corrupted (after)`);
			assert.equal(dstJ[i], 0xcd, `${name}: JS canary corrupted (before)`);
			assert.equal(dstJ[pad + expectedLen + i], 0xcd, `${name}: JS canary corrupted (after)`);
		}
	}

	// Differential fuzzing: 400 random mutations of a valid LZ4 stream
	const rnd = makePrng(0xfeedface);
	const base = Uint8Array.from({ length: 4096 }, (_, i) => (i % 19 === 0 ? (rnd() & 0xff) : (i % 11)));
	const compBuf = new Uint8Array(4096);
	const compLen = lz4CompressBlock(base, compBuf);
	assert.ok(compLen > 0);
	const valid = compBuf.subarray(0, compLen);

	for (let iter = 0; iter < 400; iter++) {
		const mutated = valid.slice();
		const flips = 1 + (rnd() % 4);
		for (let f = 0; f < flips; f++) mutated[rnd() % mutated.length] = rnd() & 0xff;
		const len = rnd() % 5 === 0 ? (rnd() % mutated.length) : mutated.length;
		const dstW = new Uint8Array(pad + PAGE + pad).fill(0xee);
		const dstJ = new Uint8Array(pad + PAGE + pad).fill(0xee);
		let okW = true, okJ = true;
		try { lz4DecompressBlock(mutated, 0, len, dstW, pad, PAGE); } catch { okW = false; }
		try { lz4DecompressBlockJs(mutated, 0, len, dstJ, pad, PAGE); } catch { okJ = false; }
		assert.equal(okW, okJ, `fuzz iter ${iter}: Wasm (${okW}) vs JS (${okJ}) disagreed`);
		if (okW) assert.deepEqual(dstW, dstJ, `fuzz iter ${iter}: Wasm vs JS output differed`);
		for (let i = 0; i < pad; i++) {
			assert.equal(dstW[i], 0xee);
			assert.equal(dstW[pad + PAGE + i], 0xee);
			assert.equal(dstJ[i], 0xee);
			assert.equal(dstJ[pad + PAGE + i], 0xee);
		}
	}
});

// ===========================================================================
// N2: KWSNAP1/2 & KWSNAP3 roundtrip + malformed/adversarial snapshot bounds
// ===========================================================================

test("N2 KWSNAP1/2 & KWSNAP3 (raw + LZ4): exact byte-for-byte roundtrip with overlays and 4 KiB page savings", async () => {
	const baseSnap = makeFakeSnapshot();
	// Attach a CowDisk fork overlay over a non-zero base (so discard creates a ZERO_BLOCK overlay entry!)
	const base = Object.assign(new SparseBase(8 * PAGE, new Map([[2, new Uint8Array(PAGE).fill(0x99)]])), { identity: "sparse-v1" });
	const cow = new CowDisk(base);
	await cow.write(PAGE, [Uint8Array.from({ length: PAGE }, (_, i) => (i * 7) & 0xff)]);
	await cow.discard(2 * PAGE, PAGE);
	baseSnap.disks = [cow.forkSnapshotSeal().state];

	const v2 = encodeSnapshot(baseSnap);
	const v3Raw = encodeSnapshot(baseSnap, { format: "kwsnap3", compression: "none" });
	const v3Lz4 = encodeSnapshot(baseSnap, { format: "kwsnap3", compression: "lz4" });

	// KWSNAP3 4 KiB raw skips 14 zero pages in chunk 0 and 13 zero pages in chunk 2!
	assert.ok(v3Raw.byteLength < v2.byteLength, `expected KWSNAP3 raw (${v3Raw.byteLength}) < KWSNAP2 (${v2.byteLength})`);
	// KWSNAP3 LZ4 shrinks further!
	assert.ok(v3Lz4.byteLength < v3Raw.byteLength, `expected KWSNAP3 LZ4 (${v3Lz4.byteLength}) < KWSNAP3 raw (${v3Raw.byteLength})`);
	assert.equal(new TextDecoder().decode(v2.subarray(0, 8)), "KWSNAP1\n");
	assert.equal(new TextDecoder().decode(v3Raw.subarray(0, 8)), "KWSNAP3\n");
	assert.equal(new TextDecoder().decode(v3Lz4.subarray(0, 8)), "KWSNAP3\n");

	for (const [label, encoded] of [["v2", v2], ["v3-raw", v3Raw], ["v3-lz4", v3Lz4]] as const) {
		const hdr = parseSnapshotHeader(encoded);
		assert.equal(hdr.memoryBytes, baseSnap.memory.byteLength, `${label}: parseSnapshotHeader memoryBytes`);
		assert.equal(hdr.cpus, baseSnap.cpus, `${label}: parseSnapshotHeader cpus`);
		const dec = decodeSnapshot(encoded);
		assert.deepEqual(dec.memory, baseSnap.memory, `${label}: memory mismatch`);
		assert.equal(dec.fingerprint, baseSnap.fingerprint, `${label}: fingerprint`);
		assert.equal(dec.cpus, baseSnap.cpus, `${label}: cpus`);
		assert.equal(dec.monotonicMs, baseSnap.monotonicMs, `${label}: monotonicMs`);
		assert.equal(dec.consoleSize, baseSnap.consoleSize, `${label}: consoleSize`);
		assert.deepEqual(dec.input, baseSnap.input, `${label}: input`);
		assert.deepEqual(dec.devices, baseSnap.devices, `${label}: devices`);
		assert.deepEqual(dec.ttys, baseSnap.ttys, `${label}: ttys`);
		assert.equal(dec.disks.length, 1, `${label}: disks length`);
		assert.deepEqual(dec.disks[0]!.overlay!.get(1), cow.mem.get(1), `${label}: overlay block 1`);
		assert.equal(dec.disks[0]!.overlay!.get(2)!.length, 0, `${label}: overlay zero block 2`);
	}

	// All-zero memory edge case (0 chunks / 0 pages / 0 blocks)
	const emptySnap: KernelSnapshot = { ...baseSnap, memory: new Uint8Array(2 * CHUNK), disks: [] };
	for (const opts of [{}, { format: "kwsnap3" as const }, { format: "kwsnap3" as const, compression: "lz4" as const }]) {
		const enc = encodeSnapshot(emptySnap, opts);
		const dec = decodeSnapshot(enc);
		assert.deepEqual(dec.memory, emptySnap.memory);
	}

	// Reject LZ4 with legacy format
	assert.throws(() => encodeSnapshot(baseSnap, { format: "kwsnap2", compression: "lz4" }), /requires format "kwsnap3"/);
});

test("N2 security: malformed/adversarial KWSNAP1 & KWSNAP3 snapshots rejected in both sync and streaming paths", async () => {
	const snap = makeFakeSnapshot(2 * CHUNK);
	const v1 = encodeSnapshot(snap);
	const v3Raw = encodeSnapshot(snap, { format: "kwsnap3" });
	const v3Lz4 = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });

	const assertRejectedBoth = async (name: string, bad: Uint8Array, pattern: RegExp) => {
		assert.throws(() => decodeSnapshot(bad), pattern, `sync ${name}`);
		await assert.rejects(async () => {
			const opened = await openSnapshotSource(bad);
			const dst = new Uint8Array(opened.header.memoryBytes);
			await opened.restoreInto(dst, 0);
		}, pattern, `stream ${name}`);
	};

	// 1. Truncated inputs
	await assertRejectedBoth("v1 truncated", v1.subarray(0, v1.length - 17), /truncated|unexpected end/);
	await assertRejectedBoth("v3Raw truncated", v3Raw.subarray(0, v3Raw.length - 17), /truncated|unexpected end/);
	await assertRejectedBoth("v3Lz4 truncated", v3Lz4.subarray(0, v3Lz4.length - 3), /truncated|unexpected end/);

	// 2. Trailing garbage
	const v1Trail = new Uint8Array(v1.length + 1);
	v1Trail.set(v1);
	await assertRejectedBoth("v1 trailing byte", v1Trail, /trailing/);
	const v3Trail = new Uint8Array(v3Lz4.length + 4);
	v3Trail.set(v3Lz4);
	await assertRejectedBoth("v3Lz4 trailing bytes", v3Trail, /trailing/);

	// 3. Out-of-bounds & integer-overflow chunk index in KWSNAP1 (0xffffffff and maxChunks)
	for (const badIdx of [2, 0xffffffff]) {
		const bad = v1.slice();
		const dv = new DataView(bad.buffer);
		const hlen = dv.getUint32(8, true);
		const h = JSON.parse(new TextDecoder().decode(bad.subarray(12, 12 + hlen)));
		dv.setUint32(12 + hlen + h.inputBytes, badIdx, true);
		await assertRejectedBoth(`v1 bad chunk idx ${badIdx}`, bad, /out of bounds/);
	}

	// 4. Out-of-bounds & integer-overflow page index in KWSNAP3 raw
	for (const badIdx of [32, 0xffffffff]) {
		const bad = v3Raw.slice();
		const dv = new DataView(bad.buffer);
		const hlen = dv.getUint32(8, true);
		const h = JSON.parse(new TextDecoder().decode(bad.subarray(12, 12 + hlen)));
		dv.setUint32(12 + hlen + h.inputBytes, badIdx, true);
		await assertRejectedBoth(`v3Raw bad page idx ${badIdx}`, bad, /out of bounds/);
	}

	// 5. Out-of-bounds page index & invalid pageCount & corrupted LZ4 payload in KWSNAP3 LZ4
	{
		const bad = v3Lz4.slice();
		const dv = new DataView(bad.buffer);
		const hlen = dv.getUint32(8, true);
		const h = JSON.parse(new TextDecoder().decode(bad.subarray(12, 12 + hlen)));
		const p = 12 + hlen + h.inputBytes;
		// Mutate first page index (after u16 pageCount) to 0xffffffff
		dv.setUint32(p + 2, 0xffffffff, true);
		await assertRejectedBoth("v3Lz4 bad page idx 0xffffffff", bad, /out of bounds/);

		// Mutate pageCount to 0 and 17
		const badCnt0 = v3Lz4.slice();
		new DataView(badCnt0.buffer).setUint16(p, 0, true);
		await assertRejectedBoth("v3Lz4 pageCount=0", badCnt0, /pageCount/);
		const badCnt17 = v3Lz4.slice();
		new DataView(badCnt17.buffer).setUint16(p, 17, true);
		await assertRejectedBoth("v3Lz4 pageCount=17", badCnt17, /pageCount/);

		// Mutate storedLen to 0 and to > uncompLen
		const pageCount = dv.getUint16(p, true);
		const badLen0 = v3Lz4.slice();
		new DataView(badLen0.buffer).setUint32(p + 2 + pageCount * 4, 0, true);
		await assertRejectedBoth("v3Lz4 storedLen=0", badLen0, /invalid LZ4 block length/);
		const badLenHuge = v3Lz4.slice();
		new DataView(badLenHuge.buffer).setUint32(p + 2 + pageCount * 4, pageCount * PAGE + 1, true);
		await assertRejectedBoth("v3Lz4 storedLen>uncompLen", badLenHuge, /invalid LZ4 block length/);

		// Corrupt LZ4 payload byte (set first token to 0x10 + offset 0x0000 -> zero match offset!)
		const badLz4 = v3Lz4.slice();
		const payloadOff = p + 2 + pageCount * 4 + 4;
		badLz4[payloadOff] = 0x10;
		badLz4[payloadOff + 1] = 0xaa;
		badLz4[payloadOff + 2] = 0x00;
		badLz4[payloadOff + 3] = 0x00;
		await assertRejectedBoth("v3Lz4 corrupted LZ4 stream", badLz4, /lz4:/);
	}

	// 6. Malicious header memoryBytes (non-multiple of 65536, > 4 GiB for 32-bit, negative)
	for (const badMem of [0, -65536, 4096, 5 * 1024 * 1024 * 1024]) {
		const hdr = new TextEncoder().encode(JSON.stringify({
			version: 3, pageSize: 4096, compression: "none",
			fingerprint: "x", cpus: 1, memory64: false, memoryBytes: badMem,
			monotonicMs: 0, consoleSize: 0, inputBytes: 0, pages: 0, disks: [], devices: {},
		}));
		const buf = new Uint8Array(12 + hdr.length);
		buf.set(new TextEncoder().encode("KWSNAP3\n"), 0);
		new DataView(buf.buffer).setUint32(8, hdr.length, true);
		buf.set(hdr, 12);
		await assertRejectedBoth(`bad memoryBytes=${badMem}`, buf, /invalid memoryBytes/);
	}
});

// ===========================================================================
// N1: Direct-to-WebAssembly.Memory streaming (ReadableStream, URL, OPFS) + SHA-256
// ===========================================================================

test("N1 streaming & OPFS restore: streams KWSNAP1/KWSNAP3 directly into WebAssembly.Memory, clears stale data segments, verifies SHA-256", async () => {
	const snap = makeFakeSnapshot(4 * CHUNK);
	const v1 = encodeSnapshot(snap);
	const v3Raw = encodeSnapshot(snap, { format: "kwsnap3" });
	const v3Lz4 = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });

	// 1. ReadableStream with awkward chunk boundaries (1, 3, 7, 137, 4099 bytes!)
	for (const [label, encoded] of [["v1", v1], ["v3-raw", v3Raw], ["v3-lz4", v3Lz4]] as const) {
		const mem = new WebAssembly.Memory({ initial: 4, maximum: 4 });
		const dst = new Uint8Array(mem.buffer);
		// Simulate active Wasm data segments occupying [0, 90000) (non-aligned _end!)
		dst.fill(0xde, 0, 90000);
		const opened = await openSnapshotSource(chunkedStream(encoded, [1, 3, 7, 137, 4099]));
		assert.equal(opened.header.memoryBytes, 4 * CHUNK, `${label}: header memoryBytes`);
		assert.deepEqual(opened.input, snap.input, `${label}: input`);
		await opened.restoreInto(dst, 90000);
		assert.deepEqual(dst, snap.memory, `${label}: streamed WebAssembly.Memory mismatch`);
	}

	// 2. OPFS source via FileSystemSyncAccessHandle (valid + SHA-256 + mismatch + path traversal + handle close)
	{
		const digest = sha256Hex(v3Lz4);
		const mock = mockOpfsSyncFile(v3Lz4);
		const opened = await openSnapshotSource(
			{ kind: "opfs", path: "snapshots/preboot.kwsnap3", sha256: digest },
			{ openOpfs: async (segs) => { assert.deepEqual(segs, ["snapshots", "preboot.kwsnap3"]); return { kind: "sync", file: mock.file }; } },
		);
		const mem = new WebAssembly.Memory({ initial: 4, maximum: 4 });
		const dst = new Uint8Array(mem.buffer);
		dst.fill(0x7f, 0, CHUNK + 12345);
		await opened.restoreInto(dst, CHUNK + 12345);
		assert.deepEqual(dst, snap.memory);
		assert.ok(mock.reads() >= 1 && mock.reads() <= 4, `expected batched slab reads, got ${mock.reads()}`);
		assert.equal(mock.closed(), true, "OPFS SyncAccessHandle must be closed after restore");

		// Bad SHA-256 rejects and still closes the OPFS handle!
		const badMock = mockOpfsSyncFile(v3Lz4);
		const badDigest = (digest[0] === "0" ? "1" : "0") + digest.slice(1);
		const openedBad = await openSnapshotSource(
			{ kind: "opfs", path: ["snapshots", "preboot.kwsnap3"], sha256: badDigest },
			{ openOpfs: async () => ({ kind: "sync", file: badMock.file }) },
		);
		await assert.rejects(() => openedBad.restoreInto(new Uint8Array(4 * CHUNK), 0), /sha256 mismatch/);
		assert.equal(badMock.closed(), true, "OPFS SyncAccessHandle must close even on sha256 mismatch");

		// Path traversal rejected
		await assert.rejects(() => openSnapshotSource({ kind: "opfs", path: "../etc/passwd" }), /invalid OPFS path segment/);
		await assert.rejects(() => openSnapshotSource({ kind: "opfs", path: "" }), /must not be empty/);
	}

	// 3. URL source over local HTTP server (with SHA-256 verification + HTTP 404 rejection)
	{
		const digest = sha256Hex(v3Lz4);
		const srv = await startRangeServer(v3Lz4);
		try {
			const opened = await openSnapshotSource({ kind: "url", url: srv.url, sha256: digest });
			const mem = new WebAssembly.Memory({ initial: 4, maximum: 4 });
			const dst = new Uint8Array(mem.buffer);
			dst.fill(0x55, 0, CHUNK);
			await opened.restoreInto(dst, CHUNK);
			assert.deepEqual(dst, snap.memory);
			assert.equal(srv.requests, 1);
		} finally {
			await srv.close();
		}
	}

	// 4. restoreSnapshotMemory skips isZeroChunk on chunks decoded from KWSNAP while clearing stale dst bytes
	{
		const dec = decodeSnapshot(v3Lz4);
		const dst = new Uint8Array(dec.memory.byteLength).fill(0x99);
		restoreSnapshotMemory(dst, dec.memory, 2 * CHUNK);
		// [0, 2*CHUNK) matches dec.memory (stale zeros cleared); [2*CHUNK, 4*CHUNK) has non-zero chunks copied
		assert.deepEqual(dst.subarray(0, 2 * CHUNK), dec.memory.subarray(0, 2 * CHUNK));
		assert.deepEqual(dst.subarray(2 * CHUNK), dec.memory.subarray(2 * CHUNK));
	}
});

// ===========================================================================
// N3: Zero-probe lazy HttpBase, DistroDisk, and HttpDiskSpec
// ===========================================================================

test("N3 lazyOpen: HttpBase and DistroDisk perform ZERO network requests on open and fail closed on size mismatch", async () => {
	const size = 2 * 1024 * 1024; // 2 MiB (multiple of 512)
	const img = new Uint8Array(size);
	// Write a valid erofs superblock at offset 1024 so DistroDisk can compute its real identity once
	const dv = new DataView(img.buffer);
	dv.setUint32(1024, 0xe0f5e1e2, true); // EROFS_MAGIC
	img.set(new TextEncoder().encode("kwroot"), 1024 + 64);
	for (let i = 2048; i < size; i += 4096) img[i] = (i >>> 12) & 0xff;
	const sha = sha256Hex(img);

	// Compute real distro identity once from an eager local mock
	const eagerDisk = await DistroDisk.open({
		size, readOnly: true,
		read(off, views) {
			let p = off;
			for (const v of views) { v.set(img.subarray(p, p + v.length)); p += v.length; }
		},
		write() { throw new Error("ro"); },
	}, { sha256: sha });
	const expectedDistroIdentity = eagerDisk.info.identity;

	let etag = '"etag-v1"';
	let reportedTotal = size;
	const srv = await startRangeServer(img, { etag: () => etag, reportedTotal: () => reportedTotal });
	try {
		// 1. Lazy HttpBase + BaseDisk: ZERO HTTP requests on open (models unmounted cdp-headless.erofs!)
		const lazyBase = await HttpBase.open(srv.url, { size, lazyOpen: true, strict: true, cache: "force-cache" });
		assert.equal(srv.requests, 0, "lazyOpen HttpBase must perform 0 network requests on open()");
		assert.equal(lazyBase.stats.requests, 0);
		assert.equal(lazyBase.stats.bytes, 0);
		const lazyDisk = new BaseDisk(lazyBase, { sha256: sha });
		assert.deepEqual(lazyDisk.snapshotState(), {
			name: `${srv.url} ${size} `,
			identity: `ro-sha256 size=${size}`,
			gen: 0,
			stamp: `sha256=${sha}`,
		});
		assert.equal(srv.requests, 0, "snapshotState must perform 0 network requests");

		// 2. First read fetches ONLY the requested chunk (chunk 3 = [768 KiB, 1 MiB))
		const out = new Uint8Array(4096);
		await lazyDisk.read(3 * 256 * 1024, [out]);
		assert.equal(srv.requests, 1);
		assert.deepEqual(srv.ranges[0], [3 * 256 * 1024, 4 * 256 * 1024]);
		assert.deepEqual(out, img.subarray(3 * 256 * 1024, 3 * 256 * 1024 + 4096));

		// 3. Subsequent read with changed ETag fails closed in strict mode!
		etag = '"etag-v2"';
		await assert.rejects(async () => {
			await lazyDisk.read(5 * 256 * 1024, [new Uint8Array(4096)]);
		}, /changed since it was opened/);
		etag = '"etag-v1"';

		// 4. Lazy DistroDisk via openDistro() performs ZERO network requests!
		const reqBefore = srv.requests;
		const { disk: lazyDistro } = await openDistro(
			{ kind: "http", url: srv.url, readOnly: true, size, identity: expectedDistroIdentity, sha256: sha, lazyOpen: true, cache: "force-cache" },
			coreDevices,
			{ log: () => {}, onDiskError: () => {} },
		);
		assert.equal(srv.requests, reqBefore, "lazyOpen DistroDisk must perform 0 network requests on open");
		assert.equal(snapshotDiskMismatch([eagerDisk.snapshotState()], [lazyDistro]), null);

		// 5. Validation: invalid size rejected immediately
		for (const badSize of [0, -512, 513, 1.5, Number.NaN, undefined]) {
			await assert.rejects(
				() => HttpBase.open(srv.url, { size: badSize, lazyOpen: true }),
				/size/,
				`expected size=${badSize} to reject`,
			);
		}
		// Missing identity or mismatched size in identity for DistroDisk lazyOpen rejected immediately
		await assert.rejects(
			() => DistroDisk.open(lazyDisk, { lazyOpen: true }),
			/lazyOpen requires identity/,
		);
		await assert.rejects(
			() => DistroDisk.open(lazyDisk, { lazyOpen: true, identity: expectedDistroIdentity.replace(`size=${size}`, `size=${size + 4096}`) }),
			/does not match disk size/,
		);

		// 6. Fail closed when server's Content-Range total size mismatches expected size (larger OR smaller!)
		for (const wrongTotal of [size + 4096, size - 4096]) {
			reportedTotal = wrongTotal;
			const mismatchBase = await HttpBase.open(srv.url, { size, lazyOpen: true, strict: true });
			assert.equal(mismatchBase.stats.requests, 0);
			await assert.rejects(
				() => Promise.resolve(mismatchBase.read(0, 4096)),
				/changed since it was opened|Content-Range/,
				`expected server total=${wrongTotal} != ${size} to fail closed`,
			);
		}
	} finally {
		await srv.close();
	}
});

// ===========================================================================
// N4: Worker early "prepare" overlap + pre-warmed CPU worker protocol
// ===========================================================================

test("N4 worker prepare: sends prepare immediately so worker opens disks in parallel with Wasm compile", async () => {
	// Mock worker endpoint running serveKernel() in-process over microtasks so we can inspect exact message ordering & timing!
	const messagesToWorker: ToWorker[] = [];
	const events: Array<{ what: string; t: number }> = [];
	const t0 = performance.now();
	let workerHandler: ((m: ToWorker) => void) | undefined;
	let ownerHandler: ((m: FromWorker) => void) | undefined;

	const endpoint: WorkerEndpoint = {
		post(msg) {
			messagesToWorker.push(msg);
			events.push({ what: `post:${msg.t}`, t: performance.now() - t0 });
			queueMicrotask(() => workerHandler?.(msg));
		},
		listen(h) { ownerHandler = h.message; },
		terminate() {},
	};

	let diskOpenStartedAt = -1;
	let diskOpenFinishedAt = -1;
	const testDevices = {
		disks: {
			async http() {
				diskOpenStartedAt = performance.now() - t0;
				events.push({ what: "disk:start", t: diskOpenStartedAt });
				await new Promise((r) => setTimeout(r, 120));
				diskOpenFinishedAt = performance.now() - t0;
				events.push({ what: "disk:done", t: diskOpenFinishedAt });
				return new BaseDisk(new ZeroBase(65536));
			},
		},
		backends: {},
	};

	serveKernel(
		{
			post: (m) => queueMicrotask(() => ownerHandler?.(m)),
			listen: (fn) => { workerHandler = fn; },
		},
		{ devices: testDevices },
	);

	// Minimal invalid Wasm that takes ~120ms to "read" via readFile so compile fails AFTER disk open overlapped with it!
	let kernelReadFinishedAt = -1;
	const platform = {
		defaultKernel: () => "fake://kernel.wasm",
		readFile: async () => {
			events.push({ what: "kernel:start", t: performance.now() - t0 });
			await new Promise((r) => setTimeout(r, 120));
			kernelReadFinishedAt = performance.now() - t0;
			events.push({ what: "kernel:done", t: kernelReadFinishedAt });
			return new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0]); // valid empty Wasm module (fails at memory check after boot)
		},
		spawnWorker: () => endpoint,
		devices: testDevices,
	};

	await assert.rejects(
		() => createKernelOn(platform, {
			worker: true,
			disks: [{ kind: "http", url: "http://example.invalid/disk.img", readOnly: true }],
			log: () => {},
		}),
		/must import its memory/,
	);

	assert.equal(messagesToWorker[0]?.t, "prepare", "first message to worker must be 'prepare'");
	assert.equal(messagesToWorker[1]?.t, "boot", "second message to worker must be 'boot'");
	assert.equal((messagesToWorker[1] as Extract<ToWorker, { t: "boot" }>).spec.prepared, true);
	assert.ok(diskOpenStartedAt >= 0 && kernelReadFinishedAt >= 0);
	assert.ok(
		diskOpenStartedAt < kernelReadFinishedAt - 40,
		`expected disk open (${diskOpenStartedAt.toFixed(1)}ms) to start well before kernel compile finished (${kernelReadFinishedAt.toFixed(1)}ms)`,
	);
	assert.ok(diskOpenFinishedAt >= 0, "disk open completed");
});

test("N4 CPU pre-warming: waitInit standby worker waits for GO_READY_INIT before touching memory, and GO_FAILED does not stop CPU 0", async () => {
	// Construct a minimal Wasm module importing shared memory (1 page) and exporting kw_secondary_resume + ret_from_fork
	const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
	const i32 = new Int32Array(memory.buffer);
	const initFlagAddr = 64;
	const irqWord0Addr = 128;
	// Intentionally leave initFlag = 0 while GO_WAIT_INIT is active!
	Atomics.store(i32, initFlagAddr >> 2, 0);
	Atomics.store(i32, irqWord0Addr >> 2, 0);

	const go = new Int32Array(new SharedArrayBuffer(16));
	Atomics.store(go, 0, GO_WAIT_INIT);

	// Minimal valid wasm: imports env.memory (shared 1..1), exports kw_secondary_resume(i64) -> () and ret_from_fork(i64, i64) -> ()
	// Both functions just return immediately; runCpu's entry(idle).then(() => trap(...)) triggers after running!
	const wasm = new Uint8Array([
		0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
		// Type section: type 0 = (i64) -> (), type 1 = (i64, i64) -> ()
		1, 10, 2, 0x60, 1, 0x7e, 0, 0x60, 2, 0x7e, 0x7e, 0,
		// Import section: env.memory shared min=1 max=1 (flags=3) -> 16 bytes
		2, 16, 1, 3, 101, 110, 118, 6, 109, 101, 109, 111, 114, 121, 2, 3, 1, 1,
		// Function section: func 0 (type 0), func 1 (type 1)
		3, 3, 2, 0, 1,
		// Export section: kw_secondary_resume -> 0, ret_from_fork -> 1
		7, 39, 2,
		19, ...Array.from("kw_secondary_resume", (c) => c.charCodeAt(0)), 0, 0,
		13, ...Array.from("ret_from_fork", (c) => c.charCodeAt(0)), 0, 1,
		// Code section: 2 empty bodies
		10, 7, 2, 2, 0, 0x0b, 2, 0, 0x0b,
	]);
	const module = new WebAssembly.Module(wasm);
	const consoleSab = newConsoleRing();

	const msgs: CpuMessage[] = [];
	const init: CpuInit = {
		cpu: 1, idle: 0n, go, waitInit: true, resume: true, module, memory, cpus: 2,
		initFlag: initFlagAddr, irqWord0: irqWord0Addr, epochMs: 0, jit: false, memory64: false,
		console: consoleSab, consoleFull: "wait",
	};

	const runP = runCpu(init, { post: (m) => msgs.push(m) });
	// Wait 25ms while initFlag is still 0: worker MUST stay parked on GO_WAIT_INIT without failing!
	await new Promise((r) => setTimeout(r, 25));
	assert.equal(msgs.length, 0, "pre-warmed CPU must not touch initFlag while GO_WAIT_INIT");
	assert.equal(Atomics.load(go, 0), GO_WAIT_INIT);

	// Now finish "memory restore" (set initFlag = 2) and flip GO_WAIT_INIT -> GO_READY_INIT
	Atomics.store(i32, initFlagAddr >> 2, 2);
	Atomics.store(go, 0, GO_READY_INIT);
	Atomics.notify(go, 0);
	await new Promise((r) => setTimeout(r, 25));
	// Worker instantiated Wasm and is now parked waiting for GO_RUN (no "running" yet!)
	assert.equal(msgs.length, 0, "worker must wait for GO_RUN after instantiating");

	// Now simulate wasm_cpu_start(1, 0x1234n)
	Atomics.store(new BigInt64Array(go.buffer), 1, 0x1234n);
	Atomics.store(go, 0, GO_RUN);
	Atomics.notify(go, 0);
	await runP;
	assert.equal(msgs[0]?.t, "running", "worker must post 'running' once released to GO_RUN");

	// Test GO_FAILED isolation: if initFlag is still 0 when GO_READY_INIT fires, worker sets GO_FAILED and does NOT raise IPI_STOP on CPU 0!
	const go2 = new Int32Array(new SharedArrayBuffer(16));
	Atomics.store(go2, 0, GO_READY_INIT);
	Atomics.store(i32, initFlagAddr >> 2, 0);
	Atomics.store(i32, irqWord0Addr >> 2, 0);
	const msgs2: CpuMessage[] = [];
	await runCpu({ ...init, go: go2, waitInit: false }, { post: (m) => msgs2.push(m) });
	assert.equal(msgs2[0]?.t, "fatal");
	assert.equal(Atomics.load(go2, 0), GO_FAILED);
	assert.equal(Atomics.load(i32, irqWord0Addr >> 2), 0, "failed standby CPU must NOT raise IPI_STOP on CPU 0");
});

// ===========================================================================
// End-to-End Integration: Real unkernel.wasm SMP & Worker Streaming Restore
// ===========================================================================

test("N1+N2+N4 E2E: live unkernel.wasm SMP (2 CPUs) KWSNAP3+LZ4 streaming restore via URL, ReadableStream, and worker mode", { skip: !existsSync(DIST_WASM) && "dist/unkernel.wasm missing" }, async () => {
	const waitOutput = (vm: { onOutput: (fn: (b: Uint8Array) => void) => () => void }, re: RegExp, timeoutMs = 15000) =>
		new Promise<string>((resolve, reject) => {
			let text = "";
			const dec = new TextDecoder();
			const timer = setTimeout(() => { off(); reject(new Error(`timed out waiting for ${re}; got: ${text.slice(-300)}`)); }, timeoutMs);
			const off = vm.onOutput((b) => {
				text += dec.decode(b, { stream: true });
				if (re.test(text)) {
					clearTimeout(timer);
					off();
					resolve(text);
				}
			});
		});

	const smpMod = await loadKernelModule(pathToFileURL(DIST_WASM), { smp: true });
	const vm1 = await createKernel({ worker: true, kernel: smpMod, cpus: 2, memoryMiB: 128, vsock: false, log: () => {} });
	try {
		const promptP = waitOutput(vm1, /~ # |\/ # /);
		await promptP;
		vm1.write("export MAGIC_VAL=9001; echo READY_SNAP\n");
		await waitOutput(vm1, /READY_SNAP/);
		const snap = await vm1.snapshot({ stop: true });
		await vm1.exited;
		assert.equal(snap.cpus, 2);

		const v2Bytes = encodeSnapshot(snap);
		const v3RawBytes = encodeSnapshot(snap, { format: "kwsnap3", compression: "none" });
		const v3Lz4Bytes = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
		assert.ok(v3RawBytes.byteLength < v2Bytes.byteLength, `expected v3Raw (${v3RawBytes.byteLength}) < v2 (${v2Bytes.byteLength})`);
		assert.ok(v3Lz4Bytes.byteLength < v3RawBytes.byteLength, `expected v3Lz4 (${v3Lz4Bytes.byteLength}) < v3Raw (${v3RawBytes.byteLength})`);

		// Restore 1: Worker mode from HTTP URL source with SHA-256 (KWSNAP3 + LZ4), streamed directly into Wasm memory!
		const srv = await startRangeServer(v3Lz4Bytes);
		try {
			const vm2 = await createKernel({
				worker: true,
				kernel: smpMod,
				cpus: 2,
				vsock: false,
				restore: { kind: "url", url: srv.url, sha256: sha256Hex(v3Lz4Bytes) },
				log: () => {},
			});
			try {
				const outP = waitOutput(vm2, /MAGIC_9001_42/);
				vm2.write("echo MAGIC_${MAGIC_VAL}_$((6*7))\n");
				await outP;
				assert.equal(vm2.stats().cpus, 2);
				assert.equal(srv.requests, 1);
			} finally {
				await vm2.stop({ reason: "test done" });
			}
		} finally {
			await srv.close();
		}

		// Restore 2: Worker mode from ReadableStream<Uint8Array> (KWSNAP3 + LZ4), cpus auto-detected from header!
		const vm3 = await createKernel({
			worker: true,
			kernel: pathToFileURL(DIST_WASM),
			vsock: false,
			restore: chunkedStream(v3Lz4Bytes, [16384, 65536]),
			log: () => {},
		});
		try {
			assert.equal(vm3.transport, "shared", "omitted-cpus SMP streaming worker restore must run over shared transport");
			const outP = waitOutput(vm3, /STREAM_9001/);
			vm3.write("echo STREAM_${MAGIC_VAL}\n");
			await outP;
			assert.equal(vm3.stats().cpus, 2);
		} finally {
			await vm3.stop({ reason: "test done" });
		}

		// Restore 3: Inline mode from OPFS SyncAccessHandle source (via nodePlatform + custom openOpfs hook)
		const opfsMock = mockOpfsSyncFile(v3Lz4Bytes);
		const plat = { ...nodePlatform(pathToFileURL(DIST_WASM)), openOpfs: async () => ({ kind: "sync" as const, file: opfsMock.file }) };
		const vm4 = await createKernelOn(plat, {
			kernel: smpMod,
			cpus: 2,
			vsock: false,
			restore: { kind: "opfs", path: "snap/test.kwsnap3", sha256: sha256Hex(v3Lz4Bytes) },
			log: () => {},
		});
		try {
			const outP = waitOutput(vm4, /OPFS_9001/);
			vm4.write("echo OPFS_${MAGIC_VAL}\n");
			await outP;
			assert.equal(opfsMock.closed(), true);
		} finally {
			await vm4.stop({ reason: "test done" });
		}

		// Restore 4: Worker mode from raw encoded Uint8Array (KWSNAP3 + LZ4) with transferRestore: true
		const copyBytes = v3Lz4Bytes.slice();
		const vm5 = await createKernel({
			worker: true,
			kernel: smpMod,
			cpus: 2,
			vsock: false,
			restore: copyBytes,
			transferRestore: true,
			log: () => {},
		});
		try {
			assert.equal(copyBytes.buffer.byteLength, 0, "transferRestore must transfer the encoded Uint8Array buffer");
			const outP = waitOutput(vm5, /BYTES_9001/);
			vm5.write("echo BYTES_${MAGIC_VAL}\n");
			await outP;
			assert.equal(vm5.stats().cpus, 2);
		} finally {
			await vm5.stop({ reason: "test done" });
		}
	} finally {
		await vm1.stop({ reason: "cleanup" });
	}
});

test("N4 worker prepare: overlaps streaming URL snapshot open with slow Wasm compile", async () => {
	const snap = { ...makeFakeSnapshot(2 * CHUNK), cpus: 1, devices: {} };
	const v3Lz4 = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
	let snapFetchAt = -1;
	const t0 = performance.now();
	const srv2 = http.createServer((_req, res) => {
		snapFetchAt = performance.now() - t0;
		setTimeout(() => {
			res.writeHead(200, { "content-length": String(v3Lz4.byteLength) });
			res.end(v3Lz4);
		}, 100);
	});
	await new Promise<void>((r) => srv2.listen(0, "127.0.0.1", r));
	const { port } = srv2.address() as AddressInfo;
	const snapUrl = `http://127.0.0.1:${port}/snap.kwsnap3`;
	try {
		let workerHandler: ((m: ToWorker) => void) | undefined;
		let ownerHandler: ((m: FromWorker) => void) | undefined;
		const endpoint: WorkerEndpoint = {
			post(msg) { queueMicrotask(() => workerHandler?.(msg)); },
			listen(h) { ownerHandler = h.message; },
			terminate() {},
		};
		serveKernel(
			{
				post: (m) => queueMicrotask(() => ownerHandler?.(m)),
				listen: (fn) => { workerHandler = fn; },
			},
			{ devices: coreDevices },
		);
		let kernelDoneAt = -1;
		const platform = {
			defaultKernel: () => "fake://kernel.wasm",
			readFile: async () => {
				await new Promise((r) => setTimeout(r, 120));
				kernelDoneAt = performance.now() - t0;
				return new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0]);
			},
			spawnWorker: () => endpoint,
			devices: coreDevices,
		};
		await assert.rejects(
			() => createKernelOn(platform, {
				worker: true,
				cpus: 1,
				vsock: false,
				restore: { kind: "url", url: snapUrl, sha256: sha256Hex(v3Lz4) },
				log: () => {},
			}),
			/must import its memory/,
		);
		assert.ok(snapFetchAt >= 0 && kernelDoneAt >= 0);
		assert.ok(
			snapFetchAt < kernelDoneAt - 40,
			`expected snapshot fetch (${snapFetchAt.toFixed(1)}ms) to start well before kernel compile finished (${kernelDoneAt.toFixed(1)}ms)`,
		);
	} finally {
		await new Promise<void>((r) => srv2.close(() => r()));
	}
});

// ===========================================================================
// Wave 2 Audit Regressions: Blockers 1-6, Mediums 7-13, and Nits 14-16
// ===========================================================================

function spyFs(inner: Fs): { fs: Fs; calls: string[] } {
	const calls: string[] = [];
	const fs: Fs = {
		getattr: (p) => { calls.push(`getattr:${p}`); return inner.getattr(p); },
		readdir: (p) => { calls.push(`readdir:${p}`); return inner.readdir(p); },
		open: (p, flags) => { calls.push(`open:${p}`); return inner.open(p, flags); },
		create: inner.create ? (p, mode) => { calls.push(`create:${p}`); return inner.create!(p, mode); } : undefined,
		mkdir: inner.mkdir ? (p, mode) => { calls.push(`mkdir:${p}`); return inner.mkdir!(p, mode); } : undefined,
		remove: inner.remove ? (p, dir) => { calls.push(`remove:${p}`); return inner.remove!(p, dir); } : undefined,
		rename: inner.rename ? (a, b) => { calls.push(`rename:${a}->${b}`); return inner.rename!(a, b); } : undefined,
		setattr: inner.setattr ? (p, a) => { calls.push(`setattr:${p}`); return inner.setattr!(p, a); } : undefined,
		readlink: inner.readlink ? (p) => { calls.push(`readlink:${p}`); return inner.readlink!(p); } : undefined,
		symlink: inner.symlink ? (t, p) => { calls.push(`symlink:${p}`); return inner.symlink!(t, p); } : undefined,
		link: inner.link ? (t, p) => { calls.push(`link:${p}`); return inner.link!(t, p); } : undefined,
		statfs: inner.statfs ? () => { calls.push("statfs"); return inner.statfs!(); } : undefined,
		close: inner.close ? () => { calls.push("close"); return inner.close!(); } : undefined,
	};
	return { fs, calls };
}

test("B1+B2 E2E: pre-SHA-256 mount side effects prevented (inline & worker), and worker streaming mounts succeed after verification", { skip: !existsSync(DIST_WASM) && "dist/unkernel.wasm missing" }, async () => {
	const mod = await loadKernelModule(pathToFileURL(DIST_WASM), { smp: false });
	const hostMem = new MemoryFs({ "hello.txt": "from-host-mount\n" });
	const vm1 = await createKernel({
		worker: true,
		kernel: mod,
		memoryMiB: 128,
		mounts: { "/mnt/host": hostMem },
		log: () => {},
	});
	try {
		const check = await vm1.exec("cat", ["/mnt/host/hello.txt"]);
		assert.equal(check.stdout, "from-host-mount\n");
		const snap = await vm1.snapshot({ stop: true });
		await vm1.exited;
		assert.ok(snap.devices.vsock?.mounts?.mounts.length === 1, "snapshot must carry /mnt/host");

		const encoded = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
		const goodSha = sha256Hex(encoded);
		const badSha = (goodSha[0] === "0" ? "1" : "0") + goodSha.slice(1);
		const srv = await startRangeServer(encoded);
		try {
			// B1: Inline mode with bad SHA-256 MUST NOT call any Fs method before SHA-256 fails!
			const inlineSpy = spyFs(new MemoryFs({ "hello.txt": "should-not-touch\n" }));
			await assert.rejects(
				() => createKernel({
					kernel: mod,
					mounts: { "/mnt/host": inlineSpy.fs },
					restore: { kind: "url", url: srv.url, sha256: badSha },
					log: () => {},
				}),
				/sha256 mismatch/,
			);
			assert.equal(inlineSpy.calls.length, 0, `inline bad-sha256 restore touched Fs: ${inlineSpy.calls.join(", ")}`);

			// B1+B2: Worker mode with bad SHA-256 MUST NOT call any Fs method before SHA-256 fails!
			const workerSpy = spyFs(new MemoryFs({ "hello.txt": "should-not-touch\n" }));
			await assert.rejects(
				() => createKernel({
					worker: true,
					kernel: mod,
					mounts: { "/mnt/host": workerSpy.fs },
					restore: { kind: "url", url: srv.url, sha256: badSha },
					log: () => {},
				}),
				/sha256 mismatch/,
			);
			assert.equal(workerSpy.calls.length, 0, `worker bad-sha256 restore touched Fs: ${workerSpy.calls.join(", ")}`);

			// B2: Worker mode streaming URL restore WITH mounts (+ an extra new mount) succeeds after SHA-256 verification!
			const restoredMem = new MemoryFs({ "hello.txt": "verified-worker-url\n" });
			const extraMem = new MemoryFs({ "extra.txt": "new-mount-ok\n" });
			const vm2 = await createKernel({
				worker: true,
				kernel: mod,
				mounts: { "/mnt/host": restoredMem, "/mnt/extra": extraMem },
				restore: { kind: "url", url: srv.url, sha256: goodSha },
				log: () => {},
			});
			try {
				assert.equal(vm2.mounts.has("/mnt/host"), true);
				const r1 = await vm2.exec("cat", ["/mnt/host/hello.txt"]);
				assert.equal(r1.stdout, "verified-worker-url\n");
				const r2 = await vm2.exec("cat", ["/mnt/extra/extra.txt"]);
				assert.equal(r2.stdout, "new-mount-ok\n");
			} finally {
				await vm2.stop({ reason: "test done" });
			}

			// B2: Worker mode ReadableStream restore WITH mounts succeeds!
			const vm3 = await createKernel({
				worker: true,
				kernel: mod,
				mounts: { "/mnt/host": new MemoryFs({ "hello.txt": "verified-worker-stream\n" }) },
				restore: chunkedStream(encoded, [8192, 32768]),
				log: () => {},
			});
			try {
				const r = await vm3.exec("cat", ["/mnt/host/hello.txt"]);
				assert.equal(r.stdout, "verified-worker-stream\n");
			} finally {
				await vm3.stop({ reason: "test done" });
			}

			// B2: Worker mode streaming restore with missing mount fails cleanly with mount mismatch!
			await assert.rejects(
				() => createKernel({
					worker: true,
					kernel: mod,
					restore: { kind: "url", url: srv.url, sha256: goodSha },
					log: () => {},
				}),
				/has a host file system at \/mnt\/host/,
			);

			// B2: Direct inline vsock.raw (no keep, no restoreMounts) still rejects mounts!
			await assert.rejects(
				() => createKernel({
					kernel: mod,
					vsock: { raw: { onPacket: () => {} } },
					restore: { kind: "url", url: srv.url, sha256: goodSha },
					log: () => {},
				}),
				/do not resume with vsock\.raw/,
			);
		} finally {
			await srv.close();
		}
	} finally {
		await vm1.stop({ reason: "cleanup" });
	}
});

test("B3: worker streaming restore with omitted cpus allocates shared ConsoleRing so SharedServer.attach cannot clobber kernel.poller", async () => {
	const snap = { ...makeFakeSnapshot(2 * CHUNK), cpus: 2, devices: {} };
	const encoded = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
	const posted: ToWorker[] = [];
	let workerHandler: ((m: ToWorker) => void) | undefined;
	let ownerHandler: ((m: FromWorker) => void) | undefined;
	const endpoint: WorkerEndpoint = {
		post(msg) {
			posted.push(msg);
			queueMicrotask(() => workerHandler?.(msg));
		},
		listen(h) { ownerHandler = h.message; },
		terminate() {},
	};
	const readFile = async () => new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0]);
	serveKernel(
		{ post: (m) => queueMicrotask(() => ownerHandler?.(m)), listen: (fn) => { workerHandler = fn; } },
		{ devices: coreDevices, readFile },
	);
	const platform = {
		defaultKernel: () => "fake://kernel.wasm",
		readFile,
		spawnWorker: () => endpoint,
		devices: coreDevices,
	};
	await assert.rejects(
		() => createKernelOn(platform, {
			worker: true,
			shared: true,
			// cpus intentionally omitted with a streaming ReadableStream restore!
			vsock: false,
			restore: chunkedStream(encoded, [4096]),
			log: () => {},
		}),
		/snapshot: the snapshot has 2 CPUs, this machine has 1/,
	);
	const bootMsg = posted.find((m): m is Extract<ToWorker, { t: "boot" }> => m.t === "boot");
	assert.ok(bootMsg, "expected boot message");
	assert.ok(bootMsg.spec.console instanceof SharedArrayBuffer, "consoleRing must be allocated for omitted-cpus streaming restore when shared");
});

test("B4: prepared handles are awaited closed before boot-error, vm.abandon posts abort after prepare, and SyncFileCursor closes file on constructor errors", async () => {
	// 1. Early failure in bootWorkerKernel (prepareKernelBoot throws on zram+zswap) closes prepared disk + snapshot BEFORE boot-error!
	{
		let diskClosed = false;
		let bootErrorAt = -1;
		let diskClosedAt = -1;
		let opfsClosedAt = -1;
		const snap = { ...makeFakeSnapshot(2 * CHUNK), cpus: 1, devices: {} };
		const encoded = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
		const mock = mockOpfsSyncFile(encoded);
		const origClose = mock.file.close.bind(mock.file);
		mock.file.close = () => { origClose(); opfsClosedAt = performance.now(); };

		let workerHandler: ((m: ToWorker) => void) | undefined;
		let ownerHandler: ((m: FromWorker) => void) | undefined;
		const testDevices = {
			disks: {
				async http() {
					await new Promise((r) => setTimeout(r, 25));
					return Object.assign(new BaseDisk(new ZeroBase(65536)), {
						close() { diskClosed = true; diskClosedAt = performance.now(); },
					});
				},
			},
			backends: {},
		};
		serveKernel(
			{
				post: (m) => {
					if (m.t === "boot-error") bootErrorAt = performance.now();
					queueMicrotask(() => ownerHandler?.(m));
				},
				listen: (fn) => { workerHandler = fn; },
			},
			{
				devices: testDevices,
				openOpfs: async () => ({ kind: "sync", file: mock.file }),
			},
		);
		const bootErrorP = new Promise<Extract<FromWorker, { t: "boot-error" }>>((resolve) => {
			ownerHandler = (m) => { if (m.t === "boot-error") resolve(m); };
		});
		workerHandler!({
			t: "prepare",
			disks: [{ kind: "http", url: "http://example.invalid/d.img", readOnly: true }],
			restore: { kind: "opfs", path: "snap/test.kwsnap3" },
		});
		// Trigger boot with conflicting zram + zswap so prepareKernelBoot throws immediately!
		workerHandler!({
			t: "boot",
			spec: {
				kernel: "fake://k.wasm",
				initrd: null,
				prepared: true,
				memoryMiB: 64,
				zram: true,
				zswap: true,
				statsIntervalMs: 500,
			},
		});
		const errMsg = await bootErrorP;
		assert.match(errMsg.message, /zram|zswap/);
		assert.equal(diskClosed, true, "prepared disk must be closed before boot-error");
		assert.equal(mock.closed(), true, "prepared OPFS snapshot must be closed before boot-error");
		assert.ok(diskClosedAt <= bootErrorAt, "disk close must finish before boot-error is posted");
		assert.ok(opfsClosedAt <= bootErrorAt, "OPFS close must finish before boot-error is posted");
	}

	// 2. Owner compile failure after sending "prepare": vm.abandon() must post { t: "abort" } before terminate()!
	{
		const events: string[] = [];
		const endpoint: WorkerEndpoint = {
			post(msg) { events.push(`post:${msg.t}`); },
			listen() {},
			terminate() { events.push("terminate"); },
		};
		const platform = {
			defaultKernel: () => "fake://broken-kernel.wasm",
			readFile: async () => { throw new Error("disk read failed"); },
			spawnWorker: () => endpoint,
			devices: coreDevices,
		};
		await assert.rejects(
			() => createKernelOn(platform, {
				worker: true,
				disks: [{ kind: "http", url: "http://example.invalid/d.img", readOnly: true }],
				log: () => {},
			}),
			/disk read failed/,
		);
		assert.deepEqual(events, ["post:prepare", "post:abort", "terminate"]);
	}

	// 3. NIT 16: non-snapshot loadKernelModule error must NOT be prefixed with "snapshot: "
	{
		const snap = { ...makeFakeSnapshot(2 * CHUNK), cpus: 1, devices: {} };
		const encoded = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
		const platform = {
			defaultKernel: () => "fake://bad.wasm",
			readFile: async () => { throw new TypeError("custom-kernel-error"); },
			devices: coreDevices,
		};
		await assert.rejects(
			() => createKernelOn(platform, {
				cpus: 1,
				vsock: false,
				restore: chunkedStream(encoded, [4096]),
				log: () => {},
			}),
			(e: Error) => {
				assert.match(e.message, /custom-kernel-error/);
				assert.doesNotMatch(e.message, /^snapshot:/);
				return true;
			},
		);
	}

	// 4. SyncFileCursor closes opened.file if getSize() throws or provided size is invalid
	{
		let closedOnThrow = false;
		await assert.rejects(
			() => openSnapshotSource(
				{ kind: "opfs", path: "snap/bad.kwsnap3" },
				{
					openOpfs: async () => ({
						kind: "sync",
						file: {
							getSize() { throw new Error("getSize boom"); },
							read() { return 0; },
							write() { return 0; },
							flush() {},
							close() { closedOnThrow = true; },
						},
					}),
				},
			),
			/getSize boom/,
		);
		assert.equal(closedOnThrow, true, "file.close() must run when getSize() throws");

		for (const badSize of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			let closed = false;
			await assert.rejects(
				() => openSnapshotSource(
					{ kind: "opfs", path: "snap/badsize.kwsnap3" },
					{
						openOpfs: async () => ({
							kind: "sync",
							size: badSize,
							file: {
								getSize() { return 0; },
								read() { return 0; },
								write() { return 0; },
								flush() {},
								close() { closed = true; },
							},
						}),
					},
				),
				/invalid OPFS file size/,
			);
			assert.equal(closed, true, `file.close() must run when size=${badSize} is invalid`);
		}
	}
});

test("B5: StreamCursor aborts stalled reader.read() immediately (both signals) and Kernel.boot respects this.result after restoreInto", async () => {
	// 1. Pre-aborted opts.signal rejects BEFORE calling openOpfs!
	{
		const ac = new AbortController();
		ac.abort(new Error("already aborted"));
		let openOpfsCalled = false;
		await assert.rejects(
			() => openSnapshotSource(
				{ kind: "opfs", path: "snap/never.kwsnap3" },
				{ signal: ac.signal, openOpfs: async () => { openOpfsCalled = true; throw new Error("should not call"); } },
			),
			/aborted/,
		);
		assert.equal(openOpfsCalled, false, "pre-aborted signal must not call openOpfs");
	}

	// 2. Stalled ReadableStream during restoreInto(): aborting per-call signal rejects immediately & cancels stream
	const snap = makeFakeSnapshot(2 * CHUNK);
	const encoded = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
	const hlen = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength).getUint32(8, true);
	const headerPrefixEnd = 12 + hlen + snap.input.byteLength;

	for (const which of ["call-signal", "open-signal"] as const) {
		let cancelled = false;
		let sentHeader = false;
		const stalled = new ReadableStream<Uint8Array>({
			pull(controller) {
				if (!sentHeader) {
					sentHeader = true;
					controller.enqueue(encoded.slice(0, headerPrefixEnd));
					return;
				}
				// Stall forever until cancelled
				return new Promise(() => {});
			},
			cancel() { cancelled = true; },
		});
		const openAc = new AbortController();
		const callAc = new AbortController();
		const opened = await openSnapshotSource(stalled, { signal: openAc.signal });
		const t0 = performance.now();
		setTimeout(() => (which === "call-signal" ? callAc : openAc).abort(new Error("stop now")), 20);
		await assert.rejects(
			() => opened.restoreInto(new Uint8Array(opened.header.memoryBytes), 0, callAc.signal),
			/aborted/,
		);
		const dt = performance.now() - t0;
		assert.ok(dt < 500, `${which}: expected prompt abort, took ${dt.toFixed(1)}ms`);
		assert.equal(cancelled, true, `${which}: reader.cancel() must have cancelled the stalled stream`);
	}

	// 3. Kernel.boot() checks this.result right after await src.restoreInto(...) (does not run onRestoreVerified / kw_resume!)
	if (existsSync(DIST_WASM)) {
		const mod = await loadKernelModule(pathToFileURL(DIST_WASM), { smp: false });
		const vm = await createKernel({ kernel: mod, memoryMiB: 64, vsock: false, log: () => {} });
		const liveSnap = await vm.snapshot({ stop: true });
		await vm.exited;
		const liveBytes = encodeSnapshot(liveSnap, { format: "kwsnap3", compression: "lz4" });
		const liveHlen = new DataView(liveBytes.buffer, liveBytes.byteOffset, liveBytes.byteLength).getUint32(8, true);
		const livePrefix = 12 + liveHlen + liveSnap.input.byteLength;

		let releaseTail!: () => void;
		let stage = 0;
		const gatedStream = new ReadableStream<Uint8Array>({
			async pull(controller) {
				if (stage === 0) {
					stage = 1;
					controller.enqueue(liveBytes.slice(0, livePrefix));
				} else if (stage === 1) {
					stage = 2;
					await new Promise<void>((r) => (releaseTail = r));
					controller.enqueue(liveBytes.slice(livePrefix));
				} else {
					controller.close();
				}
			},
		});
		let verifiedCalled = false;
		let startedCalled = false;
		const kernel = new Kernel({
			module: mod,
			restore: gatedStream,
			write: () => {},
			log: () => {},
			onStage: (s) => { if (s === "start") startedCalled = true; },
			onRestoreVerified: () => { verifiedCalled = true; },
		});
		const bootP = kernel.boot();
		// Wait until pull() hits stage 2 (inside restoreInto)
		while (!releaseTail) await new Promise((r) => setTimeout(r, 5));
		kernel.stop({ reason: "stopped mid-stream" });
		releaseTail();
		await assert.rejects(() => bootP, /stopped mid-stream/);
		assert.equal(verifiedCalled, false, "onRestoreVerified must not run when kernel.result is set");
		assert.equal(startedCalled, false, "kw_resume must not start when kernel.result is set");
	}
});

test("B6+M12+M13: HttpBase eager identity, persistent CowDisk lazyOpen guard, canonical DistroDisk identity, sha256 validation, and cache fallback", async () => {
	const size = 1024 * 1024;
	const img = new Uint8Array(size);
	new DataView(img.buffer).setUint32(1024, 0xe0f5e1e2, true);
	img.set(new TextEncoder().encode("kwroot"), 1024 + 64);
	const sha = sha256Hex(img);
	const srv = await startRangeServer(img, { etag: () => '"etag-eager"' });
	try {
		// B6: Eager open MUST NOT let caller identity override `${url} ${size} ${validator}`
		const eager = await HttpBase.open(srv.url, { size, identity: "attacker-override", prefetch: false });
		assert.equal(eager.identity, `${srv.url} ${size} "etag-eager"`);

		// B6: Persistent CowDisk with lazyOpen: true rejects without sha256 or ignoreValidator: true
		await assert.rejects(
			async () => webDevices.disks.http!({ kind: "http", url: srv.url, persist: "my-overlay", size, lazyOpen: true } as never, { log: () => {}, onDiskError: () => {}, index: 0 }),
			/lazyOpen on a persistent HTTP disk requires sha256 or ignoreValidator/,
		);
		await assert.rejects(
			() => openHttpDisk(srv.url, { persist: true, size, lazyOpen: true }),
			/lazyOpen on a persistent HTTP disk requires sha256 or ignoreValidator/,
		);
		const fakeStore: OverlayStore = {
			name: "fake",
			open: async () => ({ keys: new Set(), initialized: true, gen: 0, uid: "u1" }),
			getBlocks: async () => new Map(),
			save: async () => {},
			clear: async () => {},
		};
		const unpinnedLazy = await HttpBase.open(srv.url, { size, lazyOpen: true });
		await assert.rejects(
			() => new CowDisk(unpinnedLazy, { store: fakeStore }).open(),
			/lazyOpen on a persistent CowDisk requires sha256 or ignoreValidator/,
		);

		// B6: Persistent CowDisk with lazyOpen: true SUCCEEDS when sha256 OR ignoreValidator: true is supplied!
		const pinnedBySha = await HttpBase.open(srv.url, { size, lazyOpen: true, sha256: sha.toUpperCase() });
		assert.equal(pinnedBySha.identity, `${srv.url} ${size} sha256=${sha}`);
		await new CowDisk(pinnedBySha, { store: fakeStore }).open();

		const pinnedByIgnore = await HttpBase.open(srv.url, { size, lazyOpen: true, ignoreValidator: true });
		assert.equal(pinnedByIgnore.identity, `${srv.url} ${size} `);
		await new CowDisk(pinnedByIgnore, { store: fakeStore }).open();

		// B6: openDistro / openDistroDisk MUST NOT pass `distro ...` header string as HttpBase's identity when sha256 is absent
		const eagerDistro = await openNodeDistroDisk(srv.url, { prefetch: false });
		const canonicalId = eagerDistro.info.identity;
		const lazyWebDistro = await openWebDistroDisk(srv.url, { size, identity: canonicalId, lazyOpen: true });
		assert.ok(!((lazyWebDistro.inner as BaseDisk).base.identity ?? "").startsWith("distro "), "HttpBase identity must not be a distro string");
		assert.equal((lazyWebDistro.inner as BaseDisk).base.identity, `${srv.url} ${size} `);
		const lazyNodeDistro = await openNodeDistroDisk(srv.url, { size, identity: canonicalId, lazyOpen: true });
		assert.equal((lazyNodeDistro.inner as BaseDisk).base.identity, `${srv.url} ${size} `);
		const { disk: lazyOpenDistro } = await openDistro(
			{ kind: "http", url: srv.url, readOnly: true, size, identity: canonicalId, lazyOpen: true },
			coreDevices,
			{ log: () => {}, onDiskError: () => {} },
		);
		assert.equal((lazyOpenDistro.inner as BaseDisk).base.identity, `${srv.url} ${size} `);

		// M12: DistroDisk.open({ lazyOpen: true }) MUST fail closed on non-canonical identities!
		const baseDev = new BaseDisk(new ZeroBase(size));
		for (const badId of [
			"not-a-distro-id",
			`distro btrfs size=${size} uuid=${"0".repeat(32)} label=kwroot head=${"0".repeat(14)}`,
			`distro erofs size=${size} uuid=short label=kwroot head=${"0".repeat(14)}`,
			`distro erofs size=${size} uuid=${"0".repeat(32)} label=kwroot head=short`,
			`distro erofs size=${size} uuid=${"0".repeat(32)} label=kwroot`,
			`distro erofs size=${size} uuid=${"A".repeat(32)} label=kwroot head=${"0".repeat(14)}`,
		]) {
			await assert.rejects(
				() => DistroDisk.open(baseDev, { lazyOpen: true, identity: badId }),
				/invalid distro identity/,
				`expected "${badId}" to reject`,
			);
		}

		// M12: Consistent sha256 validation & lowercase normalization across BaseDisk, FileDisk, DistroDisk
		assert.throws(() => new BaseDisk(new ZeroBase(size), { sha256: "not-a-hash" }), /sha256 must be 64 hex digits/);
		assert.equal(new BaseDisk(new ZeroBase(size), { sha256: sha.toUpperCase() }).snapshotState().stamp, `sha256=${sha}`);
		await assert.rejects(() => DistroDisk.open(baseDev, { lazyOpen: true, identity: canonicalId, sha256: "xyz" }), /sha256 must be 64 hex digits/);
		const upperDistro = await DistroDisk.open(baseDev, { lazyOpen: true, identity: canonicalId, sha256: sha.toUpperCase() });
		assert.equal(upperDistro.info.sha256, sha);

		const tmpDir = mkdtempSync(path.join(os.tmpdir(), "unkernel-sha-"));
		try {
			const fpath = path.join(tmpDir, "disk.img");
			writeFileSync(fpath, new Uint8Array(4096));
			assert.throws(() => new FileDisk(fpath, { readOnly: true, sha256: "bad" }), /sha256 must be 64 hex digits/);
			const fd = new FileDisk(fpath, { readOnly: true, sha256: sha.toUpperCase() });
			try {
				assert.equal(fd.snapshotState().stamp, `sha256=${sha}`);
			} finally {
				fd.close();
			}
		} finally {
			rmSync(tmpDir, { recursive: true, force: true });
		}
	} finally {
		await srv.close();
	}

	// M13: HttpBase force-cache stale fallback to reload + lazyOpen first-read no-cache
	{
		const origFetch = globalThis.fetch;
		const seenCaches: Array<RequestCache | undefined> = [];
		let staleOnce = true;
		globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
			seenCaches.push(init?.cache);
			const range = (init?.headers as Record<string, string> | undefined)?.range ?? "bytes=0-262143";
			const m = /^bytes=(\d+)-(\d+)$/.exec(range)!;
			const start = Number(m[1]), end = Math.min(Number(m[2]), size - 1);
			if (init?.cache === "force-cache" && staleOnce) {
				staleOnce = false;
				// Return stale wrong total size -> must trigger reload fallback!
				return new Response(new Uint8Array(end - start + 1), {
					status: 206,
					headers: { "content-range": `bytes ${start}-${end}/${size + 4096}`, etag: '"stale"' },
				});
			}
			return new Response(img.slice(start, end + 1), {
				status: 206,
				headers: { "content-range": `bytes ${start}-${end}/${size}`, etag: '"fresh"' },
			});
		}) as typeof fetch;
		try {
			// 1. force-cache stale response falls back to reload!
			const fc = await HttpBase.open("http://cache-test.invalid/img", { size, lazyOpen: true, strict: true, cache: "force-cache", readAhead: false });
			const got = await fc.read(0, 4096);
			assert.deepEqual(got, img.subarray(0, 4096));
			assert.deepEqual(seenCaches, ["force-cache", "reload"]);

			// 2. lazyOpen without cache: first probing read uses "no-cache", subsequent read uses "force-cache"!
			seenCaches.length = 0;
			const def = await HttpBase.open("http://cache-test.invalid/img", { size, lazyOpen: true, strict: true, readAhead: false });
			await def.read(0, 4096);
			await def.read(256 * 1024, 4096);
			assert.deepEqual(seenCaches, ["no-cache", "force-cache"]);
		} finally {
			globalThis.fetch = origFetch;
		}
	}
});

test("M7: runCpu fatal() when go[0] is already GO_FAILED does not raise IPI_STOP on CPU 0", async () => {
	const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
	const i32 = new Int32Array(memory.buffer);
	const initFlagAddr = 64;
	const irqWord0Addr = 128;
	Atomics.store(i32, initFlagAddr >> 2, 0);
	Atomics.store(i32, irqWord0Addr >> 2, 0);
	const go = new Int32Array(new SharedArrayBuffer(16));
	// Simulate CPU 0 having already called terminateStandby() -> go[0] = GO_FAILED!
	Atomics.store(go, 0, GO_FAILED);

	const wasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
	const module = new WebAssembly.Module(wasm);
	const msgs: CpuMessage[] = [];
	await runCpu({
		cpu: 1, idle: 0n, go, waitInit: false, resume: true, module, memory, cpus: 2,
		initFlag: initFlagAddr, irqWord0: irqWord0Addr, epochMs: 0, jit: false, memory64: false,
		console: newConsoleRing(), consoleFull: "wait",
	}, { post: (m) => msgs.push(m) });
	assert.equal(msgs[0]?.t, "fatal");
	assert.equal(Atomics.load(i32, irqWord0Addr >> 2), 0, "fatal() after GO_FAILED must NOT raise IPI_STOP on CPU 0");
});

test("M8 E2E: streaming download delay does not shift restored guest monotonic clock (UP and SMP)", { skip: !existsSync(DIST_WASM) && "dist/unkernel.wasm missing" }, async () => {
	const smpMod = await loadKernelModule(pathToFileURL(DIST_WASM), { smp: true });
	const vm1 = await createKernel({ kernel: smpMod, cpus: 2, memoryMiB: 128, vsock: false, log: () => {} });
	try {
		let snap!: KernelSnapshot;
		for (let attempt = 0; attempt < 5; attempt++) {
			try {
				snap = await vm1.snapshot({ stop: true });
				break;
			} catch (e) {
				if (attempt === 4 || !/errno 16|busy|park/i.test((e as Error).message)) throw e;
				await new Promise((r) => setTimeout(r, 50));
			}
		}
		await vm1.exited;
		const encoded = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
		const hlen = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength).getUint32(8, true);
		const prefix = 12 + hlen + snap.input.byteLength;

		// Stream with a deliberate 220ms pause between header and body!
		let sent = 0;
		const slowStream = new ReadableStream<Uint8Array>({
			async pull(controller) {
				if (sent === 0) {
					sent = 1;
					controller.enqueue(encoded.slice(0, prefix));
				} else if (sent === 1) {
					sent = 2;
					await new Promise((r) => setTimeout(r, 220));
					controller.enqueue(encoded.slice(prefix));
				} else {
					controller.close();
				}
			},
		});
		const vm2 = await createKernel({
			kernel: smpMod,
			cpus: 2,
			vsock: false,
			restore: slowStream,
			log: () => {},
		});
		try {
			const restoredMs = vm2.kernel.wasi.monotonicMs();
			const delta = restoredMs - snap.monotonicMs;
			assert.ok(delta >= 0 && delta < 120, `restored monotonic clock shifted by ${delta.toFixed(1)}ms after 220ms stream delay (saved=${snap.monotonicMs.toFixed(1)}, now=${restoredMs.toFixed(1)})`);
			if (vm2.kernel.clockEpoch) {
				const cpuClockMs = performance.timeOrigin + performance.now() - vm2.kernel.clockEpoch[0]!;
				const cpuDelta = cpuClockMs - snap.monotonicMs;
				assert.ok(cpuDelta >= -1 && cpuDelta < 120, `SMP clockEpoch shifted by ${cpuDelta.toFixed(1)}ms`);
			}
		} finally {
			await vm2.stop({ reason: "test done" });
		}
	} finally {
		await vm1.stop({ reason: "cleanup" });
	}
});

test("M9+M11: header hardening (MAX_DEVS, inline overlay, v1 overlayBytes, monotonicMs<0, cumulative overlay cap), incremental overlay read, and NaN dstUsedEnd", async () => {
	const makeRaw = (magic: string, hdrObj: Record<string, unknown>, tail = new Uint8Array(0)): Uint8Array => {
		const hdr = new TextEncoder().encode(JSON.stringify(hdrObj));
		const buf = new Uint8Array(12 + hdr.length + tail.length);
		buf.set(new TextEncoder().encode(magic), 0);
		new DataView(buf.buffer).setUint32(8, hdr.length, true);
		buf.set(hdr, 12);
		buf.set(tail, 12 + hdr.length);
		return buf;
	};
	const baseHdr = {
		version: 3, pageSize: 4096, compression: "none",
		fingerprint: "x", cpus: 1, memory64: false, memoryBytes: CHUNK,
		monotonicMs: 0, consoleSize: 0, inputBytes: 0, pages: 0, disks: [], devices: {},
	};

	// 1. > MAX_DEVS (17 disks)
	const tooManyDisks = makeRaw("KWSNAP3\n", { ...baseHdr, disks: Array.from({ length: 17 }, (_, i) => ({ name: `d${i}`, identity: "x", gen: 0 })) });
	assert.throws(() => decodeSnapshot(tooManyDisks), /too many disks/);
	await assert.rejects(() => openSnapshotSource(tooManyDisks), /too many disks/);

	// 2. Inline d.overlay in JSON header
	const inlineOv = makeRaw("KWSNAP3\n", { ...baseHdr, disks: [{ name: "d0", identity: "x", gen: 0, overlay: {} }] });
	assert.throws(() => decodeSnapshot(inlineOv), /unexpected inline disk overlay/);
	await assert.rejects(() => openSnapshotSource(inlineOv), /unexpected inline disk overlay/);

	// 3. overlayBytes in v1 snapshot
	const v1Ov = makeRaw("KWSNAP1\n", {
		version: 1, fingerprint: "x", cpus: 1, memory64: false, memoryBytes: CHUNK,
		monotonicMs: 0, consoleSize: 0, inputBytes: 0, chunks: 0,
		disks: [{ name: "d0", identity: "x", gen: 0, overlayBytes: 16 }], devices: {},
	});
	assert.throws(() => decodeSnapshot(v1Ov), /not allowed in version 1/);
	await assert.rejects(() => openSnapshotSource(v1Ov), /not allowed in version 1/);

	// 4. Negative monotonicMs
	const negMono = makeRaw("KWSNAP3\n", { ...baseHdr, monotonicMs: -1 });
	assert.throws(() => decodeSnapshot(negMono), /invalid monotonicMs/);
	await assert.rejects(() => openSnapshotSource(negMono), /invalid monotonicMs/);

	// 5. Cumulative totalOverlayBytes > 512 MiB across 2 disks
	const bigTotal = makeRaw("KWSNAP3\n", {
		...baseHdr,
		disks: [
			{ name: "d0", identity: "x", gen: 0, overlayBytes: 300 * 1024 * 1024 },
			{ name: "d1", identity: "y", gen: 0, overlayBytes: 300 * 1024 * 1024 },
		],
	});
	assert.throws(() => decodeSnapshot(bigTotal), /total disk overlay length exceeds limit/);
	await assert.rejects(() => openSnapshotSource(bigTotal), /total disk overlay length exceeds limit/);

	// 6. Unknown-length stream claiming 512 MiB overlayBytes followed by 64 bytes -> fails quickly without 512 MiB allocation!
	const hugeStream = makeRaw(
		"KWSNAP3\n",
		{ ...baseHdr, disks: [{ name: "d0", identity: "x", gen: 0, overlayBytes: 512 * 1024 * 1024 }] },
		new Uint8Array(64),
	);
	const openedHuge = await openSnapshotSource(chunkedStream(hugeStream, [hugeStream.length]));
	await assert.rejects(() => openedHuge.restoreInto(new Uint8Array(CHUNK), 0), /invalid disk overlay length/);

	// 7. Aborting during overlay read preserves "aborted" (does NOT overwrite with "invalid disk overlay length")!
	const ovHeaderOnly = makeRaw("KWSNAP3\n", { ...baseHdr, disks: [{ name: "d0", identity: "x", gen: 0, overlayBytes: 4096 }] });
	let sentHdr = false;
	const stalledOv = new ReadableStream<Uint8Array>({
		pull(controller) {
			if (!sentHdr) { sentHdr = true; controller.enqueue(ovHeaderOnly); return; }
			return new Promise(() => {});
		},
	});
	const openedOv = await openSnapshotSource(stalledOv);
	const ac = new AbortController();
	setTimeout(() => ac.abort(), 15);
	await assert.rejects(() => openedOv.restoreInto(new Uint8Array(CHUNK), 0, ac.signal), /^Error: aborted$/);

	// 8. M11: NaN dstUsedEnd fails closed to clearing all stale destination bytes!
	const zeroSnap = { ...makeFakeSnapshot(2 * CHUNK), memory: new Uint8Array(2 * CHUNK), disks: [] };
	const encZero = encodeSnapshot(zeroSnap, { format: "kwsnap3", compression: "lz4" });
	const dst1 = new Uint8Array(2 * CHUNK).fill(0xab);
	restoreSnapshotMemory(dst1, zeroSnap.memory, Number.NaN);
	assert.deepEqual(dst1, zeroSnap.memory, "restoreSnapshotMemory(NaN) must clear all stale bytes");
	const dst2 = new Uint8Array(2 * CHUNK).fill(0xcd);
	const opZero = await openSnapshotSource(encZero);
	await opZero.restoreInto(dst2, Number.NaN);
	assert.deepEqual(dst2, zeroSnap.memory, "restoreInto(NaN) must clear all stale bytes");
});

test("M10+N16: multi-tab OPFS fallback, OPFS path/source hardening, SyncFileCursor clamping, OpfsDisk header size, and quiet data-disk module abort", async () => {
	// 1. isSnapshotSource & parseOpfsPath hardening
	assert.equal(isSnapshotSource({ kind: "opfs", path: ["ok", "snap"] }), true);
	assert.equal(isSnapshotSource({ kind: "opfs", path: ["ok", 123 as unknown as string] }), false);
	for (const badPath of [
		"a//b",
		"/a/b",
		"a/",
		"a/\x00b",
		"a/\nb",
		["a", ""],
		["a", "b/c"],
		["a", "\x00"],
		[] as string[],
		["a", 123 as unknown as string],
	]) {
		await assert.rejects(
			() => openSnapshotSource({ kind: "opfs", path: badPath }),
			/OPFS path/,
			`expected OPFS path ${JSON.stringify(badPath)} to reject`,
		);
	}

	// 2. SyncFileCursor clamps buggy read() returning > want
	const snap = makeFakeSnapshot(2 * CHUNK);
	const enc = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
	let buggyClosed = false;
	const buggyFile: OpfsSyncFile = {
		getSize: () => enc.byteLength,
		read(buf, opts) {
			const at = opts?.at ?? 0;
			if (at >= enc.byteLength) return 0;
			const n = Math.min(buf.byteLength, enc.byteLength - at);
			buf.set(enc.subarray(at, at + n), 0);
			return n + 500; // intentionally over-report!
		},
		write() { return 0; },
		flush() {},
		close() { buggyClosed = true; },
	};
	const opBuggy = await openSnapshotSource({ kind: "opfs", path: "snap/buggy" }, { openOpfs: async () => ({ kind: "sync", file: buggyFile }) });
	const dstBuggy = new Uint8Array(2 * CHUNK);
	await opBuggy.restoreInto(dstBuggy, 0);
	assert.deepEqual(dstBuggy, snap.memory);
	assert.equal(buggyClosed, true);

	// 3. Multi-tab OPFS native fallback: read-only -> default -> File.stream()
	const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
	const setMockOpfs = (createSync: (opts?: { mode?: string }) => Promise<OpfsSyncFile>) => {
		const fh = {
			createSyncAccessHandle: createSync,
			getFile: async () => ({ stream: () => chunkedStream(enc, [4096]) }),
		};
		const dir = {
			getDirectoryHandle: async () => dir,
			getFileHandle: async () => fh,
		};
		Object.defineProperty(globalThis, "navigator", {
			configurable: true,
			value: { storage: { getDirectory: async () => dir } },
		});
	};
	try {
		// Case A: mode: "read-only" succeeds
		const callsA: Array<string | undefined> = [];
		const mockA = mockOpfsSyncFile(enc);
		setMockOpfs(async (o) => { callsA.push(o?.mode); return mockA.file; });
		const opA = await openSnapshotSource({ kind: "opfs", path: "d/s.kwsnap3" });
		const dstA = new Uint8Array(2 * CHUNK);
		await opA.restoreInto(dstA, 0);
		assert.deepEqual(dstA, snap.memory);
		assert.deepEqual(callsA, ["read-only"]);

		// Case B: mode: "read-only" throws NoModificationAllowedError -> falls back to File.stream()!
		const callsB: Array<string | undefined> = [];
		setMockOpfs(async (o) => {
			callsB.push(o?.mode);
			throw Object.assign(new Error("locked"), { name: "NoModificationAllowedError" });
		});
		const opB = await openSnapshotSource({ kind: "opfs", path: "d/s.kwsnap3" });
		const dstB = new Uint8Array(2 * CHUNK);
		await opB.restoreInto(dstB, 0);
		assert.deepEqual(dstB, snap.memory);
		assert.deepEqual(callsB, ["read-only"]);

		// Case C: mode: "read-only" throws TypeError (unsupported options), default throws NoModificationAllowedError -> falls back to File.stream()!
		const callsC: Array<string | undefined> = [];
		setMockOpfs(async (o) => {
			callsC.push(o?.mode);
			if (o !== undefined) throw new TypeError("options unsupported");
			throw Object.assign(new Error("locked"), { name: "NoModificationAllowedError" });
		});
		const opC = await openSnapshotSource({ kind: "opfs", path: "d/s.kwsnap3" });
		const dstC = new Uint8Array(2 * CHUNK);
		await opC.restoreInto(dstC, 0);
		assert.deepEqual(dstC, snap.memory);
		assert.deepEqual(callsC, ["read-only", undefined]);
	} finally {
		if (origNavDesc) Object.defineProperty(globalThis, "navigator", origNavDesc);
		else delete (globalThis as { navigator?: unknown }).navigator;
	}

	// 4. M8: OpfsDisk decodeHeader aligns with beginFormat/grow (positive 512-byte multiple)
	for (const okSize of [512, 4096, 4608]) {
		const okSlot = encodeHeaderSlot({ v: 1, seq: 1, identity: "kwdata-v1", size: okSize, extent: 8 * 1024 * 1024, uid: "u", gen: 0, complete: true });
		assert.equal(decodeHeader(new Uint8Array([...okSlot, ...new Uint8Array(4096)]))?.size, okSize, `size=${okSize} must be accepted`);
	}
	for (const badSize of [0, -512, 513, 4097]) {
		const badSlot = encodeHeaderSlot({ v: 1, seq: 1, identity: "kwdata-v1", size: badSize, extent: 8 * 1024 * 1024, uid: "u", gen: 0, complete: true });
		assert.equal(decodeHeader(new Uint8Array([...badSlot, ...new Uint8Array(4096)])), null, `size=${badSize} must be rejected`);
	}

	// 5. NIT 16: webDevices.disks.data suppresses spurious fallback log when getModule() rejects (aborted boot)
	const logs: string[] = [];
	await assert.rejects(
		async () => webDevices.disks.data!(
			{ kind: "data", template: "bundled" } as never,
			{ getModule: () => Promise.reject(new Error("aborted")), log: (m) => logs.push(m), onDiskError: () => {}, index: 0 },
		),
		/aborted/,
	);
	assert.equal(logs.length, 0, `expected no spurious fallback log on aborted getModule(), got: ${logs.join("; ")}`);
});

// ---------------------------------------------------------------------------
// Wave 2 Re-Gate Regression Tests (Blockers 1–3, Mediums 4–8, NITs 10–13)
// ---------------------------------------------------------------------------

test("Re-gate B1+N14: encodeSnapshotV3 preserves non-zero pages at 4 GiB boundary (no >>> 2 wrap) including raw LZ4 blocks", async () => {
	// 4 GiB = 4,294,967,296 bytes: `mem.byteLength >>> 2 === 0`!
	const FOUR_GIB = 4 * 1024 * 1024 * 1024;
	const mem = new Uint8Array(new ArrayBuffer(FOUR_GIB));
	// Page 0: compressible pattern
	mem.fill(0x5a, 0, PAGE);
	// Last page (offset 4 GiB - 4096, page index 1,048,575): incompressible random bytes (exercises raw LZ4 zero-copy path)
	const rnd = makePrng(0xfeedface);
	const highPageOff = FOUR_GIB - PAGE;
	for (let i = 0; i < PAGE; i++) mem[highPageOff + i] = rnd() & 0xff;
	const expectedHigh = mem.slice(highPageOff, FOUR_GIB);

	const snap: KernelSnapshot = {
		version: 1,
		fingerprint: "mem64-4gib",
		cpus: 1,
		memory64: true,
		monotonicMs: 42,
		consoleSize: 0,
		memory: mem,
		input: new Uint8Array(0),
		disks: [],
		devices: {},
	};

	for (const compression of ["none", "lz4"] as const) {
		const enc = encodeSnapshot(snap, { format: "kwsnap3", compression });
		const hdr = parseSnapshotHeader(enc);
		assert.equal(hdr.memoryBytes, FOUR_GIB);
		assert.equal(hdr.units, 2, `compression=${compression} must preserve both page 0 and page 1,048,575`);
		const dst = new Uint8Array(new ArrayBuffer(FOUR_GIB));
		const opened = await openSnapshotSource(enc);
		await opened.restoreInto(dst, 0);
		assert.equal(dst[0], 0x5a);
		assert.equal(dst[PAGE - 1], 0x5a);
		assert.equal(dst[PAGE], 0);
		assert.deepEqual(dst.subarray(highPageOff, FOUR_GIB), expectedHigh);
	}
});

test("Re-gate B2+M4: HttpBase eager/lazy sha256 identity parity, unpinned lazy snapshot refusal, no caller identity spoofing, and post-probe latching", async () => {
	const size = 1024 * 1024;
	const img = new Uint8Array(size);
	img.fill(0x33, 0, 512 * 1024);
	img.fill(0x44, 512 * 1024);
	const sha = sha256Hex(img);
	let currentEtag = '"etag-v1"';
	const srv = await startRangeServer(img, { etag: () => currentEtag });
	try {
		// B2: Eager open with sha256 produces the EXACT SAME identity as lazyOpen with sha256,
		// while still enforcing HTTP validator consistency on subsequent range reads!
		const eagerSha = await HttpBase.open(srv.url, { size, sha256: sha.toUpperCase(), strict: true, prefetch: false, readAhead: false });
		const lazySha = await HttpBase.open(srv.url, { size, sha256: sha.toUpperCase(), strict: true, lazyOpen: true, readAhead: false });
		assert.equal(eagerSha.identity, `${srv.url} ${size} sha256=${sha}`);
		assert.equal(lazySha.identity, eagerSha.identity, "eager and lazy sha256-pinned identities must match");
		assert.equal(eagerSha.validator, '"etag-v1"', "eager open with sha256 must still latch HTTP validator");

		// Mutate server ETag: subsequent chunk read on eagerSha must still fail closed!
		currentEtag = '"etag-v2"';
		await assert.rejects(async () => eagerSha.read(512 * 1024, 4096), /changed since it was opened/);
		currentEtag = '"etag-v1"';

		// M4: Unpinned lazyOpen ignores caller identity override and refuses snapshotState/forkSnapshotState until probed
		const unpinned = await HttpBase.open(srv.url, { size, lazyOpen: true, strict: true, identity: "spoofed-identity", readAhead: false });
		assert.equal(unpinned.identity, `${srv.url} ${size} `, "caller identity must not override unpinned lazyOpen base identity");
		assert.equal(unpinned.validator, null);
		assert.throws(() => new BaseDisk(unpinned).snapshotState(), /snapshot requires sha256, ignoreValidator: true, or a probed HTTP validator/);
		assert.throws(() => new CowDisk(unpinned).snapshotState(), /snapshot requires sha256, ignoreValidator: true, or a probed HTTP validator/);
		assert.throws(() => new CowDisk(unpinned).forkSnapshotState(), /snapshot requires sha256, ignoreValidator: true, or a probed HTTP validator/);

		// BaseDisk WITH sha256 still snapshots cleanly with 0 probes!
		const reqBefore = srv.requests;
		assert.equal(new BaseDisk(unpinned, { sha256: sha }).snapshotState().stamp, `sha256=${sha}`);
		assert.equal(srv.requests, reqBefore);

		// First verified read latches real server ETag into validator + identity and unblocks snapshots!
		const buf = await unpinned.read(0, 4096);
		assert.equal(buf[0], 0x33);
		assert.equal(unpinned.validator, '"etag-v1"');
		assert.equal(unpinned.identity, `${srv.url} ${size} "etag-v1"`);
		assert.equal(new BaseDisk(unpinned).snapshotState().identity, `base ${srv.url} ${size} "etag-v1"`);
		assert.equal(new CowDisk(unpinned).snapshotState().identity, `base ${srv.url} ${size} "etag-v1"`);
		assert.ok(new CowDisk(unpinned).forkSnapshotState().identity.includes('"etag-v1"'));

		// ignoreValidator: true also ignores caller identity and allows snapshotState
		const ignored = await HttpBase.open(srv.url, { size, lazyOpen: true, ignoreValidator: true, identity: "spoofed-ignored" });
		assert.equal(ignored.identity, `${srv.url} ${size} `);
		assert.equal(new BaseDisk(ignored).snapshotState().identity, `base ${srv.url} ${size} `);

		// DistroDisk.snapshotState() MUST NOT swallow BaseDisk's LAZY_UNPINNED_HTTP refusal!
		const distroId = `distro erofs size=${size} uuid=${"0".repeat(32)} label=kwroot head=${"0".repeat(14)}`;
		const lazyDistroUnpinned = await openNodeDistroDisk(srv.url, { size, identity: distroId, lazyOpen: true });
		assert.throws(() => lazyDistroUnpinned.snapshotState(), /snapshot requires sha256, ignoreValidator: true, or a probed HTTP validator/);
		assert.match(snapshotDiskMismatch([{ name: srv.url, identity: distroId, gen: 0 }], [lazyDistroUnpinned]) ?? "", /snapshot requires sha256/);
		// With sha256: succeeds with 0 network requests
		const reqBeforeDistro = srv.requests;
		const lazyDistroSha = await openNodeDistroDisk(srv.url, { size, identity: distroId, sha256: sha, lazyOpen: true });
		assert.equal(lazyDistroSha.snapshotState().stamp, `sha256=${sha}`);
		assert.equal(srv.requests, reqBeforeDistro);
		// After first probed read: latches server ETag and snapshotState() succeeds with real stamp
		const probeBuf = new Uint8Array(4096);
		await lazyDistroUnpinned.read(0, [probeBuf]);
		assert.equal(lazyDistroUnpinned.snapshotState().stamp, `base ${srv.url} ${size} "etag-v1"`);
	} finally {
		await srv.close();
	}
});

test("Re-gate B3: WorkerKernel.abandon() awaits abort-ack after slow cleanupPrepared() closes prepared handles BEFORE terminate()", async () => {
	const snap = { ...makeFakeSnapshot(2 * CHUNK), cpus: 1, devices: {} };
	const encoded = encodeSnapshot(snap, { format: "kwsnap3", compression: "lz4" });
	const events: string[] = [];

	let workerHandler: ((m: ToWorker) => void) | undefined;
	let hostHandlers: { message(m: FromWorker): void; error(e: unknown): void; exit(): void } | undefined;
	let terminated = false;

	const endpoint: WorkerEndpoint = {
		post(msg) {
			events.push(`host->worker:${msg.t}`);
			queueMicrotask(() => { if (!terminated) workerHandler?.(msg); });
		},
		listen(h) { hostHandlers = h; },
		terminate() {
			terminated = true;
			events.push("terminate");
		},
	};

	const slowOpfs: OpfsSyncFile = {
		getSize: () => encoded.byteLength,
		read: (dst, opts) => {
			const at = opts?.at ?? 0;
			const n = Math.min(dst.byteLength, Math.max(0, encoded.byteLength - at));
			dst.set(encoded.subarray(at, at + n));
			return n;
		},
		write: () => 0,
		flush: () => {},
		close: () => { events.push("opfs-closed"); },
	};

	serveKernel({
		post(msg) {
			events.push(`worker->host:${msg.t}`);
			queueMicrotask(() => { if (!terminated) hostHandlers?.message(msg); });
		},
		listen(h) { workerHandler = h; },
	}, {
		devices: {
			disks: {
				http: async () => ({
					size: 4096,
					read: () => {},
					write: () => {},
					async close() {
						await new Promise((r) => setTimeout(r, 40));
						events.push("disk-closed");
					},
				} as never),
			},
			backends: {},
		},
		openOpfs: async () => ({ kind: "sync", file: slowOpfs, size: encoded.byteLength }),
	});

	const platform = {
		defaultKernel: () => "fake://broken-kernel.wasm",
		readFile: async () => {
			// Let "prepare" start opening handles in the worker before owner kernel load fails
			await new Promise((r) => setTimeout(r, 15));
			throw new Error("kernel compile failed");
		},
		spawnWorker: () => endpoint,
		devices: coreDevices,
	};

	await assert.rejects(
		() => createKernelOn(platform, {
			worker: true,
			cpus: 1,
			disks: [{ kind: "http", url: "http://example.invalid/d.img", readOnly: true }],
			restore: { kind: "opfs", path: "snap/test.kwsnap3" },
			log: () => {},
		}),
		/kernel compile failed/,
	);

	const diskIdx = events.indexOf("disk-closed");
	const opfsIdx = events.indexOf("opfs-closed");
	const ackIdx = events.indexOf("worker->host:abort-ack");
	const termIdx = events.indexOf("terminate");
	assert.ok(diskIdx !== -1, `disk-closed must run (events=${events.join(", ")})`);
	assert.ok(opfsIdx !== -1, `opfs-closed must run (events=${events.join(", ")})`);
	assert.ok(ackIdx !== -1, `abort-ack must be posted (events=${events.join(", ")})`);
	assert.ok(termIdx !== -1, `terminate must be called (events=${events.join(", ")})`);
	assert.ok(diskIdx < ackIdx && opfsIdx < ackIdx, `handles must close BEFORE abort-ack (events=${events.join(", ")})`);
	assert.ok(ackIdx < termIdx, `abort-ack must arrive BEFORE terminate (events=${events.join(", ")})`);
});

test("Re-gate M5: openIdbDataDisk closes IDBDatabase when template decode fails", async () => {
	const origIdbDesc = Object.getOwnPropertyDescriptor(globalThis, "indexedDB");
	let openedCount = 0;
	let closedCount = 0;
	const mockIdb = {
		open() {
			const req: Record<string, unknown> = {};
			queueMicrotask(() => {
				openedCount++;
				const db = {
					objectStoreNames: { contains: () => true },
					createObjectStore: () => ({}),
					transaction() {
						const tx: Record<string, unknown> = {
							abort() {},
							objectStore() {
								return {
									get() {
										const greq: Record<string, unknown> = {};
										queueMicrotask(() => {
											greq.result = undefined;
											(greq.onsuccess as (() => void) | undefined)?.();
											queueMicrotask(() => (tx.oncomplete as (() => void) | undefined)?.());
										});
										return greq;
									},
								};
							},
						};
						return tx;
					},
					close() { closedCount++; },
				};
				req.result = db;
				(req.onsuccess as (() => void) | undefined)?.();
			});
			return req;
		},
	};
	Object.defineProperty(globalThis, "indexedDB", { value: mockIdb, configurable: true, writable: true });
	try {
		await assert.rejects(
			() => openDataDisk({
				backend: "idb",
				name: "leak-test",
				version: "v1",
				template: () => Promise.reject(new Error("template-fetch-failed")),
				log: () => {},
			}),
			/template-fetch-failed/,
		);
		assert.ok(openedCount >= 1, "mock IDBDatabase should have been opened");
		assert.equal(closedCount, openedCount, "IDBDatabase must be closed when template decode fails");
	} finally {
		if (origIdbDesc) Object.defineProperty(globalThis, "indexedDB", origIdbDesc);
		else delete (globalThis as { indexedDB?: unknown }).indexedDB;
	}
});

test("Re-gate M6: parseSnapshotHeader and decodeSnapshot accept SharedArrayBuffer-backed Uint8Array views", () => {
	const snap = makeFakeSnapshot(2 * CHUNK);
	for (const opts of [{ format: "kwsnap1" as const }, { format: "kwsnap3" as const, compression: "lz4" as const }]) {
		const encoded = encodeSnapshot(snap, opts);
		const sab = new SharedArrayBuffer(encoded.byteLength);
		const view = new Uint8Array(sab);
		view.set(encoded);
		const hdr = parseSnapshotHeader(view);
		assert.equal(hdr.memoryBytes, snap.memory.byteLength);
		const dec = decodeSnapshot(view);
		assert.deepEqual(dec.memory, snap.memory);
	}
});

test("Re-gate M7: cold boot aborted or stopped during WebAssembly.instantiate() rejects and never invokes _start()", async () => {
	// Minimal Wasm module exporting memory (2 pages), wasm_host_irqs, ret_from_fork, and _start (which writes 1 to mem[0]).
	const bytes = new Uint8Array([
		0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
		// Type section: () -> ()
		0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
		// Import section: env.memory (min 1 page, unbounded max)
		0x02, 0x0f, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x00, 0x01,
		// Function section: 2 funcs (_start, ret_from_fork)
		0x03, 0x03, 0x02, 0x00, 0x00,
		// Global section: wasm_host_irqs = 64
		0x06, 0x06, 0x01, 0x7f, 0x00, 0x41, 0x40, 0x0b,
		// Export section: _start (func 0), ret_from_fork (func 1), wasm_host_irqs (global 0)
		0x07, 0x2b, 0x03,
		0x06, 0x5f, 0x73, 0x74, 0x61, 0x72, 0x74, 0x00, 0x00,
		0x0d, 0x72, 0x65, 0x74, 0x5f, 0x66, 0x72, 0x6f, 0x6d, 0x5f, 0x66, 0x6f, 0x72, 0x6b, 0x00, 0x01,
		0x0e, 0x77, 0x61, 0x73, 0x6d, 0x5f, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x69, 0x72, 0x71, 0x73, 0x03, 0x00,
		// Code section: _start stores 1 at mem[0], ret_from_fork is nop
		0x0a, 0x0e, 0x02,
		0x09, 0x00, 0x41, 0x00, 0x41, 0x01, 0x36, 0x02, 0x00, 0x0b,
		0x02, 0x00, 0x0b,
	]);
	const mod = await WebAssembly.compile(bytes);
	const origInstantiate = WebAssembly.instantiate;
	let releaseInst: (() => void) | undefined;
	(WebAssembly as unknown as { instantiate: typeof WebAssembly.instantiate }).instantiate = (async (m: WebAssembly.Module, imp?: WebAssembly.Imports) => {
		await new Promise<void>((r) => { releaseInst = r; });
		return origInstantiate(m, imp);
	}) as unknown as typeof WebAssembly.instantiate;
	const waitInst = async (): Promise<() => void> => {
		while (!releaseInst) await new Promise((r) => setTimeout(r, 2));
		const fn = releaseInst;
		releaseInst = undefined;
		return fn;
	};
	try {
		// Case 1: AbortSignal fires during instantiate
		let started = false;
		const ac = new AbortController();
		const k1 = new Kernel({ module: mod, memoryMiB: 1, memory64: false, write: () => {}, log: () => {}, onStage: (s) => { if (s === "start") started = true; } });
		const p1 = k1.boot(ac.signal);
		const rel1 = await waitInst();
		ac.abort();
		rel1();
		await assert.rejects(() => p1, /aborted/);
		assert.equal(started, false, "_start must not be called when signal aborts during instantiate");
		assert.equal(k1.u8()[0], 0, "_start body must never have executed");

		// Case 2: kernel.stop() called during instantiate
		const k2 = new Kernel({ module: mod, memoryMiB: 1, memory64: false, write: () => {}, log: () => {}, onStage: (s) => { if (s === "start") started = true; } });
		const p2 = k2.boot();
		const rel2 = await waitInst();
		k2.stop({ reason: "stopped during instantiate" });
		rel2();
		await assert.rejects(() => p2, /stopped during instantiate/);
		assert.equal(started, false, "_start must not be called when kernel stops during instantiate");
		assert.equal(k2.u8()[0], 0, "_start body must never have executed");
	} finally {
		WebAssembly.instantiate = origInstantiate;
	}
});

test("Re-gate N10+N11+N12+N13: unused ConsoleRingReader stopped on 1-CPU boot, fast kernel failure aborts stalled URL snapshot, monotonicMs overflow, SyncFileCursor NaN & r.body.getReader() error", async () => {
	// N10: Worker streaming restore with omitted cpus -> "started" reports cpus=1 -> unused ConsoleRingReader is closed
	{
		let capturedConsole: SharedArrayBuffer | undefined;
		let hostHandlers: { message(m: FromWorker): void; error(e: unknown): void; exit(): void } | undefined;
		const endpoint: WorkerEndpoint = {
			post(msg) {
				if (msg.t === "boot") {
					capturedConsole = msg.spec.console;
					queueMicrotask(() => hostHandlers?.message({
						t: "started",
						cmdline: "",
						memoryMiB: 64,
						memory64: false,
						stats: { cpus: 1, uptimeMs: 1, compileMs: 0 } as never,
						disks: [],
						skipped: [],
					}));
				} else if (msg.t === "stop") {
					queueMicrotask(() => hostHandlers?.exit());
				}
			},
			listen(h) { hostHandlers = h; },
			terminate() {},
		};
		const platform = {
			defaultKernel: () => "fake://k.wasm",
			readFile: async () => new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]),
			spawnWorker: () => endpoint,
			devices: coreDevices,
		};
		const vm = await createKernelOn(platform, {
			worker: true,
			restore: { kind: "url", url: "http://example.invalid/snap.kwsnap3" },
			log: () => {},
		});
		assert.ok(capturedConsole instanceof SharedArrayBuffer, "console ring should be allocated for unknown-cpus stream");
		assert.equal(new ConsoleRing(capturedConsole).closed, true, "unused ConsoleRingReader must be stopped & closed when stats.cpus <= 1");
		await vm.stop({ reason: "done" });
	}

	// N11: Fast kernel load failure aborts stalled URL snapshot fetch immediately (not waiting 2s!)
	{
		const origFetch = globalThis.fetch;
		let snapSignalAborted = false;
		globalThis.fetch = ((_input: unknown, init?: RequestInit) => new Promise((_res, rej) => {
			init?.signal?.addEventListener("abort", () => {
				snapSignalAborted = true;
				rej(new Error("aborted"));
			}, { once: true });
		})) as typeof fetch;
		try {
			const t0 = performance.now();
			await assert.rejects(
				() => createKernelOn({
					defaultKernel: () => "fake://fail.wasm",
					readFile: (src) => String(src).startsWith("fake://") ? Promise.reject(new Error("fast-kernel-fail")) : undefined,
					devices: coreDevices,
				}, {
					cpus: 1,
					restore: { kind: "url", url: "http://stalled.invalid/snap.kwsnap3" },
					log: () => {},
				}),
				/fast-kernel-fail/,
			);
			const elapsed = performance.now() - t0;
			assert.equal(snapSignalAborted, true, "stalled snapshot fetch signal must be aborted on kernel load failure");
			assert.ok(elapsed < 500, `expected prompt failure (<500ms), took ${elapsed.toFixed(1)}ms`);
		} finally {
			globalThis.fetch = origFetch;
		}
	}

	// N12: monotonicMs overflow beyond Math.floor(Number.MAX_SAFE_INTEGER / 1e6) rejected
	{
		const makeHdr = (monotonicMs: number): Uint8Array => {
			const hdr = new TextEncoder().encode(JSON.stringify({
				version: 3, pageSize: PAGE, compression: "none", fingerprint: "f",
				cpus: 1, memory64: false, memoryBytes: CHUNK, monotonicMs, inputBytes: 0, pages: 0, disks: [], devices: {},
			}));
			const out = new Uint8Array(12 + hdr.length);
			out.set(new TextEncoder().encode("KWSNAP3\n"), 0);
			new DataView(out.buffer).setUint32(8, hdr.length, true);
			out.set(hdr, 12);
			return out;
		};
		assert.equal(parseSnapshotHeader(makeHdr(9_007_199_254)).monotonicMs, 9_007_199_254);
		assert.throws(() => parseSnapshotHeader(makeHdr(9_007_199_255)), /invalid monotonicMs/);
	}

	// N13: SyncFileCursor handles NaN return from file.read() AND openSnapshotSource cancels r.body if getReader() throws
	{
		let nanClosed = false;
		const nanFile: OpfsSyncFile = {
			getSize: () => 64,
			read: () => Number.NaN,
			write: () => 0,
			flush: () => {},
			close: () => { nanClosed = true; },
		};
		await assert.rejects(
			() => openSnapshotSource({ kind: "opfs", path: "d/nan.kwsnap3" }, {
				openOpfs: async () => ({ kind: "sync", file: nanFile, size: 64 }),
			}),
			/unexpected end of OPFS file/,
		);
		assert.equal(nanClosed, true, "OPFS file must be closed on NaN read error");

		const origFetch = globalThis.fetch;
		let bodyCancelled = false;
		globalThis.fetch = (async () => ({
			ok: true,
			status: 200,
			body: {
				getReader() { throw new TypeError("body already locked"); },
				async cancel() { bodyCancelled = true; },
			},
		})) as unknown as typeof fetch;
		try {
			await assert.rejects(
				() => openSnapshotSource({ kind: "url", url: "http://locked.invalid/s.kwsnap3" }),
				/body already locked/,
			);
			assert.equal(bodyCancelled, true, "r.body must be cancelled when getReader() throws");
		} finally {
			globalThis.fetch = origFetch;
		}
	}
});
