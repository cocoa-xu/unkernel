// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Cocoa <i@uwucocoa.moe>
// Comprehensive unit, security/fuzz, and integration tests for N1-N4:
//   N1: Direct-to-WebAssembly.Memory streaming & OPFS snapshot restore
//   N2: KWSNAP3 4 KiB page granularity + bounded LZ4 block compression
//   N3: Zero-probe lazy HttpBase / DistroDisk / HttpDiskSpec open
//   N4: Overlapping worker disk/snapshot open with Wasm compile + SMP CPU pre-warming

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

import { BaseDisk, CowDisk, HttpBase, SparseBase, ZeroBase } from "../js/core/block.ts";
import { coreDevices } from "../js/core/devices.ts";
import { DistroDisk, openDistro } from "../js/core/distro.ts";
import { createKernelOn } from "../js/core/create-kernel.ts";
import { newConsoleRing } from "../js/core/console-ring.ts";
import { GO_FAILED, GO_READY_INIT, GO_RUN, GO_WAIT_INIT, runCpu, type CpuInit, type CpuMessage } from "../js/core/cpu.ts";
import { LZ4_MAX_BLOCK_BYTES, lz4CompressBlock, lz4DecompressBlock, lz4DecompressBlockJs } from "../js/core/lz4.ts";
import type { OpfsSyncFile } from "../js/core/opfs-disk.ts";
import {
	decodeSnapshot, encodeSnapshot, openSnapshotSource, parseSnapshotHeader, restoreSnapshotMemory,
	snapshotDiskMismatch, type KernelSnapshot,
} from "../js/core/snapshot.ts";
import { serveKernel } from "../js/core/worker-serve.ts";
import type { FromWorker, ToWorker, WorkerEndpoint } from "../js/core/worker-protocol.ts";
import { createKernel, loadKernelModule } from "../js/node.ts";
import { nodePlatform } from "../js/node/platform.ts";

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
