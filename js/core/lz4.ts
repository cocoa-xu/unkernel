// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Cocoa <i@uwucocoa.moe>
// Fast, strictly bounds-checked raw LZ4 block compression and decompression
// for KWSNAP3 snapshots. Uses a tiny self-contained WebAssembly module for
// decompression (~2.8 GB/s in V8) with an identical pure-JS fallback when
// Wasm compilation is unavailable.

/** Largest uncompressed block handled by the Wasm LZ4 scratch memory (16 × 4 KiB pages). */
export const LZ4_MAX_BLOCK_BYTES = 65536;

const HASH_LOG = 14;
const HASH_SIZE = 1 << HASH_LOG;
const HASH_SHIFT = 32 - HASH_LOG;
const HASH_MULT = 2654435761;
const MIN_MATCH = 4;
const MAX_DISTANCE = 65535;
const MF_LIMIT = 12;
const LAST_LITERALS = 5;

let hashTable: Int32Array | undefined;

/**
 * Compress `src` as a raw LZ4 block into `dst`.
 * Returns the compressed byte length if it fits strictly within `dst`
 * (`<= dst.length`), or -1 if `src` does not compress into `dst`.
 */
export function lz4CompressBlock(src: Uint8Array, dst: Uint8Array): number {
	const len = src.length;
	const maxDst = dst.length;
	if (len === 0) {
		if (maxDst < 1) return -1;
		dst[0] = 0;
		return 1;
	}
	if (!hashTable) hashTable = new Int32Array(HASH_SIZE);
	hashTable.fill(-1);

	let sp = 0;
	let anchor = 0;
	let dp = 0;
	const mfLimit = len - MF_LIMIT;
	const matchLimit = len - LAST_LITERALS;

	while (sp <= mfLimit) {
		const v = src[sp]! | (src[sp + 1]! << 8) | (src[sp + 2]! << 16) | (src[sp + 3]! << 24);
		const h = Math.imul(v, HASH_MULT) >>> HASH_SHIFT;
		const ref = hashTable[h]!;
		hashTable[h] = sp;

		if (
			ref < 0 ||
			sp - ref > MAX_DISTANCE ||
			src[ref] !== src[sp] ||
			src[ref + 1] !== src[sp + 1] ||
			src[ref + 2] !== src[sp + 2] ||
			src[ref + 3] !== src[sp + 3]
		) {
			sp++;
			continue;
		}

		const litLen = sp - anchor;
		let ml = MIN_MATCH;
		while (sp + ml < matchLimit && src[ref + ml] === src[sp + ml]) ml++;
		const matchExtra = ml - MIN_MATCH;

		if (dp >= maxDst) return -1;
		dst[dp++] = ((litLen >= 15 ? 15 : litLen) << 4) | (matchExtra >= 15 ? 15 : matchExtra);
		if (litLen >= 15) {
			let rem = litLen - 15;
			while (rem >= 255) {
				if (dp >= maxDst) return -1;
				dst[dp++] = 255;
				rem -= 255;
			}
			if (dp >= maxDst) return -1;
			dst[dp++] = rem;
		}
		if (dp + litLen + 2 > maxDst) return -1;
		if (litLen > 32) {
			dst.set(src.subarray(anchor, sp), dp);
			dp += litLen;
		} else {
			for (let i = 0; i < litLen; i++) dst[dp++] = src[anchor + i]!;
		}
		const off = sp - ref;
		dst[dp++] = off & 0xff;
		dst[dp++] = (off >>> 8) & 0xff;
		if (matchExtra >= 15) {
			let rem = matchExtra - 15;
			while (rem >= 255) {
				if (dp >= maxDst) return -1;
				dst[dp++] = 255;
				rem -= 255;
			}
			if (dp >= maxDst) return -1;
			dst[dp++] = rem;
		}
		sp += ml;
		anchor = sp;
	}

	const litLen = len - anchor;
	const extraBytes = litLen >= 15 ? Math.floor((litLen - 15) / 255) + 1 : 0;
	if (dp + 1 + extraBytes + litLen > maxDst) return -1;
	dst[dp++] = (litLen >= 15 ? 15 : litLen) << 4;
	if (litLen >= 15) {
		let rem = litLen - 15;
		while (rem >= 255) {
			dst[dp++] = 255;
			rem -= 255;
		}
		dst[dp++] = rem;
	}
	if (litLen > 32) {
		dst.set(src.subarray(anchor, len), dp);
		dp += litLen;
	} else {
		for (let i = 0; i < litLen; i++) dst[dp++] = src[anchor + i]!;
	}
	return dp;
}

/**
 * Pure-JS strictly bounds-checked raw LZ4 block decompressor.
 * Throws on any truncation, out-of-bounds literal/match write, invalid offset,
 * trailing garbage, or output length mismatch.
 */
export function lz4DecompressBlockJs(
	src: Uint8Array,
	srcOff: number,
	srcLen: number,
	dst: Uint8Array,
	dstOff: number,
	expectedLen: number,
): void {
	if (
		!Number.isSafeInteger(srcOff) || !Number.isSafeInteger(srcLen) ||
		!Number.isSafeInteger(dstOff) || !Number.isSafeInteger(expectedLen) ||
		srcOff < 0 || srcLen < 0 || dstOff < 0 || expectedLen < 0 ||
		srcOff + srcLen > src.length || dstOff + expectedLen > dst.length
	) {
		throw new RangeError("lz4: invalid source or destination slice bounds");
	}
	if (expectedLen === 0) {
		if (srcLen === 0 || (srcLen === 1 && src[srcOff] === 0)) return;
		throw new Error("lz4: non-empty input for zero-length block");
	}
	let sp = srcOff;
	const sEnd = srcOff + srcLen;
	let dp = dstOff;
	const dEnd = dstOff + expectedLen;

	while (sp < sEnd) {
		if (dp === dEnd) throw new Error("lz4: trailing data after end of block");
		const token = src[sp++]!;
		let litLen = token >>> 4;
		if (litLen === 15) {
			let b: number;
			do {
				if (sp >= sEnd) throw new Error("lz4: truncated literal length");
				b = src[sp++]!;
				litLen += b;
				if (litLen > dEnd - dp) throw new Error("lz4: literal length exceeds output bounds");
			} while (b === 255);
		}
		if (litLen > sEnd - sp) throw new Error("lz4: truncated literal bytes");
		if (litLen > dEnd - dp) throw new Error("lz4: literal write exceeds output bounds");
		if (litLen >= 64) {
			dst.set(src.subarray(sp, sp + litLen), dp);
			sp += litLen;
			dp += litLen;
		} else {
			const lEnd = dp + litLen;
			while (dp < lEnd) dst[dp++] = src[sp++]!;
		}
		if (sp === sEnd) break;

		if (sEnd - sp < 2) throw new Error("lz4: truncated match offset");
		const offset = src[sp]! | (src[sp + 1]! << 8);
		sp += 2;
		if (offset === 0 || offset > dp - dstOff) throw new Error("lz4: invalid match offset");

		let matchLen = (token & 15) + MIN_MATCH;
		if (matchLen === 19) {
			let b: number;
			do {
				if (sp >= sEnd) throw new Error("lz4: truncated match length");
				b = src[sp++]!;
				matchLen += b;
				if (matchLen > dEnd - dp) throw new Error("lz4: match length exceeds output bounds");
			} while (b === 255);
		}
		if (matchLen > dEnd - dp) throw new Error("lz4: match write exceeds output bounds");

		const mStart = dp - offset;
		if (offset === 1 && matchLen >= 16) {
			dst.fill(dst[mStart]!, dp, dp + matchLen);
			dp += matchLen;
		} else if (offset >= matchLen && matchLen >= 64) {
			dst.copyWithin(dp, mStart, mStart + matchLen);
			dp += matchLen;
		} else {
			let mp = mStart;
			const mEnd = dp + matchLen;
			while (dp < mEnd) dst[dp++] = dst[mp++]!;
		}
	}

	if (dp !== dEnd) throw new Error(`lz4: output size mismatch (got ${dp - dstOff}, expected ${expectedLen})`);
}

// ---------------------------------------------------------------------------
// Self-contained WebAssembly LZ4 block decompressor.
// Linear memory: 2 pages (128 KiB):
//   [0, 65536)      compressed input
//   [65536, 131072) decompressed output
// Every load/store is strictly guarded by unsigned comparisons against
// [0, srcLen) and [65536, 65536 + expectedLen).

interface Lz4Wasm {
	src: Uint8Array;
	dst: Uint8Array;
	decompress(srcLen: number, expectedLen: number): number;
}

const WASM_ERRORS: Record<number, string> = {
	[-1]: "lz4: source length exceeds 64 KiB",
	[-2]: "lz4: expected length exceeds 64 KiB",
	[-3]: "lz4: truncated literal length",
	[-4]: "lz4: literal length exceeds output bounds",
	[-5]: "lz4: truncated literal bytes",
	[-6]: "lz4: literal write exceeds output bounds",
	[-7]: "lz4: truncated match offset",
	[-8]: "lz4: zero match offset",
	[-9]: "lz4: match offset out of bounds",
	[-10]: "lz4: truncated match length",
	[-11]: "lz4: match length exceeds output bounds",
	[-12]: "lz4: match write exceeds output bounds",
	[-13]: "lz4: output size mismatch",
	[-14]: "lz4: trailing data after end of block",
};

function buildLz4WasmBytes(): Uint8Array {
	const leb = (n: number): number[] => {
		const o: number[] = [];
		do {
			let b = n & 0x7f;
			n >>>= 7;
			if (n) b |= 0x80;
			o.push(b);
		} while (n);
		return o;
	};
	const sleb = (n: number): number[] => {
		const o: number[] = [];
		for (;;) {
			let b = n & 0x7f;
			n >>= 7;
			if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) {
				o.push(b);
				return o;
			}
			o.push(b | 0x80);
		}
	};
	const sec = (id: number, b: number[]): number[] => [id, ...leb(b.length), ...b];
	const str = (s: string): number[] => [s.length, ...Array.from(s, (ch) => ch.charCodeAt(0))];
	const I32 = 0x7f;
	const g = (i: number) => [0x20, i];
	const s = (i: number) => [0x21, i];
	const t = (i: number) => [0x22, i];
	const c = (n: number) => [0x41, ...sleb(n)];
	const l8 = [0x2d, 0, 0], l16 = [0x2f, 0, 0], l64 = [0x29, 0, 0];
	const s8 = [0x3a, 0, 0], s64 = [0x37, 0, 0];
	const mcopy = [0xfc, 0x0a, 0x00, 0x00], mfill = [0xfc, 0x0b, 0x00];
	const add = 0x6a, sub = 0x6b, and = 0x71, shrU = 0x76;
	const eqz = 0x45, eq = 0x46, ne = 0x47, ltU = 0x49, gtU = 0x4b, leU = 0x4d, geU = 0x4f;
	const block = [0x02, 0x40], loop = [0x03, 0x40], ifV = [0x04, 0x40], els = 0x05, end = 0x0b;
	const br = (d: number) => [0x0c, d], brIf = (d: number) => [0x0d, d], ret = 0x0f;

	// Locals:
	// 0: srcLen (param i32), 1: expectedLen (param i32)
	// 2: sp, 3: dp, 4: dEnd, 5: token, 6: len, 7: b, 8: mp, 9: endPtr, 10: off
	const body: number[] = [
		1, 9, I32,
		...g(0), ...c(LZ4_MAX_BLOCK_BYTES), gtU, ...ifV, ...c(-1), ret, end,
		...g(1), ...c(LZ4_MAX_BLOCK_BYTES), gtU, ...ifV, ...c(-2), ret, end,

		// expectedLen === 0: valid only for empty input or single 0x00 token.
		...g(1), eqz, ...ifV,
			...g(0), eqz, ...ifV, ...c(0), ret, end,
			...g(0), ...c(1), eq, ...ifV,
				...c(0), ...l8, eqz, ...ifV, ...c(0), ret, end,
			end,
			...c(-14), ret,
		end,

		...c(0), ...s(2),
		...c(65536), ...s(3),
		...c(65536), ...g(1), add, ...s(4),

		...block, ...loop,
			...g(2), ...g(0), geU, ...brIf(1),
			...g(3), ...g(4), eq, ...ifV, ...c(-14), ret, end,

			...g(2), ...l8, ...s(5),
			...g(2), ...c(1), add, ...s(2),

			// litLen
			...g(5), ...c(4), shrU, ...t(6),
			...c(15), eq, ...ifV,
				...loop,
					...g(2), ...g(0), geU, ...ifV, ...c(-3), ret, end,
					...g(2), ...l8, ...t(7),
					...g(6), add, ...s(6),
					...g(2), ...c(1), add, ...s(2),
					...g(6), ...g(4), ...g(3), sub, gtU, ...ifV, ...c(-4), ret, end,
					...g(7), ...c(255), eq, ...brIf(0),
				end,
			end,

			// bounds check literals
			...g(6), ...g(0), ...g(2), sub, gtU, ...ifV, ...c(-5), ret, end,
			...g(6), ...g(4), ...g(3), sub, gtU, ...ifV, ...c(-6), ret, end,

			// copy literals
			...g(6), ...ifV,
				...g(6), ...c(8), leU, ...ifV,
					...g(2), ...c(8), add, ...g(0), leU, ...ifV,
						...g(3), ...c(8), add, ...g(4), leU, ...ifV,
							...g(3), ...g(2), ...l64, ...s64,
							...g(2), ...g(6), add, ...s(2),
							...g(3), ...g(6), add, ...s(3),
							...br(2),
						end,
					end,
					...g(3), ...g(6), add, ...s(9),
					...loop,
						...g(3), ...g(2), ...l8, ...s8,
						...g(2), ...c(1), add, ...s(2),
						...g(3), ...c(1), add, ...t(3), ...g(9), ltU, ...brIf(0),
					end,
				els,
					...g(6), ...c(64), ltU, ...ifV,
						...g(3), ...g(6), add, ...s(9),
						...loop,
							...g(3), ...c(8), add, ...g(9), leU, ...ifV,
								...g(3), ...g(2), ...l64, ...s64,
								...g(2), ...c(8), add, ...s(2),
								...g(3), ...c(8), add, ...s(3),
								...br(1),
							end,
						end,
						...loop,
							...g(3), ...g(9), ltU, ...ifV,
								...g(3), ...g(2), ...l8, ...s8,
								...g(2), ...c(1), add, ...s(2),
								...g(3), ...c(1), add, ...s(3),
								...br(1),
							end,
						end,
					els,
						...g(3), ...g(2), ...g(6), ...mcopy,
						...g(2), ...g(6), add, ...s(2),
						...g(3), ...g(6), add, ...s(3),
					end,
				end,
			end,

			// End of block?
			...g(2), ...g(0), eq, ...brIf(1),
			...g(0), ...g(2), sub, ...c(2), ltU, ...ifV, ...c(-7), ret, end,
			...g(2), ...l16, ...s(10),
			...g(2), ...c(2), add, ...s(2),
			...g(10), eqz, ...ifV, ...c(-8), ret, end,
			...g(10), ...g(3), ...c(65536), sub, gtU, ...ifV, ...c(-9), ret, end,

			// matchLen
			...g(5), ...c(15), and, ...c(4), add, ...t(6),
			...c(19), eq, ...ifV,
				...loop,
					...g(2), ...g(0), geU, ...ifV, ...c(-10), ret, end,
					...g(2), ...l8, ...t(7),
					...g(6), add, ...s(6),
					...g(2), ...c(1), add, ...s(2),
					...g(6), ...g(4), ...g(3), sub, gtU, ...ifV, ...c(-11), ret, end,
					...g(7), ...c(255), eq, ...brIf(0),
				end,
			end,

			...g(6), ...g(4), ...g(3), sub, gtU, ...ifV, ...c(-12), ret, end,
			...g(3), ...g(10), sub, ...s(8),

			// Match copy:
			// 1) off >= 8: bulk copy or 8-byte copies
			...g(10), ...c(8), geU, ...ifV,
				...g(10), ...g(6), geU, ...ifV,
					...g(6), ...c(64), geU, ...ifV,
						...g(3), ...g(8), ...g(6), ...mcopy,
						...g(3), ...g(6), add, ...s(3),
						...br(3),
					end,
				end,
				...g(3), ...g(6), add, ...s(9),
				...g(9), ...c(8), add, ...g(4), leU, ...ifV,
					...loop,
						...g(3), ...g(8), ...l64, ...s64,
						...g(3), ...c(8), add, ...t(3),
						...g(8), ...c(8), add, ...s(8),
						...g(9), ltU, ...brIf(0),
					end,
					...g(9), ...s(3),
					...br(2),
				end,
				...loop,
					...g(3), ...c(8), add, ...g(9), leU, ...ifV,
						...g(3), ...g(8), ...l64, ...s64,
						...g(3), ...c(8), add, ...s(3),
						...g(8), ...c(8), add, ...s(8),
						...br(1),
					end,
				end,
				...loop,
					...g(3), ...g(9), ltU, ...ifV,
						...g(3), ...g(8), ...l8, ...s8,
						...g(3), ...c(1), add, ...s(3),
						...g(8), ...c(1), add, ...s(8),
						...br(1),
					end,
				end,
				...br(1),
			end,

			// 2) off === 1: RLE fill
			...g(10), ...c(1), eq, ...ifV,
				...g(6), ...c(16), geU, ...ifV,
					...g(3), ...g(8), ...l8, ...g(6), ...mfill,
					...g(3), ...g(6), add, ...s(3),
					...br(2),
				end,
			end,

			// 3) short overlapping copy (off < 8)
			...g(3), ...g(6), add, ...s(9),
			...loop,
				...g(3), ...g(8), ...l8, ...s8,
				...g(3), ...c(1), add, ...t(3),
				...g(8), ...c(1), add, ...s(8),
				...g(9), ltU, ...brIf(0),
			end,

			...br(0),
		end, end,

		...g(3), ...g(4), ne, ...ifV, ...c(-13), ret, end,
		...g(1),
		end,
	];

	return new Uint8Array([
		0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
		...sec(1, [1, 0x60, 2, I32, I32, 1, I32]),
		...sec(3, [1, 0]),
		...sec(5, [1, 1, 2, 2]),
		...sec(7, [2, ...str("memory"), 0x02, 0, ...str("lz4"), 0x00, 0]),
		...sec(10, [1, ...leb(body.length), ...body]),
	]);
}

let lz4Wasm: Lz4Wasm | null | undefined;

function getLz4Wasm(): Lz4Wasm | null {
	if (lz4Wasm !== undefined) return lz4Wasm;
	try {
		const inst = new WebAssembly.Instance(new WebAssembly.Module(buildLz4WasmBytes() as Uint8Array<ArrayBuffer>));
		const ex = inst.exports as { memory: WebAssembly.Memory; lz4: (srcLen: number, expectedLen: number) => number };
		const buf = ex.memory.buffer;
		lz4Wasm = {
			src: new Uint8Array(buf, 0, LZ4_MAX_BLOCK_BYTES),
			dst: new Uint8Array(buf, 65536, LZ4_MAX_BLOCK_BYTES),
			decompress: ex.lz4,
		};
	} catch {
		lz4Wasm = null;
	}
	return lz4Wasm;
}

/**
 * Decompress a raw LZ4 block of `src[srcOff .. srcOff + srcLen)` into a
 * view of length `expectedLen`. When Wasm acceleration is available and
 * `srcLen <= 65536 && expectedLen <= 65536`, returns a view into the module's
 * internal scratch buffer (valid until the next call); otherwise decompresses
 * into `fallbackDst` (which must have length >= `expectedLen`) and returns a
 * subarray of it.
 */
export function lz4DecompressScratch(
	src: Uint8Array,
	srcOff: number,
	srcLen: number,
	expectedLen: number,
	fallbackDst?: Uint8Array | (() => Uint8Array),
): Uint8Array {
	if (
		!Number.isSafeInteger(srcOff) || !Number.isSafeInteger(srcLen) || !Number.isSafeInteger(expectedLen) ||
		srcOff < 0 || srcLen < 0 || expectedLen < 0 || srcOff + srcLen > src.length
	) {
		throw new RangeError("lz4: invalid source bounds");
	}
	const w = srcLen <= LZ4_MAX_BLOCK_BYTES && expectedLen <= LZ4_MAX_BLOCK_BYTES ? getLz4Wasm() : null;
	if (w) {
		if (srcLen > 0) w.src.set(src.subarray(srcOff, srcOff + srcLen), 0);
		const got = w.decompress(srcLen, expectedLen);
		if (got !== expectedLen) throw new Error(WASM_ERRORS[got] ?? `lz4: decompression failed (${got})`);
		return w.dst.subarray(0, expectedLen);
	}
	const dst = typeof fallbackDst === "function" ? fallbackDst() : (fallbackDst ?? new Uint8Array(expectedLen));
	lz4DecompressBlockJs(src, srcOff, srcLen, dst, 0, expectedLen);
	return dst.subarray(0, expectedLen);
}

/**
 * Strictly bounds-checked raw LZ4 block decompression directly into
 * `dst[dstOff .. dstOff + expectedLen)`.
 */
export function lz4DecompressBlock(
	src: Uint8Array,
	srcOff: number,
	srcLen: number,
	dst: Uint8Array,
	dstOff: number,
	expectedLen: number,
): void {
	if (
		!Number.isSafeInteger(dstOff) || !Number.isSafeInteger(expectedLen) ||
		dstOff < 0 || expectedLen < 0 || dstOff + expectedLen > dst.length
	) {
		throw new RangeError("lz4: invalid destination bounds");
	}
	const w = srcLen <= LZ4_MAX_BLOCK_BYTES && expectedLen <= LZ4_MAX_BLOCK_BYTES ? getLz4Wasm() : null;
	if (w) {
		if (
			!Number.isSafeInteger(srcOff) || !Number.isSafeInteger(srcLen) ||
			srcOff < 0 || srcLen < 0 || srcOff + srcLen > src.length
		) {
			throw new RangeError("lz4: invalid source bounds");
		}
		if (srcLen > 0) w.src.set(src.subarray(srcOff, srcOff + srcLen), 0);
		const got = w.decompress(srcLen, expectedLen);
		if (got !== expectedLen) throw new Error(WASM_ERRORS[got] ?? `lz4: decompression failed (${got})`);
		if (expectedLen > 0) dst.set(w.dst.subarray(0, expectedLen), dstOff);
		return;
	}
	lz4DecompressBlockJs(src, srcOff, srcLen, dst, dstOff, expectedLen);
}
