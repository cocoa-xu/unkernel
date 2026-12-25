// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// Machine snapshots: what Kernel.snapshot() returns and KernelConfig.restore
// takes, and a compact byte encoding of it.
//
// The kernel parks every task at a point where all of its state is in
// memory (arch/wasm/kernel/park.c), so a snapshot is the memory plus a few
// host values. Disks are not copied: the snapshot records each disk's
// identity and write generation (BlockDevice.snapshotState, core/block.ts),
// and a restore refuses disks that changed since. Forkable snapshots carry
// writable CowDisk overlays and check the base images. The other devices keep
// their host side's state (DeviceSnapshots): what the kernel told the host
// once (an attachment, an open mask, a stream state), which a restored
// kernel does not tell again. Connections do not survive: the kernel
// resets its vsock connections after a restore (kwvsock), and the network
// stack answers TCP segments of flows it does not know with RST; the names
// its backend handed out do (Wisp's fake addresses), so the guest's cached
// DNS answers and its new connections reach the same hosts. Detachable
// terminal sessions (tty.ts) do: the guest keeps them through that reset,
// and the snapshot lists them (`ttys`) for attach().

import { CowDisk, MAX_DEVS, decodeOverlay, encodeOverlay, isReadOnlyDisk, type BlockDevice, type DiskSnapshotState } from "./block.ts";
import type { CameraSnapshot } from "./camera.ts";
import { MAX_CPUS } from "./cpu.ts";
import type { DisplaySnapshot } from "./display.ts";
import type { InputSnapshot } from "./input.ts";
import { LZ4_MAX_BLOCK_BYTES, lz4CompressBlock, lz4DecompressScratch } from "./lz4.ts";
import type { OpfsSyncFile } from "./opfs-disk.ts";
import type { ShmSnapshot } from "./shm.ts";
import type { SerialSnapshot } from "./serial.ts";
import type { BluetoothSnapshot } from "./bluetooth.ts";
import type { UsbSnapshot } from "./usb.ts";
import type { SoundSnapshot } from "./sound.ts";
import type { TtySessionSnapshot } from "./tty.ts";
import type { VirtioTransportSnapshot } from "./virtio.ts";
import type { VsockSnapshot } from "./vsock.ts";
import { hasSimd } from "./simd.ts";
import { isZeroBytes } from "./zero-scan.ts";

/**
 * The host side of each device the machine had. A key is present when the
 * device was configured; its value is null if the kernel had not started
 * its driver yet (it then starts it after the restore, as at boot).
 */
export interface DeviceSnapshots {
	display?: DisplaySnapshot | null;
	input?: InputSnapshot | null;
	sound?: SoundSnapshot | null;
	/** The sound card's capture stream (the soundIn option). */
	soundIn?: SoundSnapshot | null;
	/** kwcam: the stream that was running (the camera option). */
	camera?: CameraSnapshot | null;
	vsock?: VsockSnapshot | null;
	shm?: ShmSnapshot | null;
	/**
	 * The MAC the guest's kwnet got, and its backend's state
	 * (NetBackend.saveState(): Wisp's fake addresses, which the guest's DNS
	 * caches still hold), absent when it keeps none.
	 */
	network?: { mac: number[]; backend?: Record<string, unknown> } | null;
	/**
	 * virtio-gpu (kwvirtio): the transport's state. A snapshot is refused
	 * while the device holds resources or commands (virtio-gpu.ts), so the
	 * model itself has nothing to keep.
	 */
	gpu?: { transport: VirtioTransportSnapshot[] } | null;
	/**
	 * kwserial: the port count and the ports the guest had open, which a
	 * restore hangs up. No port state. Not checked against the restoring
	 * machine (not one of DeviceKind): without the serial option its opens
	 * get ENODEV, and a machine saved without it never registered a port.
	 */
	serial?: SerialSnapshot | null;
	/**
	 * kwbt: the last controller id handed out. No controller state: the
	 * restored kernel drops its hci0, and whatever the restoring machine
	 * attaches comes as a new id. Not checked (not one of DeviceKind):
	 * restored without the option, the guest has no adapter.
	 */
	bluetooth?: BluetoothSnapshot | null;
	/**
	 * kwusb: the port count and the slots that had a device, which a
	 * restored guest sees disconnected. No device state; not checked against
	 * the restoring machine (not one of DeviceKind).
	 */
	usb?: UsbSnapshot | null;
}

/** The devices of DeviceSnapshots that a restore must find configured, or not, as saved. */
export type DeviceKind = "display" | "sound" | "soundIn" | "camera" | "vsock" | "shm" | "network" | "gpu";
const DEVICE_KINDS: readonly DeviceKind[] = ["display", "sound", "soundIn", "camera", "vsock", "shm", "network", "gpu"];

/** A saved machine (Kernel.snapshot()). */
export interface KernelSnapshot {
	version: 1;
	/** The kernel build it came from (Kernel.fingerprint); restore refuses another. */
	fingerprint: string;
	/**
	 * CPUs the machine had (absent: 1, as in snapshots from before SMP
	 * ones). A restore needs the same number: each task is held on its CPU.
	 */
	cpus?: number;
	memory64: boolean;
	/**
	 * All of the kernel's memory; the pages it reported free are zero. One of
	 * 2 GiB or more is on a SharedArrayBuffer where there is one.
	 */
	memory: Uint8Array;
	/** Bytes of free pages left out of `memory` (0 if the kernel reported none). */
	freeBytes?: number;
	/** The guest's monotonic clock at the snapshot, in ms; a restore continues from it. */
	monotonicMs: number;
	/** rows << 16 | cols, 0 = unknown. */
	consoleSize: number;
	/** Console input the guest had not read yet. */
	input: Uint8Array;
	/** The disks, in order (/dev/wda, wdb, ...); a fork needs the same base images. */
	disks: DiskSnapshotState[];
	/** The other devices (empty in snapshots from before devices were saved). */
	devices: DeviceSnapshots;
	/**
	 * The detachable terminal sessions (PtyOptions.detachable) the host had
	 * open at the snapshot point; attach() each in the restored machine
	 * within its detachTimeout. Absent when there were none (and in
	 * snapshots from before them).
	 */
	ttys?: TtySessionSnapshot[];
}

/**
 * Options of snapshot() (Kernel, KernelInstance, WorkerKernel).
 *
 * `commit` saves a machine without the risk of `stop: true`, whose stop
 * comes before the caller has stored the snapshot (a failed store then loses
 * the machine). The kernel waits at its consistent point (every task parked,
 * on SMP every other CPU held) while the host makes the disks durable and
 * then runs `commit(snapshot, signal)`, which stores the snapshot. Resolved:
 * the kernel stops there (exit kind "stopped", as with `stop`), and
 * snapshot() resolves. Rejected, or still pending after `commitTimeoutMs` of
 * awake time (awakeTimeout(): a frozen page does not count), or a disk that
 * did not become durable: the kernel goes on as after a snapshot without
 * `stop`, and snapshot() rejects with a SnapshotCommitError. `signal` aborts
 * when the snapshot is given up (the timeout, or the kernel ended); a commit
 * that stored something should then remove it, since the machine runs on
 * past it. Implies `stop`. In worker mode `commit` and `hold` run on the
 * owner's thread with the memory transferred there.
 *
 * `hold` (with `commit`) decides after a successful commit instead of the
 * stop: the kernel stays at its consistent point, the snapshot stored,
 * until the value `hold(snapshot, signal)` returns settles. "continue": the
 * kernel goes on as after a snapshot without `stop` (the stored snapshot is
 * then stale when the guest writes again, unless `forkDisks` saved its
 * overlays); "stop" (or anything else, a rejection too):
 * it stops there, as without `hold`. No timeout applies: the caller bounds
 * the hold. snapshot() resolves with the snapshot once it ends, also when
 * the kernel ended meanwhile (stop(), a worker that died: `signal` aborts
 * then; the snapshot was stored and the kernel never ran past it).
 *
 * Time: nothing runs in the guest while it waits, and when it goes on (a
 * failed commit, or a hold's "continue") its clocks have advanced by the
 * wait, as for a virtual machine paused by its hypervisor: its monotonic
 * clock (the host's) jumps by it, timers that expired meanwhile fire, and
 * its wall clock stays the host's. Should the host's monotonic clock have
 * fallen behind its wall clock over the wait (it may stop while a device
 * sleeps), the guest's monotonic clock is advanced by the difference, so
 * its wall clock stays right. A restore instead continues the monotonic
 * clock from the saved value and steps the wall clock (kernel/parking.md).
 */
export interface SnapshotOptions {
	/** Stop the kernel right after the copy (no task runs after it). */
	stop?: boolean;
	/** Store the snapshot before the kernel is given up (above). */
	commit?: (snapshot: KernelSnapshot, signal: AbortSignal) => unknown;
	/** How long `commit` may take, in ms of awake time (default SNAPSHOT_COMMIT_TIMEOUT_MS). */
	commitTimeoutMs?: number;
	/** After a successful commit: keep the kernel at its consistent point until this decides (above). */
	hold?: (snapshot: KernelSnapshot, signal: AbortSignal) => SnapshotHoldDecision | PromiseLike<SnapshotHoldDecision>;
	/**
	 * Have the guest write back its dirty file data and drop its clean file
	 * cache (page cache, unused dentries and inodes) on the way to the
	 * snapshot, so that the cache is not saved: the pages are free then and
	 * left out. The guest reads the files again when it next needs them.
	 * Default: true with `stop` or `commit` (a snapshot the machine stops
	 * at), false for one it runs on from. A kernel that cannot ignores it.
	 */
	dropCaches?: boolean;
	/** Capture writable in-memory CowDisk overlays so the snapshot can be restored more than once. */
	forkDisks?: boolean;
}

/** How a snapshot({ commit, hold }) hold ends: the kernel goes on, or stops at the snapshot. */
export type SnapshotHoldDecision = "stop" | "continue";

/**
 * The host's wall clock ran ahead of its monotonic clock by this much over
 * a hold (ms) before the guest's monotonic clock is advanced to match (a
 * device that slept; smaller differences are clock noise and NTP slewing).
 */
export const HOLD_CLOCK_LAG_MS = 1000;

/** snapshot({ commit })'s default commitTimeoutMs. */
export const SNAPSHOT_COMMIT_TIMEOUT_MS = 30000;

/**
 * A snapshot point refused for a host queue that is not empty (block
 * requests, network frames, vsock packets or a mount's request, shm
 * requests, virtio commands) is asked for again up to this many times,
 * each SNAPSHOT_BUSY_RETRY_MS after the kernel next suspends, before
 * snapshot() rejects. The kernel resumes every task in between and takes
 * what waits for it.
 */
export const SNAPSHOT_BUSY_RETRIES = 10;
export const SNAPSHOT_BUSY_RETRY_MS = 10;

/**
 * snapshot({ commit }) gave the snapshot up after the copy (the commit
 * rejected or timed out, or a disk did not become durable): the kernel runs
 * on, unless it ended meanwhile for another reason.
 */
export class SnapshotCommitError extends Error {
	/** The commit took longer than commitTimeoutMs. */
	readonly timedOut: boolean;
	constructor(message: string, opts: { timedOut?: boolean; cause?: unknown } = {}) {
		super(message, opts.cause === undefined ? undefined : { cause: opts.cause });
		this.name = "SnapshotCommitError";
		this.timedOut = !!opts.timedOut;
	}
}

/**
 * Call `fn` once `ms` of awake time has passed: counted in steps of `step`
 * ms, each adding at most two steps however late its timer fired, so a page
 * or worker frozen in the background (iOS, a discarded tab) does not use the
 * time up while it sleeps, and the timers that fire late and all at once
 * when it wakes do not beat the I/O it was waiting for. Returns a cancel
 * function.
 */
export function awakeTimeout(fn: () => void, ms: number, step = 1000): () => void {
	let left = ms, last = performance.now(), timer: ReturnType<typeof setTimeout> | undefined;
	const tick = () => {
		const now = performance.now();
		left -= Math.min(now - last, 2 * step);
		last = now;
		if (left <= 0) fn();
		else timer = setTimeout(tick, Math.min(step, left));
	};
	timer = setTimeout(tick, Math.min(step, ms));
	return () => clearTimeout(timer);
}

/**
 * Why a machine with the devices `present` (and the network MAC `mac`, if
 * set) cannot resume `saved`, or null if it can: the restored kernel has
 * exactly the drivers it had, so each device must be configured, or not,
 * as it was.
 */
export function snapshotDeviceMismatch(saved: DeviceSnapshots, present: Record<DeviceKind, boolean>, mac?: Uint8Array): string | null {
	for (const kind of DEVICE_KINDS) {
		const had = kind in saved && saved[kind] !== undefined;
		if (had && !present[kind]) return `the snapshot has a ${kind} device, which this machine is not given`;
		if (!had && present[kind]) return `the snapshot has no ${kind} device, but this machine is given one`;
	}
	const m = saved.network?.mac;
	if (m && mac && (m.length !== mac.length || m.some((b, i) => b !== mac[i])))
		return "the network device has another MAC than in the snapshot";
	return null;
}

/**
 * Why a machine with `cpus` CPUs cannot resume `saved`, or null if it can:
 * a task stays on the CPU it ran on (kernel/smp.md), so a restore needs
 * every CPU the snapshot had, and no more (an SMP kernel never starts CPUs
 * after its boot). Both counts are taken at most MAX_CPUS, as the kernel
 * runs on.
 */
export function snapshotCpuMismatch(saved: Pick<KernelSnapshot, "cpus">, cpus: number): string | null {
	const had = Math.min(saved.cpus ?? 1, MAX_CPUS);
	cpus = Math.min(cpus, MAX_CPUS);
	if (had === cpus) return null;
	return `the snapshot has ${had} CPU${had === 1 ? "" : "s"}, this machine has ${cpus}`;
}

const diskName = (i: number) => `wd${String.fromCharCode(97 + i)}`;

type HeaderDiskState = DiskSnapshotState & { overlayBytes?: number };

const hasOverlayState = (s: HeaderDiskState): boolean => s.overlay !== undefined || s.overlayBytes !== undefined;

/**
 * Why `disks` cannot resume `saved` (a snapshot's disks), or null if they
 * can: the same number of disks, each with the same identity, write
 * generation and stamp. A captured overlay instead needs a CowDisk over the
 * same base image. Mismatched disk contents could corrupt the guest filesystem.
 */
export function snapshotDiskMismatch(saved: HeaderDiskState[], disks: BlockDevice[]): string | null {
	const fork = saved.some(hasOverlayState);
	for (let i = 0; i < Math.max(saved.length, disks.length); i++) {
		const s = saved[i], d = disks[i];
		if (!d) return `disk ${diskName(i)} (${s!.name}) is missing: the snapshot has ${saved.length} disk(s), ${disks.length} given`;
		if (!s) return `disk ${diskName(i)} was not in the snapshot: it has ${saved.length} disk(s), ${disks.length} given`;
		if (typeof d.snapshotState !== "function") return `disk ${diskName(i)} cannot be checked against the snapshot (no snapshotState)`;
		const writable = !isReadOnlyDisk(d);
		if (s.adopt) {
			if (!writable) return `disk ${diskName(i)} (${s.name}) must be writable to restore an adoptable snapshot slot`;
			if (s.size !== undefined && d.size !== s.size)
				return `disk ${diskName(i)} (${s.name}) size ${d.size} does not match snapshot slot size ${s.size}`;
			continue;
		}
		const hasOv = hasOverlayState(s);
		if (hasOv && (!(d instanceof CowDisk) || !writable))
			return `disk ${diskName(i)} (${s.name}) needs a writable in-memory CowDisk to restore its overlay`;
		if (fork && !hasOv && writable)
			return `disk ${diskName(i)} (${s.name}) must be read-only to restore this snapshot`;
		let now: DiskSnapshotState;
		try {
			now = hasOv && d instanceof CowDisk ? d.forkSnapshotState() : d.snapshotState();
		} catch (e) {
			return `disk ${diskName(i)}: ${(e as Error).message}`;
		}
		if (now.identity !== s.identity)
			return `disk ${diskName(i)} (${now.name}) is not the disk of the snapshot (${s.name})`;
		if (now.gen !== s.gen)
			return `disk ${diskName(i)} (${now.name}) was written after the snapshot (generation ${now.gen}, the snapshot has ${s.gen})`;
		if ((now.stamp ?? "") !== (s.stamp ?? "")) return stampMismatch(`disk ${diskName(i)} (${now.name})`, s, now);
	}
	return null;
}

/**
 * Why a disk with the snapshot's identity and generation has another
 * stamp. A distro image's stamp is its SHA-256 when the caller gave one
 * (DistroDisk), else the underlying disk's, which differs between a file
 * and a URL of the same image: the message says which case it is.
 */
function stampMismatch(disk: string, s: DiskSnapshotState, now: DiskSnapshotState): string {
	const was = /^sha256=(.*)$/.exec(s.stamp ?? "")?.[1], is = /^sha256=(.*)$/.exec(now.stamp ?? "")?.[1];
	if (was && is) return `${disk} was given the SHA-256 ${is}, the snapshot's image has ${was}`;
	if (was) return `${disk}: the snapshot knows this image by its SHA-256 (${was}): give that as the distro's sha256`;
	if (is) return `${disk} was given a SHA-256, but the snapshot knows this image by its source (${s.stamp ?? "-"}): restore without sha256`;
	const changed = `${disk} was changed by another program after the snapshot (${s.stamp ?? "-"}, now ${now.stamp ?? "-"})`;
	return s.identity.startsWith("distro ") ? `${changed}, or it is the same image from another file or URL (a snapshot taken with the image's sha256 restores from any copy)` : changed;
}

const PAGE = 4096;
const CHUNK = 65536;
const LZ4_BLOCK_PAGES = 16; // 64 KiB max uncompressed LZ4 block
const MAX_HEADER_BYTES = 16 * 1024 * 1024;
const MAX_INPUT_BYTES = 16 * 1024 * 1024;
const MAX_OVERLAY_BYTES = 512 * 1024 * 1024;
const MAX_MEMORY32_BYTES = 4 * 1024 * 1024 * 1024; // 4 GiB (65536 Wasm pages)
const MAX_MEMORY64_BYTES = 64 * 1024 * 1024 * 1024; // 64 GiB sanity bound
const OPFS_SLAB_BYTES = 2 * 1024 * 1024;

/** Chunk state in `usedChunks`: 0 = zero, 1 = possibly non-zero (copySnapshotMemory), 2 = known non-zero (decoded KWSNAP). */
const USED_MAYBE = 1;
const USED_NONZERO = 2;

/**
 * For a snapshot memory this module filled (copySnapshotMemory,
 * decodeSnapshot, a copy for a worker): one byte per 64 KiB chunk, 0 where
 * the chunk is known to be zero, 1 where it may be non-zero, 2 where it was
 * decoded from a non-zero KWSNAP chunk table (no redundant isZeroChunk scan
 * needed on restore). Snapshot memories are not written after they are made.
 */
const usedChunks = new WeakMap<Uint8Array, Uint8Array>();

function usedOf(mem: Uint8Array): Uint8Array | undefined {
	const used = usedChunks.get(mem);
	return used && used.length === Math.ceil(mem.byteLength / CHUNK) ? used : undefined;
}

/** Snapshot memories this large or larger are shared (newSnapshotMemory). */
export const SHARED_SNAPSHOT_BYTES = 2 ** 31;

/**
 * A zeroed buffer for a snapshot memory of `bytes`. One of
 * SHARED_SNAPSHOT_BYTES or more is on a SharedArrayBuffer where there is
 * one (Node, a cross-origin isolated page): Chrome neither allocates a plain
 * ArrayBuffer of 2 GiB nor posts one ("The ArrayBuffer/ArrayBufferView size
 * exceeds the supported range"), but allocates a growable
 * SharedArrayBuffer of up to 4 GiB (a fixed-size one of 2 GiB fails too) and
 * posts it, shared rather than copied (Chrome 151, 2026-11-22). A shared
 * memory crosses threads as it is: snapshot memories are not written after
 * they are made.
 */
export function newSnapshotMemory(bytes: number): Uint8Array {
	if (bytes >= SHARED_SNAPSHOT_BYTES && typeof SharedArrayBuffer === "function")
		return new Uint8Array(new SharedArrayBuffer(bytes, { maxByteLength: bytes }), 0, bytes);
	return new Uint8Array(bytes);
}

/** What to transfer when posting snapshot memory `m`: its buffer, or nothing for a shared one. */
export function snapshotTransfer(m: Uint8Array): ArrayBuffer[] {
	return m.buffer instanceof ArrayBuffer ? [m.buffer] : [];
}

/** A snapshot to post to another thread: with its used chunks, which receivedSnapshot() takes back. */
export function sentSnapshot(s: KernelSnapshot): KernelSnapshot {
	const used = usedOf(s.memory);
	return used ? { ...s, usedChunks: used } as KernelSnapshot : s;
}

/**
 * Copy the kernel's memory for a snapshot, leaving out the pages the kernel
 * reported free (`free`: one bit per 4 KiB page, least significant bit
 * first, for the first `bits` pages): they stay zero in the copy, which
 * is what a restore gives them. Without `free` it is a plain copy.
 * Returns the copy and the bytes left out.
 */
export function copySnapshotMemory(mem: Uint8Array, free: Uint8Array | null, bits: number): { memory: Uint8Array; freeBytes: number } {
	const out = newSnapshotMemory(mem.byteLength); // zero, and untouched pages cost nothing
	if (!free || !bits) {
		out.set(mem);
		return { memory: out, freeBytes: 0 };
	}
	const used = new Uint8Array(Math.ceil(mem.byteLength / CHUNK));
	const pages = Math.min(bits, Math.floor(mem.byteLength / PAGE), free.length * 8);
	let runStart = -1, skipped = 0;
	const flush = (end: number) => {
		if (runStart >= 0) {
			out.set(mem.subarray(runStart * PAGE, end * PAGE), runStart * PAGE);
			used.fill(USED_MAYBE, Math.floor((runStart * PAGE) / CHUNK), Math.ceil((end * PAGE) / CHUNK));
		}
		runStart = -1;
	};
	for (let p = 0; p < pages;) {
		const b = free[p >> 3]!;
		if ((p & 7) === 0 && p + 8 <= pages && (b === 0 || b === 0xff)) {
			if (b === 0) { if (runStart < 0) runStart = p; } else { flush(p); skipped += 8; }
			p += 8;
			continue;
		}
		if (b & (1 << (p & 7))) { flush(p); skipped++; } else if (runStart < 0) runStart = p;
		p++;
	}
	flush(pages);
	if (pages * PAGE < mem.byteLength) {
		out.set(mem.subarray(pages * PAGE), pages * PAGE);
		used.fill(USED_MAYBE, Math.floor((pages * PAGE) / CHUNK));
	}
	usedChunks.set(out, used);
	return { memory: out, freeBytes: skipped * PAGE };
}

const MAGIC = "KWSNAP1\n";
const MAGIC_V3 = "KWSNAP3\n";
const MAGIC_LEN = 8;
const encoder = new TextEncoder();
const decoder = new TextDecoder();
/** TextDecoder.decode() rejects SharedArrayBuffer-backed views per WHATWG Encoding spec. */
const decodeUtf8 = (b: Uint8Array): string =>
	decoder.decode(b.buffer instanceof ArrayBuffer ? b : b.slice());
/** Maximum monotonicMs whose nanosecond conversion (`Math.round(ms * 1e6)`) stays within MAX_SAFE_INTEGER. */
const MAX_MONOTONIC_MS = Math.floor(Number.MAX_SAFE_INTEGER / 1e6);

function isZeroChunk(mem: Uint8Array, off: number): boolean {
	const words = new Int32Array(mem.buffer, mem.byteOffset + off, CHUNK / 4);
	for (let i = 0; i < words.length; i += 8)
		if (words[i]! | words[i + 1]! | words[i + 2]! | words[i + 3]! | words[i + 4]! | words[i + 5]! | words[i + 6]! | words[i + 7]!) return false;
	return true;
}

function isZeroUnindexedChunk(mem: Uint8Array, off: number): boolean {
	return isZeroBytes(mem, off, CHUNK);
}

/**
 * A snapshot as it arrived from another thread. Node 24's structured clone
 * gives a view of exactly 4 GiB a length of 0 (its buffer arrives whole,
 * 2026-11-22): take the buffer's length then.
 */
export function receivedSnapshot(s: KernelSnapshot): KernelSnapshot {
	const { usedChunks: used, ...rest } = s as KernelSnapshot & { usedChunks?: Uint8Array };
	const m = s.memory;
	const memory = m.byteLength === 0 && m.buffer.byteLength > 0 ? new Uint8Array(m.buffer) : m;
	if (used instanceof Uint8Array) usedChunks.set(memory, used);
	return memory === m && used === undefined ? s : { ...rest, memory };
}

/**
 * Copy a snapshot's memory over a fresh instance's (the same size), leaving
 * alone every 64 KiB chunk that is zero on both sides: an untouched page of
 * either buffer stays uncommitted, so a restore costs the host the
 * snapshot's used memory, not the machine's size. A chunk that is zero in
 * the snapshot and not in `dst` (a data segment instantiation applied) is
 * cleared; `dstUsedEnd` is the end of what `dst` may hold (the kernel
 * image's `_end`; 0 for a new buffer), everything above it being zero.
 * `dst` gets the snapshot's used chunks, as a snapshot memory of its own.
 *
 * Chunks already marked `USED_NONZERO` (decoded from a KWSNAP chunk table)
 * skip the redundant `isZeroChunk()` scan.
 */
export function restoreSnapshotMemory(dst: Uint8Array, src: Uint8Array, dstUsedEnd = dst.byteLength): void {
	if (dst.byteLength !== src.byteLength || src.byteLength % CHUNK || src.byteOffset % 4 || dst.byteOffset % 4) {
		if (src.byteLength > dst.byteLength)
			throw new RangeError(`snapshot memory size ${src.byteLength} exceeds destination ${dst.byteLength}`);
		dst.set(src);
		return;
	}
	const known = usedOf(src);
	// With a chunk map, scan just the marked pages and keep the cheap JS exit.
	const isZero = !known && hasSimd() ? isZeroUnindexedChunk : isZeroChunk;
	const used = new Uint8Array(src.byteLength / CHUNK);
	const clearEnd = Number.isFinite(dstUsedEnd) ? Math.min(Math.max(0, dstUsedEnd), dst.byteLength) : dst.byteLength;
	let runStart = -1;
	const flush = (end: number) => {
		if (runStart >= 0) dst.set(src.subarray(runStart, end), runStart);
		runStart = -1;
	};
	for (let off = 0, c = 0; off < src.byteLength; off += CHUNK, c++) {
		const k = known ? known[c]! : USED_MAYBE;
		if (k === USED_NONZERO || (k !== 0 && !isZero(src, off))) {
			if (runStart < 0) runStart = off;
			used[c] = USED_NONZERO;
			continue;
		}
		flush(off);
		if (off < clearEnd && !isZeroChunk(dst, off)) dst.fill(0, off, off + CHUNK);
	}
	flush(src.byteLength);
	usedChunks.set(dst, used);
}

// ---------------------------------------------------------------------------
// Snapshot sources (direct-to-WebAssembly.Memory streaming & OPFS restore)

/** A URL snapshot source (fetched and streamed directly into WebAssembly.Memory). */
export interface SnapshotUrlSource {
	kind: "url";
	/** Absolute URL (relative URLs are resolved against the page before crossing to a worker). */
	url: string;
	/** Optional expected SHA-256 hex digest (64 hex digits) of the encoded snapshot bytes. */
	sha256?: string;
	/** Optional HTTP fetch cache mode (default "default" when sha256 is set, else "no-cache"). */
	cache?: RequestCache;
	/** Optional headers for fetch(). */
	headers?: Record<string, string>;
}

/**
 * An OPFS file snapshot source: read directly inside the kernel worker via
 * `FileSystemSyncAccessHandle.read()` (falling back to `File.stream()` outside
 * dedicated workers).
 */
export interface SnapshotOpfsSource {
	kind: "opfs";
	/** Path inside `navigator.storage.getDirectory()` (slash-separated string or path segments). */
	path: string | readonly string[];
	/** Optional expected SHA-256 hex digest (64 hex digits) of the encoded snapshot bytes. */
	sha256?: string;
}

/**
 * An encoded snapshot source streamed directly into `WebAssembly.Memory`
 * without allocating a second full-RAM snapshot buffer.
 */
export type SnapshotSource =
	| SnapshotUrlSource
	| SnapshotOpfsSource
	| Uint8Array
	| ArrayBuffer
	| ReadableStream<Uint8Array>;

/** Accepted by `createKernel({ restore })` and `KernelConfig.restore`. */
export type RestoreSource = KernelSnapshot | SnapshotSource;

/** Options for `encodeSnapshot()`. */
export interface EncodeSnapshotOptions {
	/**
	 * Wire format:
	 * - `"kwsnap1"` / `"kwsnap2"` (default): 64 KiB chunks (`KWSNAP1\n`, version 1 or 2 with overlays)
	 * - `"kwsnap3"`: 4 KiB page granularity (`KWSNAP3\n`, version 3) with optional LZ4 compression
	 */
	format?: "kwsnap1" | "kwsnap2" | "kwsnap3";
	/** Block compression for `kwsnap3`: `"none"` (default) or `"lz4"`. */
	compression?: "none" | "lz4";
}

/** Parsed metadata from a KWSNAP1/KWSNAP2/KWSNAP3 header. */
export interface SnapshotHeader {
	version: 1 | 2 | 3;
	pageSize: number;
	compression: "none" | "lz4";
	fingerprint: string;
	cpus: number;
	memory64: boolean;
	memoryBytes: number;
	freeBytes: number;
	monotonicMs: number;
	consoleSize: number;
	inputBytes: number;
	/** Number of 64 KiB chunks (v1/v2) or 4 KiB pages (v3). */
	units: number;
	/** Number of compressed/raw page blocks (v3 with `compression: "lz4"`, else 0). */
	blocks: number;
	disks: HeaderDiskState[];
	devices: DeviceSnapshots;
	ttys?: TtySessionSnapshot[];
}

/** Sync or streaming OPFS file returned by `OpenSnapshotOptions.openOpfs`. */
export type OpfsSnapshotFile =
	| { kind: "sync"; file: OpfsSyncFile; size?: number }
	| { kind: "stream"; stream: ReadableStream<Uint8Array> };

/** Platform hooks for `openSnapshotSource()`. */
export interface OpenSnapshotOptions {
	signal?: AbortSignal;
	/** Read local `file:` URLs without fetch (Platform.readFile on Node). */
	readFile?: (src: URL | string) => Promise<Uint8Array> | undefined;
	/** Custom OPFS file opener (primarily for testing OPFS sync handles outside browsers). */
	openOpfs?: (segments: readonly string[]) => Promise<OpfsSnapshotFile>;
}

/**
 * A snapshot source whose header and unread console input have been parsed,
 * ready to stream its memory chunks/pages directly into `WebAssembly.Memory`.
 */
export interface OpenedSnapshotSource {
	readonly header: SnapshotHeader;
	readonly input: Uint8Array;
	/**
	 * Stream the snapshot's pages directly into `dst` (`new Uint8Array(memory.buffer)`),
	 * clear unwritten data-segment bytes in `[0, dstUsedEnd)`, decode any trailing disk
	 * overlays, verify exact EOF and optional SHA-256, and close the underlying source.
	 */
	restoreInto(dst: Uint8Array, dstUsedEnd?: number, signal?: AbortSignal): Promise<DiskSnapshotState[]>;
	/** Close the underlying handle/stream if restore will not run. */
	close(): Promise<void>;
}

/** Whether `x` is a decoded `KernelSnapshot` object (as returned by `snapshot()` / `decodeSnapshot()`). */
export function isKernelSnapshot(x: unknown): x is KernelSnapshot {
	return typeof x === "object" && x !== null && "memory" in x && (x as KernelSnapshot).memory instanceof Uint8Array;
}

/** Whether `x` is a `SnapshotSource` (URL, OPFS, bytes, or ReadableStream). */
export function isSnapshotSource(x: unknown): x is SnapshotSource {
	if (x instanceof Uint8Array || x instanceof ArrayBuffer) return true;
	if (typeof ReadableStream === "function" && x instanceof ReadableStream) return true;
	if (typeof x !== "object" || x === null) return false;
	const k = (x as { kind?: unknown }).kind;
	if (k === "url") return typeof (x as { url?: unknown }).url === "string";
	if (k === "opfs") {
		const p = (x as { path?: unknown }).path;
		return typeof p === "string" || (Array.isArray(p) && p.every((s) => typeof s === "string"));
	}
	return false;
}

// ---------------------------------------------------------------------------
// Incremental SHA-256 (FIPS 180-4) for streaming sha256 verification.

const SHA256_K = new Uint32Array([
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

class IncrementalSha256 {
	#h0 = 0x6a09e667;
	#h1 = 0xbb67ae85;
	#h2 = 0x3c6ef372;
	#h3 = 0xa54ff53a;
	#h4 = 0x510e527f;
	#h5 = 0x9b05688c;
	#h6 = 0x1f83d9ab;
	#h7 = 0x5be0cd19;
	#buf = new Uint8Array(64);
	#bufLen = 0;
	#totalBytes = 0;
	#w = new Uint32Array(64);

	update(data: Uint8Array, off = 0, len = data.length - off): void {
		if (len <= 0) return;
		this.#totalBytes += len;
		let p = off;
		const end = off + len;
		if (this.#bufLen > 0) {
			const take = Math.min(64 - this.#bufLen, len);
			this.#buf.set(data.subarray(p, p + take), this.#bufLen);
			this.#bufLen += take;
			p += take;
			if (this.#bufLen === 64) {
				this.#block(this.#buf, 0);
				this.#bufLen = 0;
			}
		}
		while (p + 64 <= end) {
			this.#block(data, p);
			p += 64;
		}
		if (p < end) {
			this.#buf.set(data.subarray(p, end), 0);
			this.#bufLen = end - p;
		}
	}

	#block(src: Uint8Array, off: number): void {
		const w = this.#w;
		for (let i = 0; i < 16; i++) {
			const j = off + i * 4;
			w[i] = ((src[j]! << 24) | (src[j + 1]! << 16) | (src[j + 2]! << 8) | src[j + 3]!) >>> 0;
		}
		for (let i = 16; i < 64; i++) {
			const x = w[i - 15]!, y = w[i - 2]!;
			const s0 = ((x >>> 7) | (x << 25)) ^ ((x >>> 18) | (x << 14)) ^ (x >>> 3);
			const s1 = ((y >>> 17) | (y << 15)) ^ ((y >>> 19) | (y << 13)) ^ (y >>> 10);
			w[i] = (w[i - 16]! + s0 + w[i - 7]! + s1) >>> 0;
		}
		let a = this.#h0, b = this.#h1, c = this.#h2, d = this.#h3;
		let e = this.#h4, f = this.#h5, g = this.#h6, h = this.#h7;
		for (let i = 0; i < 64; i++) {
			const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
			const ch = (e & f) ^ (~e & g);
			const t1 = (h + S1 + ch + SHA256_K[i]! + w[i]!) >>> 0;
			const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
			const maj = (a & b) ^ (a & c) ^ (b & c);
			const t2 = (S0 + maj) >>> 0;
			h = g; g = f; f = e; e = (d + t1) >>> 0;
			d = c; c = b; b = a; a = (t1 + t2) >>> 0;
		}
		this.#h0 = (this.#h0 + a) >>> 0;
		this.#h1 = (this.#h1 + b) >>> 0;
		this.#h2 = (this.#h2 + c) >>> 0;
		this.#h3 = (this.#h3 + d) >>> 0;
		this.#h4 = (this.#h4 + e) >>> 0;
		this.#h5 = (this.#h5 + f) >>> 0;
		this.#h6 = (this.#h6 + g) >>> 0;
		this.#h7 = (this.#h7 + h) >>> 0;
	}

	hex(): string {
		const bitsHi = Math.floor(this.#totalBytes / 0x20000000);
		const bitsLo = (this.#totalBytes * 8) >>> 0;
		const pad = this.#buf;
		pad[this.#bufLen++] = 0x80;
		if (this.#bufLen > 56) {
			pad.fill(0, this.#bufLen, 64);
			this.#block(pad, 0);
			this.#bufLen = 0;
		}
		pad.fill(0, this.#bufLen, 56);
		const dv = new DataView(pad.buffer);
		dv.setUint32(56, bitsHi, false);
		dv.setUint32(60, bitsLo, false);
		this.#block(pad, 0);
		const hs = [this.#h0, this.#h1, this.#h2, this.#h3, this.#h4, this.#h5, this.#h6, this.#h7];
		return hs.map((x) => x.toString(16).padStart(8, "0")).join("");
	}
}

function normalizeSha256(sha256: string | undefined): string | undefined {
	if (sha256 === undefined) return undefined;
	if (!/^[0-9a-fA-F]{64}$/.test(sha256))
		throw new Error(`snapshot: sha256 must be 64 hex digits (got "${sha256}")`);
	return sha256.toLowerCase();
}

// ---------------------------------------------------------------------------
// Header parsing & validation (shared by sync decodeSnapshot and streaming restore)

function parseHeaderJson(magic: string, headerBytes: Uint8Array): SnapshotHeader {
	if (magic !== MAGIC && magic !== MAGIC_V3) throw new Error("not an unkernel snapshot");
	let raw: unknown;
	try {
		raw = JSON.parse(decodeUtf8(headerBytes));
	} catch (e) {
		throw new Error(`snapshot: invalid header JSON: ${(e as Error).message}`, { cause: e });
	}
	if (typeof raw !== "object" || raw === null || Array.isArray(raw))
		throw new Error("snapshot: header must be an object");
	const h = raw as Record<string, unknown>;
	const ver = h.version;
	if (magic === MAGIC) {
		if (ver !== 1 && ver !== 2) throw new Error(`unsupported snapshot version ${String(ver)}`);
	} else {
		if (ver !== 3) throw new Error(`unsupported snapshot version ${String(ver)} for KWSNAP3`);
	}
	if (typeof h.fingerprint !== "string") throw new Error("snapshot: missing fingerprint");
	if (typeof h.memory64 !== "boolean") throw new Error("snapshot: missing memory64");
	const maxMem = h.memory64 ? MAX_MEMORY64_BYTES : MAX_MEMORY32_BYTES;
	const memoryBytes = h.memoryBytes;
	if (typeof memoryBytes !== "number" || !Number.isSafeInteger(memoryBytes) || memoryBytes <= 0 || memoryBytes % CHUNK !== 0 || memoryBytes > maxMem)
		throw new Error(`snapshot: invalid memoryBytes ${String(memoryBytes)}`);
	let cpus = 1;
	if (h.cpus !== undefined) {
		if (typeof h.cpus !== "number" || !Number.isInteger(h.cpus) || h.cpus < 1 || h.cpus > MAX_CPUS)
			throw new Error(`snapshot: invalid cpus ${String(h.cpus)}`);
		cpus = h.cpus;
	}
	if (h.monotonicMs !== undefined && (typeof h.monotonicMs !== "number" || !Number.isFinite(h.monotonicMs) || h.monotonicMs < 0 || h.monotonicMs > MAX_MONOTONIC_MS))
		throw new Error(`snapshot: invalid monotonicMs ${String(h.monotonicMs)}`);
	const monotonicMs = typeof h.monotonicMs === "number" ? h.monotonicMs : 0;
	const consoleSize = typeof h.consoleSize === "number" && Number.isInteger(h.consoleSize) && h.consoleSize >= 0 ? h.consoleSize : 0;
	const freeBytes = typeof h.freeBytes === "number" && Number.isSafeInteger(h.freeBytes) && h.freeBytes >= 0 ? h.freeBytes : 0;
	const inputBytes = h.inputBytes;
	if (typeof inputBytes !== "number" || !Number.isSafeInteger(inputBytes) || inputBytes < 0 || inputBytes > MAX_INPUT_BYTES)
		throw new Error(`snapshot: invalid inputBytes ${String(inputBytes)}`);

	let pageSize = CHUNK;
	let compression: "none" | "lz4" = "none";
	let units = 0;
	let blocks = 0;

	if (ver === 1 || ver === 2) {
		const chunks = h.chunks;
		const maxChunks = memoryBytes / CHUNK;
		if (typeof chunks !== "number" || !Number.isSafeInteger(chunks) || chunks < 0 || chunks > maxChunks)
			throw new Error(`snapshot: invalid chunk count ${String(chunks)}`);
		units = chunks;
	} else {
		if (h.pageSize !== PAGE) throw new Error(`snapshot: unsupported KWSNAP3 pageSize ${String(h.pageSize)}`);
		pageSize = PAGE;
		const comp = h.compression ?? "none";
		if (comp !== "none" && comp !== "lz4") throw new Error(`snapshot: unsupported compression ${String(comp)}`);
		compression = comp;
		const pages = h.pages;
		const maxPages = memoryBytes / PAGE;
		if (typeof pages !== "number" || !Number.isSafeInteger(pages) || pages < 0 || pages > maxPages)
			throw new Error(`snapshot: invalid page count ${String(pages)}`);
		units = pages;
		if (compression === "lz4") {
			const b = h.blocks;
			if (typeof b !== "number" || !Number.isSafeInteger(b) || b < 0 || b > pages)
				throw new Error(`snapshot: invalid block count ${String(b)}`);
			blocks = b;
		}
	}

	if (h.disks !== undefined && !Array.isArray(h.disks))
		throw new Error("snapshot: invalid disks list");
	const rawDisks: HeaderDiskState[] = Array.isArray(h.disks) ? (h.disks as HeaderDiskState[]) : [];
	if (rawDisks.length > MAX_DEVS)
		throw new Error(`snapshot: too many disks (${rawDisks.length}, max ${MAX_DEVS})`);
	let hasOverlay = false;
	let totalOverlayBytes = 0;
	for (const d of rawDisks) {
		if (!d || typeof d !== "object" || Array.isArray(d)) throw new Error("snapshot: invalid disk entry");
		if ("overlay" in d && (d as { overlay?: unknown }).overlay !== undefined)
			throw new Error("snapshot: unexpected inline disk overlay in header");
		if (d.overlayBytes !== undefined) {
			if (ver === 1) throw new Error("snapshot: disk overlay not allowed in version 1");
			if (!Number.isSafeInteger(d.overlayBytes) || d.overlayBytes <= 0 || d.overlayBytes > MAX_OVERLAY_BYTES)
				throw new Error("snapshot: invalid disk overlay length");
			totalOverlayBytes += d.overlayBytes;
			if (totalOverlayBytes > MAX_OVERLAY_BYTES)
				throw new Error("snapshot: total disk overlay length exceeds limit");
			hasOverlay = true;
		}
	}
	if (ver === 2 && !hasOverlay) throw new Error("snapshot: invalid disk overlay data");

	const devices = h.devices && typeof h.devices === "object" && !Array.isArray(h.devices)
		? h.devices as DeviceSnapshots
		: {};
	const ttys = Array.isArray(h.ttys)
		? (h.ttys as TtySessionSnapshot[]).filter((t) => t && typeof t.id === "string")
		: [];

	return {
		version: ver,
		pageSize,
		compression,
		fingerprint: h.fingerprint,
		cpus,
		memory64: h.memory64,
		memoryBytes,
		freeBytes,
		monotonicMs,
		consoleSize,
		inputBytes,
		units,
		blocks,
		disks: rawDisks,
		devices,
		...(ttys.length ? { ttys } : {}),
	};
}

/**
 * Synchronously parse only the `KWSNAP` header from encoded bytes, without
 * allocating guest memory. Useful for inspecting `cpus`, `memoryBytes`,
 * `devices`, etc. before booting.
 */
export function parseSnapshotHeader(bytes: Uint8Array): SnapshotHeader {
	if (bytes.byteLength < MAGIC_LEN + 4) throw new Error("not an unkernel snapshot");
	const magic = decodeUtf8(bytes.subarray(0, MAGIC_LEN));
	if (magic !== MAGIC && magic !== MAGIC_V3) throw new Error("not an unkernel snapshot");
	const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const hlen = dv.getUint32(MAGIC_LEN, true);
	if (hlen < 2 || hlen > MAX_HEADER_BYTES || MAGIC_LEN + 4 + hlen > bytes.byteLength)
		throw new Error("snapshot: truncated or invalid header");
	return parseHeaderJson(magic, bytes.subarray(MAGIC_LEN + 4, MAGIC_LEN + 4 + hlen));
}

// ---------------------------------------------------------------------------
// Byte cursors for direct-to-WebAssembly.Memory streaming

interface SnapshotCursor {
	/**
	 * Fast synchronous read when bytes are immediately available without yielding
	 * (always succeeds for in-memory bytes and OPFS SyncAccessHandle; succeeds for
	 * streams whenever the current buffered chunk holds at least `len` bytes).
	 * Returns `false` if the caller must await `readExactInto()`.
	 */
	tryReadExactInto(dst: Uint8Array, off: number, len: number, signal?: AbortSignal): boolean;
	readExactInto(dst: Uint8Array, off: number, len: number, signal?: AbortSignal): Promise<void>;
	/** Exact remaining byte count when known (in-memory bytes or OPFS file), else undefined (streams). */
	remaining?(): number;
	assertEof(signal?: AbortSignal): Promise<void>;
	assertSha256(): void;
	close(): Promise<void>;
}

class BytesCursor implements SnapshotCursor {
	#src: Uint8Array;
	#pos = 0;
	#sha: IncrementalSha256 | null;
	#expectedSha?: string;

	constructor(src: Uint8Array, expectedSha?: string) {
		this.#src = src;
		this.#expectedSha = expectedSha;
		this.#sha = expectedSha ? new IncrementalSha256() : null;
	}

	remaining(): number {
		return this.#src.byteLength - this.#pos;
	}

	tryReadExactInto(dst: Uint8Array, off: number, len: number, signal?: AbortSignal): boolean {
		if (signal?.aborted) throw new Error("aborted");
		if (len === 0) return true;
		if (this.#pos + len > this.#src.byteLength) throw new Error("snapshot: unexpected end of data");
		const slice = this.#src.subarray(this.#pos, this.#pos + len);
		dst.set(slice, off);
		this.#sha?.update(slice);
		this.#pos += len;
		return true;
	}

	async readExactInto(dst: Uint8Array, off: number, len: number, signal?: AbortSignal): Promise<void> {
		this.tryReadExactInto(dst, off, len, signal);
	}

	async assertEof(): Promise<void> {
		if (this.#pos !== this.#src.byteLength) throw new Error("snapshot: trailing data after end of snapshot");
	}

	assertSha256(): void {
		if (!this.#sha || !this.#expectedSha) return;
		const actual = this.#sha.hex();
		if (actual !== this.#expectedSha)
			throw new Error(`snapshot: sha256 mismatch (expected ${this.#expectedSha}, got ${actual})`);
	}

	async close(): Promise<void> {}
}

class SyncFileCursor implements SnapshotCursor {
	#file: OpfsSyncFile;
	#fileSize: number;
	#filePos = 0;
	#slab: Uint8Array;
	#bufPos = 0;
	#bufEnd = 0;
	#closed = false;
	#sha: IncrementalSha256 | null;
	#expectedSha?: string;

	constructor(file: OpfsSyncFile, size?: number, expectedSha?: string) {
		this.#file = file;
		const resolvedSize = size !== undefined ? size : file.getSize();
		if (typeof resolvedSize !== "number" || !Number.isSafeInteger(resolvedSize) || resolvedSize < 0)
			throw new RangeError(`snapshot: invalid OPFS file size ${String(resolvedSize)}`);
		this.#fileSize = resolvedSize;
		this.#slab = new Uint8Array(Math.min(OPFS_SLAB_BYTES, Math.max(4096, resolvedSize)));
		this.#expectedSha = expectedSha;
		this.#sha = expectedSha ? new IncrementalSha256() : null;
	}

	remaining(): number {
		return (this.#fileSize - this.#filePos) + (this.#bufEnd - this.#bufPos);
	}

	#refill(): number {
		const remain = this.#fileSize - this.#filePos;
		if (remain <= 0) return 0;
		const want = Math.min(this.#slab.byteLength, remain);
		const view = want === this.#slab.byteLength ? this.#slab : this.#slab.subarray(0, want);
		const raw = this.#file.read(view, { at: this.#filePos });
		if (!(raw > 0)) return 0;
		const n = Math.min(raw, want);
		this.#filePos += n;
		this.#bufPos = 0;
		this.#bufEnd = n;
		this.#sha?.update(this.#slab, 0, n);
		return n;
	}

	tryReadExactInto(dst: Uint8Array, off: number, len: number, signal?: AbortSignal): boolean {
		if (signal?.aborted) throw new Error("aborted");
		let written = 0;
		while (written < len) {
			if (this.#bufPos === this.#bufEnd) {
				if (this.#refill() === 0) throw new Error("snapshot: unexpected end of OPFS file");
			}
			const avail = this.#bufEnd - this.#bufPos;
			const take = Math.min(avail, len - written);
			dst.set(this.#slab.subarray(this.#bufPos, this.#bufPos + take), off + written);
			this.#bufPos += take;
			written += take;
		}
		return true;
	}

	async readExactInto(dst: Uint8Array, off: number, len: number, signal?: AbortSignal): Promise<void> {
		this.tryReadExactInto(dst, off, len, signal);
	}

	async assertEof(): Promise<void> {
		if (this.#bufPos !== this.#bufEnd || this.#filePos < this.#fileSize)
			throw new Error("snapshot: trailing data after end of snapshot");
	}

	assertSha256(): void {
		if (!this.#sha || !this.#expectedSha) return;
		const actual = this.#sha.hex();
		if (actual !== this.#expectedSha)
			throw new Error(`snapshot: sha256 mismatch (expected ${this.#expectedSha}, got ${actual})`);
	}

	async close(): Promise<void> {
		if (this.#closed) return;
		this.#closed = true;
		try { this.#file.close(); } catch {}
	}
}

class StreamCursor implements SnapshotCursor {
	#reader: ReadableStreamDefaultReader<Uint8Array>;
	#buf: Uint8Array | null = null;
	#bufPos = 0;
	#eof = false;
	#closed = false;
	#sha: IncrementalSha256 | null;
	#expectedSha?: string;

	constructor(reader: ReadableStreamDefaultReader<Uint8Array>, expectedSha?: string) {
		this.#reader = reader;
		this.#expectedSha = expectedSha;
		this.#sha = expectedSha ? new IncrementalSha256() : null;
	}

	tryReadExactInto(dst: Uint8Array, off: number, len: number, signal?: AbortSignal): boolean {
		if (signal?.aborted) throw new Error("aborted");
		if (len === 0) return true;
		if (!this.#buf || this.#buf.byteLength - this.#bufPos < len) return false;
		dst.set(this.#buf.subarray(this.#bufPos, this.#bufPos + len), off);
		this.#bufPos += len;
		if (this.#bufPos === this.#buf.byteLength) {
			this.#buf = null;
			this.#bufPos = 0;
		}
		return true;
	}

	async #readWithSignal(signal?: AbortSignal): Promise<ReadableStreamReadResult<Uint8Array>> {
		if (!signal) return this.#reader.read();
		if (signal.aborted) {
			void this.#reader.cancel(signal.reason).catch(() => {});
			throw new Error("aborted");
		}
		let onAbort: (() => void) | undefined;
		const abortP = new Promise<never>((_, reject) => {
			onAbort = () => {
				reject(new Error("aborted"));
				void this.#reader.cancel(signal.reason).catch(() => {});
			};
			signal.addEventListener("abort", onAbort, { once: true });
		});
		const readP = this.#reader.read();
		readP.catch(() => {});
		try {
			const res = await Promise.race([abortP, readP]);
			if (signal.aborted) throw new Error("aborted");
			return res;
		} finally {
			if (onAbort) signal.removeEventListener("abort", onAbort);
		}
	}

	async readExactInto(dst: Uint8Array, off: number, len: number, signal?: AbortSignal): Promise<void> {
		let written = 0;
		while (written < len) {
			if (signal?.aborted) throw new Error("aborted");
			if (this.#buf && this.#bufPos < this.#buf.byteLength) {
				const avail = this.#buf.byteLength - this.#bufPos;
				const take = Math.min(avail, len - written);
				dst.set(this.#buf.subarray(this.#bufPos, this.#bufPos + take), off + written);
				this.#bufPos += take;
				written += take;
				if (this.#bufPos === this.#buf.byteLength) {
					this.#buf = null;
					this.#bufPos = 0;
				}
				continue;
			}
			const { done, value } = await this.#readWithSignal(signal);
			if (done) {
				this.#eof = true;
				throw new Error("snapshot: unexpected end of stream");
			}
			if (!value || !value.byteLength) continue;
			this.#sha?.update(value);
			const take = Math.min(value.byteLength, len - written);
			dst.set(take === value.byteLength ? value : value.subarray(0, take), off + written);
			written += take;
			if (take < value.byteLength) {
				this.#buf = value;
				this.#bufPos = take;
			}
		}
	}

	async assertEof(signal?: AbortSignal): Promise<void> {
		if (this.#buf && this.#bufPos < this.#buf.byteLength)
			throw new Error("snapshot: trailing data after end of snapshot");
		if (this.#eof) return;
		for (;;) {
			if (signal?.aborted) throw new Error("aborted");
			const { done, value } = await this.#readWithSignal(signal);
			if (done) {
				this.#eof = true;
				return;
			}
			if (value && value.byteLength > 0)
				throw new Error("snapshot: trailing data after end of snapshot");
		}
	}

	assertSha256(): void {
		if (!this.#sha || !this.#expectedSha) return;
		const actual = this.#sha.hex();
		if (actual !== this.#expectedSha)
			throw new Error(`snapshot: sha256 mismatch (expected ${this.#expectedSha}, got ${actual})`);
	}

	async close(): Promise<void> {
		if (this.#closed) return;
		this.#closed = true;
		try {
			if (!this.#eof) await this.#reader.cancel();
		} catch {}
		try { this.#reader.releaseLock(); } catch {}
	}
}

interface OpfsFileHandleLike {
	getFile(): Promise<File>;
	createSyncAccessHandle?(opts?: { mode?: "readwrite" | "read-only" | "readwrite-unsafe" }): Promise<OpfsSyncFile>;
}
interface OpfsDirHandleLike {
	getDirectoryHandle(name: string, o?: { create?: boolean }): Promise<OpfsDirHandleLike>;
	getFileHandle(name: string, o?: { create?: boolean }): Promise<OpfsFileHandleLike>;
}

function parseOpfsPath(path: string | readonly string[]): string[] {
	if (typeof path === "string") {
		if (!path.length) throw new Error("snapshot: OPFS path must not be empty");
		const segs = path.split("/");
		for (const s of segs) {
			if (!s.length || s === "." || s === ".." || s.includes("\\") || /[\x00-\x1f\x7f]/.test(s))
				throw new Error(`snapshot: invalid OPFS path segment ${JSON.stringify(s)}`);
		}
		return segs;
	}
	if (!Array.isArray(path) || !path.length) throw new Error("snapshot: OPFS path must not be empty");
	const segs: string[] = [];
	for (const s of path) {
		if (typeof s !== "string" || !s.length || s === "." || s === ".." || s.includes("/") || s.includes("\\") || /[\x00-\x1f\x7f]/.test(s))
			throw new Error(`snapshot: invalid OPFS path segment ${JSON.stringify(s)}`);
		segs.push(s);
	}
	return segs;
}

async function openOpfsNative(segments: readonly string[]): Promise<OpfsSnapshotFile> {
	if (typeof navigator === "undefined" || typeof navigator.storage?.getDirectory !== "function")
		throw new Error("snapshot: OPFS is not available in this environment");
	let dir = await navigator.storage.getDirectory() as unknown as OpfsDirHandleLike;
	for (let i = 0; i < segments.length - 1; i++)
		dir = await dir.getDirectoryHandle(segments[i]!, { create: false });
	const fh = await dir.getFileHandle(segments.at(-1)!, { create: false });
	if (typeof fh.createSyncAccessHandle === "function") {
		try {
			return { kind: "sync", file: await fh.createSyncAccessHandle({ mode: "read-only" }) };
		} catch (e) {
			const name = (e as { name?: string })?.name;
			if (name === "TypeError") {
				try {
					return { kind: "sync", file: await fh.createSyncAccessHandle() };
				} catch (e2) {
					const name2 = (e2 as { name?: string })?.name;
					if (name2 !== "NoModificationAllowedError" && name2 !== "TypeError") throw e2;
				}
			} else if (name !== "NoModificationAllowedError") {
				throw e;
			}
		}
	}
	const file = await fh.getFile();
	return { kind: "stream", stream: file.stream() as ReadableStream<Uint8Array> };
}

/**
 * Scatter `pageCount` contiguous 4 KiB pages from `src` (starting at offset 0)
 * into `dst` at the validated page indices `pageIdxs[0 .. pageCount - 1]`,
 * coalescing contiguous page runs into single `dst.set()` calls.
 */
function scatterPages(src: Uint8Array, pageIdxs: Uint32Array, pageCount: number, dst: Uint8Array): void {
	let j = 0;
	while (j < pageCount) {
		const startIdx = pageIdxs[j]!;
		let end = j + 1;
		while (end < pageCount && pageIdxs[end] === startIdx + (end - j)) end++;
		dst.set(src.subarray(j * PAGE, end * PAGE), startIdx * PAGE);
		j = end;
	}
}

const OVERLAY_INCREMENTAL_THRESHOLD = 1048576; // 1 MiB

async function readOverlayBytes(cursor: SnapshotCursor, overlayBytes: number, sig?: AbortSignal): Promise<Uint8Array> {
	const rem = cursor.remaining?.();
	if (rem !== undefined) {
		if (overlayBytes > rem) throw new Error("snapshot: invalid disk overlay length");
		const ovBuf = new Uint8Array(overlayBytes);
		await cursor.readExactInto(ovBuf, 0, overlayBytes, sig);
		return ovBuf;
	}
	if (overlayBytes <= OVERLAY_INCREMENTAL_THRESHOLD) {
		const ovBuf = new Uint8Array(overlayBytes);
		await cursor.readExactInto(ovBuf, 0, overlayBytes, sig);
		return ovBuf;
	}
	// Unknown stream length & large declared overlayBytes: read incrementally
	// so an unverified/truncated header cannot pre-allocate 512 MiB upfront.
	const parts: Uint8Array[] = [];
	let got = 0;
	let chunkCap = 65536;
	while (got < overlayBytes) {
		const want = Math.min(chunkCap, overlayBytes - got);
		const chunk = new Uint8Array(want);
		await cursor.readExactInto(chunk, 0, want, sig);
		parts.push(chunk);
		got += want;
		if (chunkCap < 4 * 1024 * 1024) chunkCap *= 2;
	}
	const ovBuf = new Uint8Array(overlayBytes);
	let off = 0;
	for (const p of parts) {
		ovBuf.set(p, off);
		off += p.byteLength;
	}
	return ovBuf;
}

/**
 * Open a `SnapshotSource`, parse its KWSNAP header and unread console input,
 * and return an `OpenedSnapshotSource` whose `restoreInto()` streams memory
 * pages directly into `WebAssembly.Memory`.
 */
export async function openSnapshotSource(source: SnapshotSource, opts: OpenSnapshotOptions = {}): Promise<OpenedSnapshotSource> {
	if (opts.signal?.aborted) throw new Error("aborted");
	let cursor: SnapshotCursor;
	if (source instanceof Uint8Array) {
		cursor = new BytesCursor(source);
	} else if (source instanceof ArrayBuffer) {
		cursor = new BytesCursor(new Uint8Array(source));
	} else if (typeof ReadableStream === "function" && source instanceof ReadableStream) {
		cursor = new StreamCursor(source.getReader());
	} else if ("kind" in source && source.kind === "url") {
		const sha256 = normalizeSha256(source.sha256);
		const local = opts.readFile?.(source.url);
		if (local) {
			const bytes = await local;
			if (opts.signal?.aborted) throw new Error("aborted");
			cursor = new BytesCursor(bytes, sha256);
		} else {
			const r = await fetch(source.url, {
				cache: source.cache ?? (sha256 ? "default" : "no-cache"),
				headers: source.headers,
				signal: opts.signal,
			});
			if (!r.ok) {
				void r.body?.cancel().catch(() => {});
				throw new Error(`snapshot: GET ${source.url} -> HTTP ${r.status}`);
			}
			if (r.body) {
				try {
					cursor = new StreamCursor(r.body.getReader(), sha256);
				} catch (e) {
					try { await r.body.cancel(); } catch {}
					throw e;
				}
			} else {
				cursor = new BytesCursor(new Uint8Array(await r.arrayBuffer()), sha256);
			}
		}
	} else if ("kind" in source && source.kind === "opfs") {
		const sha256 = normalizeSha256(source.sha256);
		const segs = parseOpfsPath(source.path);
		const opened = opts.openOpfs ? await opts.openOpfs(segs) : await openOpfsNative(segs);
		if (opts.signal?.aborted) {
			if (opened.kind === "sync") {
				try { opened.file.close(); } catch {}
			} else {
				try { await opened.stream.cancel(); } catch {}
			}
			throw new Error("aborted");
		}
		if (opened.kind === "sync") {
			try {
				cursor = new SyncFileCursor(opened.file, opened.size, sha256);
			} catch (e) {
				try { opened.file.close(); } catch {}
				throw e;
			}
		} else {
			try {
				cursor = new StreamCursor(opened.stream.getReader(), sha256);
			} catch (e) {
				try { await opened.stream.cancel(); } catch {}
				throw e;
			}
		}
	} else {
		throw new TypeError("snapshot: unsupported SnapshotSource");
	}

	let header: SnapshotHeader;
	let input: Uint8Array;
	try {
		const lead = new Uint8Array(MAGIC_LEN + 4);
		await cursor.readExactInto(lead, 0, lead.length, opts.signal);
		const magic = decodeUtf8(lead.subarray(0, MAGIC_LEN));
		if (magic !== MAGIC && magic !== MAGIC_V3) throw new Error("not an unkernel snapshot");
		const hlen = new DataView(lead.buffer).getUint32(MAGIC_LEN, true);
		if (hlen < 2 || hlen > MAX_HEADER_BYTES) throw new Error("snapshot: invalid header length");
		const hbuf = new Uint8Array(hlen);
		await cursor.readExactInto(hbuf, 0, hlen, opts.signal);
		header = parseHeaderJson(magic, hbuf);
		input = new Uint8Array(header.inputBytes);
		if (header.inputBytes > 0) await cursor.readExactInto(input, 0, header.inputBytes, opts.signal);
	} catch (e) {
		await cursor.close();
		throw e;
	}

	let consumed = false;
	return {
		header,
		input,
		async close() {
			consumed = true;
			await cursor.close();
		},
		async restoreInto(dst: Uint8Array, dstUsedEnd = dst.byteLength, signal?: AbortSignal): Promise<DiskSnapshotState[]> {
			if (consumed) throw new Error("snapshot: stream has already been consumed");
			consumed = true;
			const sig = signal && opts.signal && signal !== opts.signal
				? AbortSignal.any([opts.signal, signal])
				: (signal ?? opts.signal);
			try {
				if (dst.byteLength !== header.memoryBytes)
					throw new Error(`snapshot: destination memory size ${dst.byteLength} does not match header ${header.memoryBytes}`);
				const used = new Uint8Array(header.memoryBytes / CHUNK);
				const clearEnd = Number.isFinite(dstUsedEnd) ? Math.min(Math.max(0, dstUsedEnd), dst.byteLength) : dst.byteLength;
				const writtenBelowEnd = clearEnd > 0 ? new Uint8Array(Math.ceil(clearEnd / header.pageSize)) : null;

				if (header.version === 1 || header.version === 2) {
					const maxChunks = header.memoryBytes / CHUNK;
					const idxBuf = new Uint8Array(4);
					const idxDv = new DataView(idxBuf.buffer);
					for (let i = 0; i < header.units; i++) {
						if (!cursor.tryReadExactInto(idxBuf, 0, 4, sig)) await cursor.readExactInto(idxBuf, 0, 4, sig);
						const c = idxDv.getUint32(0, true);
						if (c >= maxChunks) throw new Error(`snapshot: chunk index ${c} out of bounds (max ${maxChunks})`);
						const off = c * CHUNK;
						if (off < 0 || off + CHUNK > dst.byteLength)
							throw new Error(`snapshot: chunk offset ${off} out of bounds`);
						if (!cursor.tryReadExactInto(dst, off, CHUNK, sig)) await cursor.readExactInto(dst, off, CHUNK, sig);
						used[c] = USED_NONZERO;
						if (writtenBelowEnd && c < writtenBelowEnd.length) writtenBelowEnd[c] = 1;
					}
				} else if (header.compression === "none") {
					const maxPages = header.memoryBytes / PAGE;
					const idxBuf = new Uint8Array(4);
					const idxDv = new DataView(idxBuf.buffer);
					for (let i = 0; i < header.units; i++) {
						if (!cursor.tryReadExactInto(idxBuf, 0, 4, sig)) await cursor.readExactInto(idxBuf, 0, 4, sig);
						const pg = idxDv.getUint32(0, true);
						if (pg >= maxPages) throw new Error(`snapshot: page index ${pg} out of bounds (max ${maxPages})`);
						const off = pg * PAGE;
						if (off < 0 || off + PAGE > dst.byteLength)
							throw new Error(`snapshot: page offset ${off} out of bounds`);
						if (!cursor.tryReadExactInto(dst, off, PAGE, sig)) await cursor.readExactInto(dst, off, PAGE, sig);
						used[pg >>> 4] = USED_NONZERO;
						if (writtenBelowEnd && pg < writtenBelowEnd.length) writtenBelowEnd[pg] = 1;
					}
				} else {
					// KWSNAP3 with LZ4 block compression
					const maxPages = header.memoryBytes / PAGE;
					const countBuf = new Uint8Array(2);
					const countDv = new DataView(countBuf.buffer);
					const hdrBuf = new Uint8Array(LZ4_BLOCK_PAGES * 4 + 4);
					const hdrDv = new DataView(hdrBuf.buffer);
					const pageIdxs = new Uint32Array(LZ4_BLOCK_PAGES);
					const compBuf = new Uint8Array(LZ4_MAX_BLOCK_BYTES);
					let fallbackDst: Uint8Array | undefined;
					const getFallback = () => (fallbackDst ??= new Uint8Array(LZ4_MAX_BLOCK_BYTES));
					let totalPages = 0;

					for (let b = 0; b < header.blocks; b++) {
						if (!cursor.tryReadExactInto(countBuf, 0, 2, sig)) await cursor.readExactInto(countBuf, 0, 2, sig);
						const pageCount = countDv.getUint16(0, true);
						if (pageCount < 1 || pageCount > LZ4_BLOCK_PAGES)
							throw new Error(`snapshot: invalid LZ4 block pageCount ${pageCount}`);
						totalPages += pageCount;
						if (totalPages > header.units)
							throw new Error(`snapshot: LZ4 block pages exceed header count ${header.units}`);
						const hdrLen = pageCount * 4 + 4;
						if (!cursor.tryReadExactInto(hdrBuf, 0, hdrLen, sig)) await cursor.readExactInto(hdrBuf, 0, hdrLen, sig);
						for (let j = 0; j < pageCount; j++) {
							const pg = hdrDv.getUint32(j * 4, true);
							if (pg >= maxPages) throw new Error(`snapshot: page index ${pg} out of bounds (max ${maxPages})`);
							const off = pg * PAGE;
							if (off < 0 || off + PAGE > dst.byteLength)
								throw new Error(`snapshot: page offset ${off} out of bounds`);
							pageIdxs[j] = pg;
						}
						const uncompLen = pageCount * PAGE;
						const storedLen = hdrDv.getUint32(pageCount * 4, true);
						if (storedLen < 1 || storedLen > uncompLen)
							throw new Error(`snapshot: invalid LZ4 block length ${storedLen} (expected 1..${uncompLen})`);

						if (storedLen === uncompLen) {
							// Raw uncompressed block: stream directly into dst, coalescing contiguous runs.
							let j = 0;
							while (j < pageCount) {
								const startIdx = pageIdxs[j]!;
								let end = j + 1;
								while (end < pageCount && pageIdxs[end] === startIdx + (end - j)) end++;
								const runBytes = (end - j) * PAGE;
								if (!cursor.tryReadExactInto(dst, startIdx * PAGE, runBytes, sig))
									await cursor.readExactInto(dst, startIdx * PAGE, runBytes, sig);
								j = end;
							}
						} else {
							if (!cursor.tryReadExactInto(compBuf, 0, storedLen, sig))
								await cursor.readExactInto(compBuf, 0, storedLen, sig);
							const decoded = lz4DecompressScratch(compBuf, 0, storedLen, uncompLen, getFallback);
							scatterPages(decoded, pageIdxs, pageCount, dst);
						}

						for (let j = 0; j < pageCount; j++) {
							const pg = pageIdxs[j]!;
							used[pg >>> 4] = USED_NONZERO;
							if (writtenBelowEnd && pg < writtenBelowEnd.length) writtenBelowEnd[pg] = 1;
						}
					}
					if (totalPages !== header.units)
						throw new Error(`snapshot: LZ4 page count mismatch (decoded ${totalPages}, expected ${header.units})`);
				}

				// Clear any unwritten data-segment bytes below dstUsedEnd (Wasm instantiation populated them).
				if (writtenBelowEnd) {
					const unit = header.pageSize;
					for (let u = 0; u < writtenBelowEnd.length; u++) {
						if (writtenBelowEnd[u]) continue;
						const off = u * unit;
						const len = Math.min(unit, clearEnd - off);
						if (!isZeroBytes(dst, off, len)) dst.fill(0, off, off + len);
					}
				}

				// Decode trailing disk overlays (v2 and v3).
				const disks: DiskSnapshotState[] = [];
				for (const { overlayBytes, ...state } of header.disks) {
					if (overlayBytes === undefined) {
						disks.push(state);
						continue;
					}
					let ovBuf: Uint8Array;
					try {
						ovBuf = await readOverlayBytes(cursor, overlayBytes, sig);
					} catch (e) {
						if (sig?.aborted || (e as Error)?.message === "aborted") throw e;
						throw new Error("snapshot: invalid disk overlay length", { cause: e });
					}
					disks.push({ ...state, overlay: decodeOverlay(ovBuf) });
				}

				await cursor.assertEof(sig);
				cursor.assertSha256();
				usedChunks.set(dst, used);
				return disks;
			} finally {
				await cursor.close();
			}
		},
	};
}

// ---------------------------------------------------------------------------
// Encoding & synchronous decoding (KWSNAP1/2 + KWSNAP3)

/**
 * Encode a snapshot:
 * - Default (`format: "kwsnap1"` / `"kwsnap2"`): MAGIC `"KWSNAP1\n"`, u32 header length,
 *   JSON header, input bytes, non-zero 64 KiB chunks (`u32 chunkIndex` + 65536 bytes),
 *   and version 2 CowDisk overlays.
 * - `format: "kwsnap3"` (or `compression: "lz4"`): MAGIC `"KWSNAP3\n"`, u32 header length,
 *   JSON header (`version: 3`, `pageSize: 4096`, `compression: "none" | "lz4"`), input bytes,
 *   non-zero 4 KiB pages (raw `[u32 pageIdx][4096]` or batched LZ4 blocks of up to 16 pages),
 *   and optional CowDisk overlays.
 */
export function encodeSnapshot(s: KernelSnapshot, opts: EncodeSnapshotOptions = {}): Uint8Array {
	const mem = s.memory;
	if (mem.byteLength % CHUNK || mem.byteOffset % 4) throw new Error("snapshot memory must be whole 64 KiB pages");
	const format = opts.format ?? (opts.compression === "lz4" ? "kwsnap3" : "kwsnap1");
	const compression = opts.compression ?? "none";
	if (format !== "kwsnap3" && compression !== "none")
		throw new Error(`snapshot: compression "${compression}" requires format "kwsnap3"`);

	// The overlays' blocks are copied here, not when the snapshot was taken.
	const overlays = s.disks.map(({ overlay }) => overlay && encodeOverlay(overlay));
	let overlayBytes = 0;
	const disks = s.disks.map(({ overlay: _, ...state }, i) => {
		const o = overlays[i];
		if (!o) return state;
		overlayBytes += o.byteLength;
		return { ...state, overlayBytes: o.byteLength };
	});

	if (format === "kwsnap3") {
		return encodeSnapshotV3(s, mem, compression, disks, overlays, overlayBytes);
	}

	const chunks: number[] = [];
	const known = usedOf(mem);
	const isZero = !known && hasSimd() ? isZeroUnindexedChunk : isZeroChunk;
	for (let off = 0, c = 0; off < mem.byteLength; off += CHUNK, c++) {
		const k = known ? known[c]! : USED_MAYBE;
		if (k === USED_NONZERO || (k !== 0 && !isZero(mem, off))) chunks.push(c);
	}
	const header = encoder.encode(JSON.stringify({
		version: overlayBytes ? 2 : s.version, fingerprint: s.fingerprint, cpus: s.cpus ?? 1, memory64: s.memory64, memoryBytes: mem.byteLength,
		freeBytes: s.freeBytes ?? 0, monotonicMs: s.monotonicMs, consoleSize: s.consoleSize, inputBytes: s.input.length, chunks: chunks.length,
		disks, devices: s.devices, ...(s.ttys?.length ? { ttys: s.ttys } : {}),
	}));
	const out = new Uint8Array(MAGIC.length + 4 + header.length + s.input.length + chunks.length * (4 + CHUNK) + overlayBytes);
	const dv = new DataView(out.buffer);
	let p = 0;
	out.set(encoder.encode(MAGIC), p);
	p += MAGIC.length;
	dv.setUint32(p, header.length, true);
	p += 4;
	out.set(header, p);
	p += header.length;
	out.set(s.input, p);
	p += s.input.length;
	for (const c of chunks) {
		dv.setUint32(p, c, true);
		out.set(mem.subarray(c * CHUNK, (c + 1) * CHUNK), p + 4);
		p += 4 + CHUNK;
	}
	for (const o of overlays) {
		if (!o) continue;
		out.set(o, p);
		p += o.byteLength;
	}
	return out;
}

function encodeSnapshotV3(
	s: KernelSnapshot,
	mem: Uint8Array,
	compression: "none" | "lz4",
	disks: HeaderDiskState[],
	overlays: Array<Uint8Array | undefined>,
	overlayBytes: number,
): Uint8Array {
	const known = usedOf(mem);
	const WORDS_PER_PAGE = PAGE / 4;
	const WORDS_PER_CHUNK = CHUNK / 4;
	const pages: number[] = [];
	const totalChunks = mem.byteLength / CHUNK;
	for (let c = 0; c < totalChunks; c++) {
		if (known && known[c] === 0) continue;
		const words = new Int32Array(mem.buffer, mem.byteOffset + c * CHUNK, WORDS_PER_CHUNK);
		const basePg = c * 16;
		for (let i = 0; i < 16; i++) {
			const start = i * WORDS_PER_PAGE;
			const end = start + WORDS_PER_PAGE;
			let nz = false;
			for (let w = start; w < end; w += 8) {
				if (words[w]! | words[w + 1]! | words[w + 2]! | words[w + 3]! | words[w + 4]! | words[w + 5]! | words[w + 6]! | words[w + 7]!) {
					nz = true;
					break;
				}
			}
			if (nz) pages.push(basePg + i);
		}
	}

	if (compression === "none") {
		const header = encoder.encode(JSON.stringify({
			version: 3, pageSize: PAGE, compression: "none",
			fingerprint: s.fingerprint, cpus: s.cpus ?? 1, memory64: s.memory64, memoryBytes: mem.byteLength,
			freeBytes: s.freeBytes ?? 0, monotonicMs: s.monotonicMs, consoleSize: s.consoleSize,
			inputBytes: s.input.length, pages: pages.length,
			disks, devices: s.devices, ...(s.ttys?.length ? { ttys: s.ttys } : {}),
		}));
		const out = new Uint8Array(MAGIC_V3.length + 4 + header.length + s.input.length + pages.length * (4 + PAGE) + overlayBytes);
		const dv = new DataView(out.buffer);
		let p = 0;
		out.set(encoder.encode(MAGIC_V3), p);
		p += MAGIC_V3.length;
		dv.setUint32(p, header.length, true);
		p += 4;
		out.set(header, p);
		p += header.length;
		out.set(s.input, p);
		p += s.input.length;
		for (const pg of pages) {
			dv.setUint32(p, pg, true);
			out.set(mem.subarray(pg * PAGE, (pg + 1) * PAGE), p + 4);
			p += 4 + PAGE;
		}
		for (const o of overlays) {
			if (!o) continue;
			out.set(o, p);
			p += o.byteLength;
		}
		return out;
	}

	// LZ4 batched blocks (up to 16 non-zero 4 KiB pages = 64 KiB per block)
	const batchSrc = new Uint8Array(LZ4_MAX_BLOCK_BYTES);
	const batchDst = new Uint8Array(LZ4_MAX_BLOCK_BYTES);
	const blocks: Array<{ pageIdxs: number[]; payload: Uint8Array | null }> = [];
	let payloadBytes = 0;

	for (let i = 0; i < pages.length; i += LZ4_BLOCK_PAGES) {
		const cnt = Math.min(LZ4_BLOCK_PAGES, pages.length - i);
		const pageIdxs: number[] = [];
		for (let j = 0; j < cnt; j++) {
			const pg = pages[i + j]!;
			pageIdxs.push(pg);
			batchSrc.set(mem.subarray(pg * PAGE, (pg + 1) * PAGE), j * PAGE);
		}
		const ulen = cnt * PAGE;
		// Strict < ulen cap ensures storedLen === ulen unambiguously denotes raw storage.
		const n = lz4CompressBlock(batchSrc.subarray(0, ulen), batchDst.subarray(0, ulen - 1));
		if (n > 0 && n < ulen) {
			blocks.push({ pageIdxs, payload: batchDst.slice(0, n) });
			payloadBytes += 2 + cnt * 4 + 4 + n;
		} else {
			blocks.push({ pageIdxs, payload: null });
			payloadBytes += 2 + cnt * 4 + 4 + ulen;
		}
	}

	const header = encoder.encode(JSON.stringify({
		version: 3, pageSize: PAGE, compression: "lz4",
		fingerprint: s.fingerprint, cpus: s.cpus ?? 1, memory64: s.memory64, memoryBytes: mem.byteLength,
		freeBytes: s.freeBytes ?? 0, monotonicMs: s.monotonicMs, consoleSize: s.consoleSize,
		inputBytes: s.input.length, pages: pages.length, blocks: blocks.length,
		disks, devices: s.devices, ...(s.ttys?.length ? { ttys: s.ttys } : {}),
	}));
	const out = new Uint8Array(MAGIC_V3.length + 4 + header.length + s.input.length + payloadBytes + overlayBytes);
	const dv = new DataView(out.buffer);
	let p = 0;
	out.set(encoder.encode(MAGIC_V3), p);
	p += MAGIC_V3.length;
	dv.setUint32(p, header.length, true);
	p += 4;
	out.set(header, p);
	p += header.length;
	out.set(s.input, p);
	p += s.input.length;
	for (const blk of blocks) {
		dv.setUint16(p, blk.pageIdxs.length, true);
		p += 2;
		for (const pg of blk.pageIdxs) {
			dv.setUint32(p, pg, true);
			p += 4;
		}
		if (blk.payload) {
			dv.setUint32(p, blk.payload.byteLength, true);
			p += 4;
			out.set(blk.payload, p);
			p += blk.payload.byteLength;
		} else {
			dv.setUint32(p, blk.pageIdxs.length * PAGE, true);
			p += 4;
			for (const pg of blk.pageIdxs) {
				out.set(mem.subarray(pg * PAGE, (pg + 1) * PAGE), p);
				p += PAGE;
			}
		}
	}
	for (const o of overlays) {
		if (!o) continue;
		out.set(o, p);
		p += o.byteLength;
	}
	return out;
}

/**
 * Decode an encoded `KWSNAP1` (v1/v2) or `KWSNAP3` (v3, raw or LZ4) snapshot
 * into a `KernelSnapshot` with strict bounds checks on all offsets and lengths.
 */
export function decodeSnapshot(bytes: Uint8Array): KernelSnapshot {
	if (bytes.byteLength < MAGIC_LEN + 4) throw new Error("not an unkernel snapshot");
	const magic = decodeUtf8(bytes.subarray(0, MAGIC_LEN));
	if (magic !== MAGIC && magic !== MAGIC_V3) throw new Error("not an unkernel snapshot");
	const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	let p = MAGIC_LEN;
	const hlen = dv.getUint32(p, true);
	p += 4;
	if (hlen < 2 || hlen > MAX_HEADER_BYTES || hlen > bytes.byteLength - p)
		throw new Error("snapshot: truncated or invalid header");
	const header = parseHeaderJson(magic, bytes.subarray(p, p + hlen));
	p += hlen;
	if (header.inputBytes > bytes.byteLength - p)
		throw new Error("snapshot: truncated input bytes");
	const input = bytes.slice(p, p + header.inputBytes);
	p += header.inputBytes;

	const memory = newSnapshotMemory(header.memoryBytes);
	const used = new Uint8Array(header.memoryBytes / CHUNK);

	if (header.version === 1 || header.version === 2) {
		const maxChunks = header.memoryBytes / CHUNK;
		const need = header.units * (4 + CHUNK);
		if (need > bytes.byteLength - p) throw new Error("snapshot: truncated chunk data");
		for (let i = 0; i < header.units; i++) {
			const c = dv.getUint32(p, true);
			if (c >= maxChunks) throw new Error(`snapshot: chunk index ${c} out of bounds (max ${maxChunks})`);
			const off = c * CHUNK;
			if (off < 0 || off + CHUNK > memory.byteLength)
				throw new Error(`snapshot: chunk offset ${off} out of bounds`);
			memory.set(bytes.subarray(p + 4, p + 4 + CHUNK), off);
			used[c] = USED_NONZERO;
			p += 4 + CHUNK;
		}
	} else if (header.compression === "none") {
		const maxPages = header.memoryBytes / PAGE;
		const need = header.units * (4 + PAGE);
		if (need > bytes.byteLength - p) throw new Error("snapshot: truncated page data");
		for (let i = 0; i < header.units; i++) {
			const pg = dv.getUint32(p, true);
			if (pg >= maxPages) throw new Error(`snapshot: page index ${pg} out of bounds (max ${maxPages})`);
			const off = pg * PAGE;
			if (off < 0 || off + PAGE > memory.byteLength)
				throw new Error(`snapshot: page offset ${off} out of bounds`);
			memory.set(bytes.subarray(p + 4, p + 4 + PAGE), off);
			used[pg >>> 4] = USED_NONZERO;
			p += 4 + PAGE;
		}
	} else {
		const maxPages = header.memoryBytes / PAGE;
		const pageIdxs = new Uint32Array(LZ4_BLOCK_PAGES);
		let fallbackDst: Uint8Array | undefined;
		const getFallback = () => (fallbackDst ??= new Uint8Array(LZ4_MAX_BLOCK_BYTES));
		let totalPages = 0;
		for (let b = 0; b < header.blocks; b++) {
			if (bytes.byteLength - p < 2) throw new Error("snapshot: truncated LZ4 block header");
			const pageCount = dv.getUint16(p, true);
			p += 2;
			if (pageCount < 1 || pageCount > LZ4_BLOCK_PAGES)
				throw new Error(`snapshot: invalid LZ4 block pageCount ${pageCount}`);
			totalPages += pageCount;
			if (totalPages > header.units)
				throw new Error(`snapshot: LZ4 block pages exceed header count ${header.units}`);
			if (bytes.byteLength - p < pageCount * 4 + 4)
				throw new Error("snapshot: truncated LZ4 block page indices");
			for (let j = 0; j < pageCount; j++) {
				const pg = dv.getUint32(p, true);
				p += 4;
				if (pg >= maxPages) throw new Error(`snapshot: page index ${pg} out of bounds (max ${maxPages})`);
				const off = pg * PAGE;
				if (off < 0 || off + PAGE > memory.byteLength)
					throw new Error(`snapshot: page offset ${off} out of bounds`);
				pageIdxs[j] = pg;
			}
			const uncompLen = pageCount * PAGE;
			const storedLen = dv.getUint32(p, true);
			p += 4;
			if (storedLen < 1 || storedLen > uncompLen)
				throw new Error(`snapshot: invalid LZ4 block length ${storedLen} (expected 1..${uncompLen})`);
			if (storedLen > bytes.byteLength - p)
				throw new Error("snapshot: truncated LZ4 block payload");
			if (storedLen === uncompLen) {
				scatterPages(bytes.subarray(p, p + uncompLen), pageIdxs, pageCount, memory);
			} else {
				const decoded = lz4DecompressScratch(bytes, p, storedLen, uncompLen, getFallback);
				scatterPages(decoded, pageIdxs, pageCount, memory);
			}
			p += storedLen;
			for (let j = 0; j < pageCount; j++) used[pageIdxs[j]! >>> 4] = USED_NONZERO;
		}
		if (totalPages !== header.units)
			throw new Error(`snapshot: LZ4 page count mismatch (decoded ${totalPages}, expected ${header.units})`);
	}

	usedChunks.set(memory, used);

	const disks: DiskSnapshotState[] = header.disks.map(({ overlayBytes, ...state }) => {
		if (overlayBytes === undefined) return state;
		if (!Number.isSafeInteger(overlayBytes) || overlayBytes <= 0 || overlayBytes > bytes.byteLength - p)
			throw new Error("snapshot: invalid disk overlay length");
		const overlay = decodeOverlay(bytes.subarray(p, p + overlayBytes));
		p += overlayBytes;
		return { ...state, overlay };
	});
	if (p !== bytes.byteLength) {
		throw new Error(header.version === 2 ? "snapshot: invalid disk overlay data" : "snapshot: trailing data after end of snapshot");
	}
	if (header.version === 2 && !disks.some((d) => d.overlay))
		throw new Error("snapshot: invalid disk overlay data");

	return {
		version: 1,
		fingerprint: header.fingerprint,
		cpus: header.cpus,
		memory64: header.memory64,
		memory,
		freeBytes: header.freeBytes,
		monotonicMs: header.monotonicMs,
		consoleSize: header.consoleSize,
		input,
		disks,
		devices: header.devices,
		...(header.ttys?.length ? { ttys: header.ttys } : {}),
	};
}
