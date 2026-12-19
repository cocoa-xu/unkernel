// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// The browser device kinds (core/devices.ts): the persistent "data" disk
// in IndexedDB or OPFS and "http" disks whose overlay is saved in IndexedDB
// (`persist`; a readOnly one has no overlay). Used by the web platform on
// the page's thread and by the kernel worker (web-worker-entry.ts);
// IndexedDB exists in both, an OPFS data disk only in the worker.
//
// "data" behaves like the page's attachDataDisk() (web/src/data.ts) once
// the caller has decided the mode: "persistent" opens the store (seeding
// it from the template on first use), and a store that cannot be used (a
// saved disk of another format, IndexedDB or OPFS refusing, an OPFS disk
// another worker still holds) gives a fresh disk in memory with a notice
// saying why; nothing is cleared. The one-tab lock is the caller's: it
// passes mode "snapshot" when another tab holds it (IndexedDB only; with
// OPFS it attaches no data disk then).

import { BaseDisk, CowDisk, HttpBase, normalizeSha256 } from "../core/block.ts";
import { bundledBoot } from "../core/kernel.ts";
import { coreDevices, extendDevices, type DataDiskSpec, type DeviceContext, type DeviceRegistry, type HttpDiskSpec } from "../core/devices.ts";
import { IdbStore, openDataDisk } from "./disk.ts";

export const webDevices: DeviceRegistry = extendDevices(coreDevices, {
	disks: {
		async http(spec: HttpDiskSpec, ctx: DeviceContext) {
			const sha256 = normalizeSha256(spec.sha256, spec.url);
			if (!spec.readOnly && spec.persist && spec.lazyOpen && !sha256 && !spec.ignoreValidator) {
				throw new Error(`${spec.url}: lazyOpen on a persistent HTTP disk requires sha256 or ignoreValidator: true`);
			}
			const identity = ctx.index === -1 || (!sha256 && spec.identity?.startsWith("distro ")) ? undefined : spec.identity;
			const opts = { chunkSize: spec.chunkSize, prefetch: spec.prefetch, ignoreValidator: spec.ignoreValidator, cacheTurns: spec.cacheTurns ?? true, size: spec.size, identity, sha256: spec.readOnly ? undefined : sha256, lazyOpen: spec.lazyOpen, cache: spec.cache, log: ctx.log };
			if (spec.readOnly) return new BaseDisk(await HttpBase.open(spec.url, { ...opts, strict: true }), { sha256 });
			const base = await HttpBase.open(spec.url, opts);
			const store = spec.persist && typeof indexedDB !== "undefined" ? new IdbStore(spec.persist, { log: ctx.log }) : null;
			return new CowDisk(base, { store, log: ctx.log, onError: (e) => ctx.onDiskError(ctx.index, e) }).open({ onMismatch: "clear" });
		},
		async data(spec: DataDiskSpec, ctx: DeviceContext) {
			let moduleFailed = false;
			const template = spec.template === "bundled"
				? async () => {
					let mod = ctx.module;
					if (!mod && ctx.getModule) {
						try {
							mod = await ctx.getModule();
						} catch (e) {
							moduleFailed = true;
							throw e;
						}
					}
					const bundled = mod && bundledBoot(mod).datadisk;
					if (!bundled) throw new Error("no template (the kernel has no unkernel.datadisk section)");
					return bundled;
				}
				: spec.template;
			const common = { template, name: spec.name, version: spec.version, size: spec.size, log: ctx.log };
			const opfs = spec.backend === "opfs";
			if (spec.mode === "snapshot") {
				if (opfs) throw new Error("the OPFS data disk has no snapshot mode");
				return openDataDisk({ ...common, mode: "snapshot", snapshotLimit: spec.snapshotLimit });
			}
			try {
				return await openDataDisk({ ...common, backend: opfs ? "opfs" : "idb", onError: (e) => ctx.onDiskError(ctx.index, e) });
			} catch (e) {
				if (moduleFailed) throw e;
				const err = e as Error;
				ctx.log(`[host] data disk: not attached persistently: ${err.name}: ${err.message}`);
				// Memory only, from the template (never a copy of an OPFS disk: that is the other holder's).
				const disk = await openDataDisk({ ...common, mode: "snapshot", snapshotLimit: opfs ? -1 : 0 });
				const why = err.name === "DataDiskFormatError" || err.name === "DiskInUseError" || err.name === "OpfsUnavailableError" ? err.message
					: `${opfs ? "OPFS" : "IndexedDB"} failed (${err.name}: ${err.message})`;
				disk.notice = `${why}; this tab's /data is a fresh disk in memory (changes are not saved)`;
				return disk;
			}
		},
	},
});
