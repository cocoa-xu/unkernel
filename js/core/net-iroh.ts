// SPDX-License-Identifier: MIT
// Iroh QUIC stream overlay backend and worker/owner transport bridge for NetStack.
// Keeps unkernel 100% pure TypeScript with zero Wasm dependencies. The caller
// supplies a lazy IrohLoader (such as a wasm-bindgen wrapper over iroh 1.7), and
// NetStack routes configured <alias>.iroh services (203.0.113.0/24) and an
// optional iroh-http-proxy/1 exit proxy (HTTP/1.1 CONNECT over QUIC bidi
// streams) seamlessly beside Wisp and Tailscale.

import {
	refusedConnection,
	type NetBackend,
	type NetBackendState,
	type NetConnection,
	type NetConnectionEvents,
	type NetDatagramEvents,
	type NetDatagramSocket,
} from "./net.ts";

export const DUMBPIPE_ALPN = "DUMBPIPEV0";
export const DUMBPIPE_HANDSHAKE = new Uint8Array([0x68, 0x65, 0x6c, 0x6c, 0x6f]); // "hello"
export const IROH_HTTP_PROXY_ALPN = "iroh-http-proxy/1";

/** RFC 5737 TEST-NET-3 reserved for virtual <alias>.iroh service addresses (203.0.113.1..254). */
export const IROH_SERVICE_NET_PREFIX = 0xcb0071;
const SERVICE_BASE = (203 << 24 | 0 << 16 | 113 << 8) >>> 0;
const FAKE_BASE = (198 << 24 | 18 << 16) >>> 0;
const FAKE_SIZE = 1 << 17;

const MAX_SERVICES = 32;
const MAX_STREAMS = 64;
const CONNECT_TIMEOUT_MS = 20_000;
const MAX_HTTP_CONNECT_HEAD = 8192;
const STREAM_READ_CHUNK = 16 * 1024;
const MAX_WRITE_BACKLOG = 512 * 1024;
const ALIAS_RE = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;
const DNS_LABEL_RE = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/i;
const IPV4_RE = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/;
const BRACKETED_IPV6_RE = /^\[([0-9a-f:.]+)\]$/i;

const enc = new TextEncoder();
const latin1 = new TextDecoder("latin1");

export interface IrohServiceSpec {
	/** Short label mapped to <alias>.iroh inside the guest (e.g. "db" -> "db.iroh"). */
	alias: string;
	/** Remote EndpointTicket ("endpoint...") or EndpointId. */
	ticket: string;
	/** "dumbpipe" (ALPN DUMBPIPEV0 + 5-byte "hello" handshake) or "raw" (custom ALPN, no handshake). */
	protocol?: "dumbpipe" | "raw";
	/** UTF-8 ALPN when protocol is "raw" (1 to 64 ASCII bytes). */
	alpn?: string;
}

export interface IrohSpec {
	/** Optional custom HTTPS iroh-relay URL (omit for default n0 public relays). */
	relayURL?: string;
	/** Optional iroh-http-proxy/1 EndpointTicket or EndpointId for arbitrary outbound TCP exit proxying. */
	exitProxyTicket?: string;
	/** Named <alias>.iroh service forwards (max 32). */
	services?: IrohServiceSpec[];
	/** Optional session-only 64-hex Ed25519 secret key held in RAM (never persisted). */
	secretKeyHex?: string;
}

export type IrohState = "idle" | "starting" | "connecting" | "running" | "stopped" | "error";

export interface IrohStatus {
	state: IrohState;
	endpointId: string;
	relayURL: string;
	serviceCount: number;
	hasExitProxy: boolean;
	error?: string;
}

export type IrohEvent =
	| { type: "status"; status: IrohStatus }
	| { type: "error"; error: string };

export interface IrohStreamHandle {
	write(data: Uint8Array): Promise<void>;
	finish(): Promise<void>;
	read(maxBytes: number): Promise<Uint8Array | undefined>;
	abort(): void;
}

export interface IrohTransport {
	readonly endpointId: string;
	readonly relayURL: string;
	openStream(opts: { target: string; alpn: string; handshake?: Uint8Array }): Promise<IrohStreamHandle>;
	close(): Promise<void>;
}

export type IrohLoader = (
	spec: IrohSpec,
	callbacks: { onEvent?: (ev: IrohEvent) => void; log?: (msg: string) => void },
) => Promise<IrohTransport>;

export type IrohFromWorker =
	| { op: "open"; id: number; target: string; alpn: string; handshake?: Uint8Array; connectHost?: string; connectPort?: number }
	| { op: "data"; id: number; data: Uint8Array }
	| { op: "end"; id: number }
	| { op: "close"; id: number }
	| { op: "pause"; id: number; paused: boolean };

export type IrohToWorker =
	| { op: "connected"; id: number }
	| { op: "data"; id: number; data: Uint8Array }
	| { op: "end"; id: number }
	| { op: "drain"; id: number; written: number }
	| { op: "close"; id: number; error?: string };

export interface IrohWorkerOverlay extends NetBackend {
	handleMessage(msg: IrohToWorker): void;
	close(): void;
}

const ipStr = (ip: number) => `${ip >>> 24}.${(ip >>> 16) & 255}.${(ip >>> 8) & 255}.${ip & 255}`;
const normName = (s: string) => s.trim().toLowerCase().replace(/\.+$/, "");

function parseValidIpv4(host: string): number | null {
	const m = IPV4_RE.exec(host);
	if (!m) return null;
	const a = Number(m[1]), b = Number(m[2]), c = Number(m[3]), d = Number(m[4]);
	if (a > 255 || b > 255 || c > 255 || d > 255) return null;
	return ((a << 24) | (b << 16) | (c << 8) | d) >>> 0;
}

function isFakeNetstackIp(ip: number): boolean {
	// 198.18.0.0/15 (Wisp/Iroh fake hosts) or 198.51.100.0/24 (fetchRoutes) or 203.0.113.0/24 (Iroh services)
	return ip >>> 17 === 0x6309 || ip >>> 8 === 0xc63364 || ip >>> 8 === IROH_SERVICE_NET_PREFIX;
}

function isBlockedLoopbackOrLinkLocalIpv4(ip: number): boolean {
	const first = ip >>> 24;
	if (first === 0 || first === 127 || first >= 224) return true;
	if ((ip >>> 16) === 0xa9fe) return true; // 169.254.0.0/16 link-local / cloud metadata
	return false;
}

function isValidHostname(host: string): boolean {
	if (!host || host.length > 253) return false;
	if (host.startsWith(".") || host.endsWith(".") || host.includes("..")) return false;
	return host.split(".").every((lbl) => DNS_LABEL_RE.test(lbl));
}

function isValidExitLookupName(name: string): boolean {
	if (!name || name.length > 253) return false;
	if (name === "localhost" || name.endsWith(".localhost")) return false;
	if (/[:\[\]\s\u0000-\u001f\u007f]/.test(name)) return false;
	const ip = parseValidIpv4(name);
	if (ip !== null) {
		return !isBlockedLoopbackOrLinkLocalIpv4(ip) && !isFakeNetstackIp(ip);
	}
	return isValidHostname(name);
}

function normalizeServiceAlias(raw: string): string | null {
	const cleaned = normName(raw).replace(/\.iroh$/, "");
	return ALIAS_RE.test(cleaned) ? cleaned : null;
}

function sanitizeProxyReason(raw: string): string {
	return raw.replace(/[\u0000-\u001f\u007f]/g, " ").trim().slice(0, 120);
}

/** Build the wire-safe HTTP/1.1 CONNECT header for iroh-http-proxy/1 with strict authority validation. */
export function buildHttpConnectRequest(host: string, port: number): Uint8Array {
	const h = host.trim();
	if (!h || /[\r\n\s\u0000-\u001f\u007f]/.test(h)) {
		throw new Error(`invalid CONNECT host "${sanitizeProxyReason(host)}"`);
	}
	if (!Number.isInteger(port) || port < 1 || port > 65535) {
		throw new Error(`invalid CONNECT port ${port}`);
	}

	let authority = "";
	const ipv4 = parseValidIpv4(h);
	if (ipv4 !== null) {
		if (isBlockedLoopbackOrLinkLocalIpv4(ipv4) || isFakeNetstackIp(ipv4)) {
			throw new Error(`blocked CONNECT target "${h}"`);
		}
		authority = `${h}:${port}`;
	} else if (BRACKETED_IPV6_RE.test(h)) {
		const inner = h.slice(1, -1).toLowerCase();
		if (inner === "::1" || inner === "::" || inner.startsWith("fe80:") || inner.startsWith("::ffff:127.")) {
			throw new Error(`blocked IPv6 CONNECT target "${h}"`);
		}
		authority = `${h}:${port}`;
	} else {
		const lower = h.toLowerCase().replace(/\.+$/, "");
		if (!isValidHostname(lower) || lower === "localhost" || lower.endsWith(".localhost")) {
			throw new Error(`invalid CONNECT host "${sanitizeProxyReason(host)}"`);
		}
		authority = `${lower}:${port}`;
	}

	return enc.encode(`CONNECT ${authority} HTTP/1.1\r\nHost: ${authority}\r\n\r\n`);
}

/** Parse HTTP/1.1 CONNECT response header block in O(N) with strict 8 KiB cap; returns leftover payload bytes. */
export async function readHttpConnectResponse(stream: IrohStreamHandle): Promise<Uint8Array> {
	const buf = new Uint8Array(MAX_HTTP_CONNECT_HEAD);
	let total = 0;
	let scanFrom = 0;

	while (total < MAX_HTTP_CONNECT_HEAD) {
		const remaining = MAX_HTTP_CONNECT_HEAD - total;
		const chunk = await stream.read(Math.min(4096, remaining));
		if (!chunk || chunk.length === 0) {
			throw new Error("iroh exit proxy closed before CONNECT response");
		}
		if (chunk.length > remaining) {
			throw new Error("iroh exit proxy response header exceeded 8 KiB");
		}
		buf.set(chunk, total);
		total += chunk.length;

		// Incremental search for \r\n\r\n across chunk boundary
		const start = Math.max(0, scanFrom - 3);
		for (let i = start; i + 3 < total; i++) {
			if (buf[i] === 13 && buf[i + 1] === 10 && buf[i + 2] === 13 && buf[i + 3] === 10) {
				const headText = latin1.decode(buf.subarray(0, i));
				const crlf = headText.indexOf("\r\n");
				const firstLine = sanitizeProxyReason(crlf >= 0 ? headText.slice(0, crlf) : headText);
				if (!/^HTTP\/1\.[01]\s+200(?:\s|$)/.test(firstLine)) {
					throw new Error(`iroh exit proxy rejected CONNECT (${firstLine || "bad response"})`);
				}
				return buf.slice(i + 4, total);
			}
		}
		scanFrom = total;
	}
	throw new Error("iroh exit proxy response header exceeded 8 KiB");
}

/**
 * Worker-side NetBackend overlay wrapping `inner` (Wisp, offline, or fetchRoutes).
 *   - Configured <alias>.iroh services resolve to 203.0.113.1..254 and route to Iroh.
 *   - Unknown *.iroh names return NXDOMAIN and never leak to public DNS or Wisp.
 *   - When `exitProxyTicket` is set, non-service names and public IPs route through the
 *     iroh-http-proxy/1 exit proxy instead of `inner`.
 */
export function createIrohOverlayBackend(
	inner: NetBackend,
	spec: IrohSpec,
	sendToHost: (msg: IrohFromWorker, transfer?: ArrayBuffer[]) => void,
	opts: { log?: (msg: string) => void } = {},
): IrohWorkerOverlay {
	const log = opts.log;
	const byAlias = new Map<string, { fqdn: string; ip: string; svc: IrohServiceSpec }>();
	const byIp = new Map<string, { fqdn: string; ip: string; svc: IrohServiceSpec }>();
	const services = Array.isArray(spec.services) ? spec.services.slice(0, MAX_SERVICES) : [];
	for (const svc of services) {
		const alias = normalizeServiceAlias(svc.alias || "");
		const ticket = typeof svc.ticket === "string" ? svc.ticket.trim() : "";
		if (!alias || !ticket) continue;
		const fqdn = `${alias}.iroh`;
		if (byAlias.has(fqdn)) continue;
		const ip = ipStr(SERVICE_BASE + byAlias.size + 1);
		const entry = { fqdn, ip, svc: { ...svc, alias, ticket } };
		byAlias.set(fqdn, entry);
		byIp.set(ip, entry);
	}

	const exitProxyTicket = typeof spec.exitProxyTicket === "string" ? spec.exitProxyTicket.trim() : "";

	// Stable LRU fake-IP table for exitProxyTicket mode (persisted in saveState/restoreState)
	const fakeToHost = new Map<string, string>();
	const hostToFake = new Map<string, string>();
	let nextFake = 1;
	function touchFake(ip: string, host: string): void {
		fakeToHost.delete(ip);
		fakeToHost.set(ip, host);
	}
	function allocFakeIp(host: string): string {
		const existing = hostToFake.get(host);
		if (existing) {
			touchFake(existing, host);
			return existing;
		}
		if (fakeToHost.size >= FAKE_SIZE - 2) {
			const oldest = fakeToHost.keys().next().value;
			if (oldest) {
				const oldHost = fakeToHost.get(oldest)!;
				fakeToHost.delete(oldest);
				hostToFake.delete(oldHost);
			}
		}
		for (let i = 0; i < FAKE_SIZE; i++) {
			const cand = ipStr((FAKE_BASE + nextFake) >>> 0);
			nextFake = (nextFake % (FAKE_SIZE - 2)) + 1;
			if (!fakeToHost.has(cand)) {
				fakeToHost.set(cand, host);
				hostToFake.set(host, cand);
				return cand;
			}
		}
		throw new Error("iroh fake-IP table full");
	}

	interface ActiveConn {
		id: number;
		ev: NetConnectionEvents;
		closed: boolean;
		buffered: number;
		paused: boolean;
		conn: NetConnection;
	}

	const conns = new Map<number, ActiveConn>();
	let nextId = 1;
	let closed = false;

	function openOverlayConn(
		openMsg: Omit<Extract<IrohFromWorker, { op: "open" }>, "op" | "id">,
		ev: NetConnectionEvents,
	): NetConnection {
		if (closed) return refusedConnection(ev, "iroh transport closed");
		if (conns.size >= MAX_STREAMS) return refusedConnection(ev, "iroh stream limit reached");
		const id = nextId++;
		const state: ActiveConn = {
			id,
			ev,
			closed: false,
			buffered: 0,
			paused: false,
			conn: null as unknown as NetConnection,
		};
		const conn: NetConnection = {
			get buffered() { return state.buffered; },
			write(data: Uint8Array) {
				if (state.closed || !data.length) return;
				if (state.buffered + data.length > MAX_WRITE_BACKLOG) {
					state.closed = true;
					conns.delete(id);
					sendToHost({ op: "close", id });
					ev.onClose(new Error("iroh write buffer overflow"));
					return;
				}
				const copy = data.slice();
				state.buffered += copy.length;
				sendToHost({ op: "data", id, data: copy }, [copy.buffer]);
			},
			end() {
				if (state.closed) return;
				sendToHost({ op: "end", id });
			},
			destroy() {
				if (state.closed) return;
				state.closed = true;
				conns.delete(id);
				sendToHost({ op: "close", id });
			},
			pause() {
				if (state.closed || state.paused) return;
				state.paused = true;
				sendToHost({ op: "pause", id, paused: true });
			},
			resume() {
				if (state.closed || !state.paused) return;
				state.paused = false;
				sendToHost({ op: "pause", id, paused: false });
			},
		};
		state.conn = conn;
		conns.set(id, state);
		const hsCopy = openMsg.handshake ? openMsg.handshake.slice() : undefined;
		sendToHost(
			{ op: "open", id, ...openMsg, ...(hsCopy ? { handshake: hsCopy } : {}) },
			hsCopy ? [hsCopy.buffer] : undefined,
		);
		return conn;
	}

	function handleMessage(msg: IrohToWorker): void {
		const st = conns.get(msg.id);
		if (!st || st.closed) return;
		if (msg.op === "connected") {
			st.ev.onConnect();
			return;
		}
		if (msg.op === "data") {
			st.ev.onData(msg.data);
			return;
		}
		if (msg.op === "drain") {
			st.buffered = Math.max(0, st.buffered - msg.written);
			st.ev.onDrain();
			return;
		}
		if (msg.op === "end") {
			st.ev.onEnd();
			return;
		}
		if (msg.op === "close") {
			st.closed = true;
			conns.delete(msg.id);
			st.ev.onClose(msg.error ? new Error(msg.error) : null);
		}
	}

	return {
		handleMessage,
		ownsName(name: string): boolean {
			const norm = normName(name);
			return norm === "iroh" || norm.endsWith(".iroh");
		},
		lookup(name: string): Promise<string[]> {
			const norm = normName(name);
			const svc = byAlias.get(norm);
			if (svc) return Promise.resolve([svc.ip]);
			if (norm === "iroh" || norm.endsWith(".iroh")) {
				return Promise.reject(Object.assign(new Error(`unknown iroh service ${norm}`), { code: "ENOTFOUND" }));
			}
			if (exitProxyTicket) {
				if (!isValidExitLookupName(norm)) {
					return Promise.reject(Object.assign(new Error(`invalid host ${norm}`), { code: "ENOTFOUND" }));
				}
				return Promise.resolve([allocFakeIp(norm)]);
			}
			return inner.lookup(name);
		},
		connect(addr: { host: string; port: number }, ev: NetConnectionEvents): NetConnection {
			const svcEntry = byIp.get(addr.host);
			if (svcEntry) {
				const rawMode = svcEntry.svc.protocol === "raw";
				const alpn = rawMode ? (svcEntry.svc.alpn || DUMBPIPE_ALPN) : DUMBPIPE_ALPN;
				const handshake = rawMode ? undefined : DUMBPIPE_HANDSHAKE;
				log?.(`[iroh] dialing service ${svcEntry.fqdn} (${rawMode ? `alpn=${alpn}` : "dumbpipe"})`);
				return openOverlayConn({ target: svcEntry.svc.ticket, alpn, handshake }, ev);
			}
			if (exitProxyTicket) {
				const mappedHost = fakeToHost.get(addr.host);
				if (mappedHost) {
					touchFake(addr.host, mappedHost);
				} else {
					const rawIp = parseValidIpv4(addr.host);
					if (rawIp !== null && (isFakeNetstackIp(rawIp) || isBlockedLoopbackOrLinkLocalIpv4(rawIp))) {
						return refusedConnection(ev, `refused unmapped or reserved destination ${addr.host}`);
					}
				}
				const realHost = mappedHost ?? addr.host;
				return openOverlayConn(
					{
						target: exitProxyTicket,
						alpn: IROH_HTTP_PROXY_ALPN,
						connectHost: realHost,
						connectPort: addr.port,
					},
					ev,
				);
			}
			return inner.connect(addr, ev);
		},
		udp(addr: { host: string; port: number }, ev: NetDatagramEvents): NetDatagramSocket {
			if (byIp.has(addr.host) || exitProxyTicket || !inner.udp) {
				let dead = false;
				queueMicrotask(() => {
					if (!dead) ev.onClose(Object.assign(new Error("UDP not supported over Iroh TCP tunnel"), { code: "ECONNREFUSED" }));
				});
				return { send() {}, close() { dead = true; } };
			}
			return inner.udp(addr, ev);
		},
		saveState(): NetBackendState | undefined {
			const innerState = inner.saveState?.();
			if (!exitProxyTicket || fakeToHost.size === 0) return innerState;
			const irohFakeHosts: Record<string, string> = {};
			for (const [ip, host] of fakeToHost) irohFakeHosts[ip] = host;
			return { ...(innerState ?? {}), irohFakeHosts };
		},
		restoreState(state: NetBackendState): void {
			if (state && typeof state === "object" && state.irohFakeHosts && typeof state.irohFakeHosts === "object") {
				fakeToHost.clear();
				hostToFake.clear();
				for (const [ip, host] of Object.entries(state.irohFakeHosts as Record<string, unknown>)) {
					if (fakeToHost.size >= FAKE_SIZE - 2) break;
					const parsed = parseValidIpv4(ip);
					if (parsed === null || parsed >>> 17 !== 0x6309) continue;
					if (typeof host === "string" && isValidExitLookupName(normName(host))) {
						const cleanHost = normName(host);
						fakeToHost.set(ip, cleanHost);
						hostToFake.set(cleanHost, ip);
					}
				}
			}
			inner.restoreState?.(state);
		},
		close(): void {
			closed = true;
			for (const [id, st] of conns) {
				st.closed = true;
				sendToHost({ op: "close", id });
				st.ev.onClose(new Error("iroh transport closed"));
			}
			conns.clear();
			inner.close?.();
		},
	};
}

interface HostStreamEntry {
	stream: IrohStreamHandle | null;
	aborted: boolean;
	paused: boolean;
	recvEnded: boolean;
	endQueued: boolean;
	sendFinished: boolean;
	wakeRead: (() => void) | null;
	writeChain: Promise<void>;
}

/**
 * Owner-thread bridge connecting a lazy-loaded IrohTransport (such as Wasm iroh 1.7)
 * to the kernel worker's IrohWorkerOverlay via structured messages.
 */
export class IrohHostBridge {
	#transport: IrohTransport;
	#post: (msg: IrohToWorker, transfer?: ArrayBuffer[]) => void;
	#log: (msg: string) => void;
	#closed = false;
	#streams = new Map<number, HostStreamEntry>();

	constructor(
		transport: IrohTransport,
		post: (msg: IrohToWorker, transfer?: ArrayBuffer[]) => void,
		log: (msg: string) => void = () => {},
	) {
		this.#transport = transport;
		this.#post = post;
		this.#log = log;
	}

	get transport(): IrohTransport { return this.#transport; }

	receive(msg: IrohFromWorker): void {
		if (this.#closed) return;
		if (msg.op === "open") {
			void this.#handleOpen(msg);
			return;
		}
		const entry = this.#streams.get(msg.id);
		if (!entry || entry.aborted) return;

		if (msg.op === "data") {
			if (entry.endQueued) return;
			const bytes = msg.data;
			entry.writeChain = entry.writeChain.then(async () => {
				if (entry.aborted || !entry.stream) return;
				try {
					await entry.stream.write(bytes);
					if (!entry.aborted && !this.#closed) {
						this.#post({ op: "drain", id: msg.id, written: bytes.length });
					}
				} catch (err) {
					this.#failStream(msg.id, err);
				}
			});
			return;
		}
		if (msg.op === "end") {
			if (entry.endQueued) return;
			entry.endQueued = true;
			entry.writeChain = entry.writeChain.then(async () => {
				if (entry.aborted || !entry.stream) return;
				try {
					await entry.stream.finish();
					entry.sendFinished = true;
					this.#maybeCompleteStream(msg.id, entry);
				} catch (err) {
					this.#failStream(msg.id, err);
				}
			});
			return;
		}
		if (msg.op === "pause") {
			entry.paused = msg.paused;
			if (!msg.paused && entry.wakeRead) {
				const wake = entry.wakeRead;
				entry.wakeRead = null;
				wake();
			}
			return;
		}
		if (msg.op === "close") {
			this.#dropStream(msg.id);
		}
	}

	#maybeCompleteStream(id: number, entry: HostStreamEntry): void {
		if (entry.aborted || !entry.recvEnded || !entry.sendFinished) return;
		entry.aborted = true;
		this.#streams.delete(id);
		if (!this.#closed) this.#post({ op: "close", id });
	}

	async #handleOpen(msg: Extract<IrohFromWorker, { op: "open" }>): Promise<void> {
		if (this.#streams.size >= MAX_STREAMS) {
			this.#post({ op: "close", id: msg.id, error: "iroh stream limit reached" });
			return;
		}
		let resolveReady!: () => void;
		const readyP = new Promise<void>((r) => { resolveReady = r; });
		const entry: HostStreamEntry = {
			stream: null,
			aborted: false,
			paused: false,
			recvEnded: false,
			endQueued: false,
			sendFinished: false,
			wakeRead: null,
			writeChain: readyP,
		};
		this.#streams.set(msg.id, entry);

		let timer: ReturnType<typeof setTimeout> | undefined;
		const openWork = (async (): Promise<{ stream: IrohStreamHandle; leftover: Uint8Array | null }> => {
			const stream = await this.#transport.openStream({
				target: msg.target,
				alpn: msg.alpn,
				handshake: msg.handshake,
			});
			if (entry.aborted || this.#closed) {
				try { stream.abort(); } catch {}
				throw new Error("aborted");
			}
			// Bind stream immediately so timeout/drop during CONNECT can abort it cleanly
			entry.stream = stream;
			let leftover: Uint8Array | null = null;
			if (msg.connectHost && msg.connectPort) {
				const req = buildHttpConnectRequest(msg.connectHost, msg.connectPort);
				await stream.write(req);
				const rest = await readHttpConnectResponse(stream);
				if (rest.length > 0) leftover = rest;
			}
			return { stream, leftover };
		})();
		// Always observe late settlement to prevent unhandled rejections and leak-abort late streams
		openWork.then(
			({ stream }) => {
				if (entry.aborted || this.#closed) {
					try { stream.abort(); } catch {}
				}
			},
			() => {},
		);

		try {
			const timeoutP = new Promise<never>((_, rej) => {
				timer = setTimeout(() => rej(new Error(`iroh connect timed out after ${CONNECT_TIMEOUT_MS} ms`)), CONNECT_TIMEOUT_MS);
			});
			const { stream, leftover } = await Promise.race([openWork, timeoutP]);
			if (timer) clearTimeout(timer);

			if (entry.aborted || this.#closed) {
				try { stream.abort(); } catch {}
				resolveReady();
				return;
			}
			entry.stream = stream;
			this.#post({ op: "connected", id: msg.id });
			if (leftover && leftover.length > 0) {
				const copy = leftover.slice();
				this.#post({ op: "data", id: msg.id, data: copy }, [copy.buffer]);
			}
			resolveReady();
			void this.#readLoop(msg.id, entry, stream);
		} catch (err) {
			if (timer) clearTimeout(timer);
			const wasAborted = entry.aborted;
			entry.aborted = true;
			this.#streams.delete(msg.id);
			try { entry.stream?.abort(); } catch {}
			entry.stream = null;
			resolveReady();
			if (!wasAborted && !this.#closed) {
				const reason = err instanceof Error ? err.message : String(err);
				this.#log(`[iroh] stream ${msg.id} failed (${reason})`);
				this.#post({ op: "close", id: msg.id, error: reason });
			}
		}
	}

	async #readLoop(id: number, entry: HostStreamEntry, stream: IrohStreamHandle): Promise<void> {
		try {
			while (!entry.aborted && !this.#closed) {
				if (entry.paused) {
					await new Promise<void>((r) => { entry.wakeRead = r; });
					if (entry.aborted || this.#closed) break;
				}
				const chunk = await stream.read(STREAM_READ_CHUNK);
				if (entry.aborted || this.#closed) break;
				if (!chunk || chunk.length === 0) {
					entry.recvEnded = true;
					this.#post({ op: "end", id });
					this.#maybeCompleteStream(id, entry);
					return;
				}
				const copy = chunk.slice();
				this.#post({ op: "data", id, data: copy }, [copy.buffer]);
			}
		} catch (err) {
			this.#failStream(id, err);
		}
	}

	#failStream(id: number, err: unknown): void {
		const entry = this.#streams.get(id);
		if (!entry || entry.aborted) return;
		entry.aborted = true;
		this.#streams.delete(id);
		if (entry.wakeRead) {
			const w = entry.wakeRead;
			entry.wakeRead = null;
			w();
		}
		try { entry.stream?.abort(); } catch {}
		entry.stream = null;
		if (!this.#closed) {
			const reason = err instanceof Error ? err.message : String(err);
			this.#post({ op: "close", id, error: reason });
		}
	}

	#dropStream(id: number): void {
		const entry = this.#streams.get(id);
		if (!entry) return;
		entry.aborted = true;
		this.#streams.delete(id);
		if (entry.wakeRead) {
			const w = entry.wakeRead;
			entry.wakeRead = null;
			w();
		}
		try { entry.stream?.abort(); } catch {}
		entry.stream = null;
	}

	async close(): Promise<void> {
		if (this.#closed) return;
		this.#closed = true;
		for (const id of [...this.#streams.keys()]) this.#dropStream(id);
		try {
			await this.#transport.close();
		} catch {}
	}
}
