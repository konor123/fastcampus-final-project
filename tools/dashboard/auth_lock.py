"""Session, PIN rate-limiting, generation-fenced control lock, and audit log."""
from __future__ import annotations

import collections
import hmac
import ipaddress
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


class AuthError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_name(raw: str | None, fallback: str = "팀원") -> str:
    if not raw:
        return fallback
    cleaned = _CTRL_RE.sub("", str(raw)).strip()
    if not cleaned:
        return fallback
    return cleaned[:24]


def utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def origin_allowed(origin: str | None, host: str | None) -> bool:
    """Allow non-browser requests without Origin, or same-host Origin."""
    if not origin:
        return True
    if not host:
        return False
    norm_origin = origin.strip().lower()
    if norm_origin == "null":
        return False
    if "://" not in norm_origin:
        return False
    origin_host = norm_origin.split("://", 1)[1].split("/", 1)[0]
    return origin_host == host.strip().lower()


def is_loopback_ip(ip: str | None) -> bool:
    if not ip:
        return False
    raw = ip.strip()
    if raw.startswith("::ffff:"):
        raw = raw[7:]
    try:
        return ipaddress.ip_address(raw).is_loopback
    except ValueError:
        return False


def _header_get(headers: Mapping[str, Any] | Any, key: str) -> str:
    if headers is None:
        return ""
    val = headers.get(key)
    if val is None:
        return ""
    return str(val).strip()


def resolve_client_ip(peer_ip: str, headers: Mapping[str, Any] | Any) -> str:
    """Trust CF-Connecting-IP / X-Forwarded-For only from loopback cloudflared."""
    clean_peer = (peer_ip or "unknown").strip()
    if clean_peer.startswith("::ffff:"):
        clean_peer = clean_peer[7:]
    if is_loopback_ip(clean_peer):
        cf_ip = _header_get(headers, "CF-Connecting-IP")
        if cf_ip:
            return cf_ip.split(",", 1)[0].strip()
        xff = _header_get(headers, "X-Forwarded-For")
        if xff:
            return xff.split(",", 1)[0].strip()
    return clean_peer


def is_https_request(peer_ip: str, headers: Mapping[str, Any] | Any) -> bool:
    if not is_loopback_ip(peer_ip):
        return False
    proto = _header_get(headers, "X-Forwarded-Proto").lower()
    if proto == "https":
        return True
    cf_visitor = _header_get(headers, "CF-Visitor").lower()
    return '"https"' in cf_visitor


_LOCAL_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),  # Tailscale CGNAT
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


def is_local_direct(peer_ip: str, headers: Mapping[str, Any] | Any) -> bool:
    """True when request came directly from loopback/LAN/Tailscale, not Cloudflare."""
    clean_peer = (peer_ip or "").strip()
    if clean_peer.startswith("::ffff:"):
        clean_peer = clean_peer[7:]
    if is_loopback_ip(clean_peer):
        if _header_get(headers, "CF-Connecting-IP") or _header_get(headers, "CF-Ray") or _header_get(headers, "X-Forwarded-For"):
            return False
        return True
    try:
        addr = ipaddress.ip_address(clean_peer)
    except ValueError:
        return False
    return any(addr in net for net in _LOCAL_NETWORKS if addr.version == net.version)


@dataclass
class Session:
    sid: str
    name: str
    remote_ip: str
    created_at: float
    last_seen_mono: float
    last_seen_wall: float
    tab_nonce: str = ""
    visible: bool = True
    authenticated: bool = False


class AuditLog:
    def __init__(self, maxlen: int = 200):
        self._lock = threading.Lock()
        self._items: collections.deque[dict[str, Any]] = collections.deque(maxlen=maxlen)
        self._seq = 0

    def add(self, level: str, actor: str, action: str, detail: str = "") -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            entry = {
                "seq": self._seq,
                "ts": utc_iso(),
                "level": level,
                "actor": sanitize_name(actor, "system"),
                "action": action,
                "detail": str(detail)[:300],
            }
            self._items.append(entry)
            return entry

    def recent(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            if limit <= 0:
                return []
            return list(self._items)[-limit:]


class PinGuard:
    """Constant-time team PIN verifier with per-IP failure rate limit."""

    def __init__(
        self,
        pin: str | None = None,
        pin_file: Path | str | None = None,
        allow_no_pin: bool = False,
        max_failures: int = 5,
        lockout_s: float = 30.0,
        window_s: float = 60.0,
    ):
        self.allow_no_pin = allow_no_pin
        self.max_failures = max_failures
        self.lockout_s = lockout_s
        self.window_s = window_s
        self._lock = threading.Lock()
        self._failures: dict[str, list[float]] = {}
        self._locked_until: dict[str, float] = {}
        self.pin_file = Path(pin_file) if pin_file else None
        self._pin = self._init_pin(pin)

    def _init_pin(self, explicit_pin: str | None) -> str | None:
        if explicit_pin is not None and explicit_pin.strip():
            return explicit_pin.strip()
        env_pin = os.environ.get("DASHBOARD_PIN", "").strip()
        if env_pin:
            return env_pin
        if self.allow_no_pin:
            return None
        if self.pin_file is not None:
            if self.pin_file.exists():
                val = self.pin_file.read_text(encoding="utf-8").strip()
                if val:
                    return val
            generated = f"{secrets.randbelow(1_000_000):06d}"
            self.pin_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.pin_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                fp.write(generated + "\n")
            os.chmod(self.pin_file, 0o600)
            return generated
        return f"{secrets.randbelow(1_000_000):06d}"

    @property
    def pin_required(self) -> bool:
        return self._pin is not None

    def verify(self, submitted: str | None, remote_ip: str, now_mono: float | None = None) -> None:
        if self._pin is None:
            return
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            until = self._locked_until.get(remote_ip, 0.0)
            if now < until:
                wait_s = int(max(1.0, until - now))
                raise AuthError(429, "pin_locked_out", f"PIN 시도 초과: {wait_s}초 후 재시도하세요.")
            cand = (submitted or "").strip()
            ok = bool(cand) and hmac.compare_digest(cand.encode("utf-8"), self._pin.encode("utf-8"))
            if ok:
                self._failures.pop(remote_ip, None)
                self._locked_until.pop(remote_ip, None)
                return
            history = [t for t in self._failures.get(remote_ip, []) if now - t <= self.window_s]
            history.append(now)
            self._failures[remote_ip] = history
            if len(history) >= self.max_failures:
                self._locked_until[remote_ip] = now + self.lockout_s
                self._failures.pop(remote_ip, None)
                raise AuthError(
                    429,
                    "pin_locked_out",
                    f"PIN {self.max_failures}회 실패: {int(self.lockout_s)}초 잠금되었습니다.",
                )
            raise AuthError(401, "invalid_pin", "팀 PIN이 일치하지 않습니다.")


class ControlLock:
    """Single-owner lease + shorter ARM watchdog + generation fencing."""

    def __init__(
        self,
        lease_ttl_s: float = 90.0,
        arm_ttl_s: float = 30.0,
        presence_ttl_s: float = 20.0,
        boot_id: str | None = None,
        audit: AuditLog | None = None,
    ):
        self.lease_ttl_s = float(lease_ttl_s)
        self.arm_ttl_s = float(arm_ttl_s)
        self.presence_ttl_s = float(presence_ttl_s)
        self.boot_id = boot_id or secrets.token_hex(6)
        self.audit = audit or AuditLog()
        self._lock = threading.Lock()
        self._sessions: dict[str, Session] = {}

        self._generation = 1
        self._holder_sid: str | None = None
        self._holder_name: str | None = None
        self._holder_ip: str | None = None
        self._holder_nonce: str | None = None
        self._lease_deadline_mono: float | None = None

        self._armed = False
        self._arm_deadline_mono: float | None = None

        self._stop_latched = False
        self._stop_actor: str | None = None
        self._stop_reason: str | None = None
        self._stop_ts: str | None = None

    def _expire_locked(self, now: float) -> None:
        if self._holder_sid is not None and self._lease_deadline_mono is not None:
            if now >= self._lease_deadline_mono:
                prev = self._holder_name or "unknown"
                self._clear_holder_locked(bump_gen=True)
                self.audit.add("warn", prev, "lock_expired", "제어권 임대 시간이 만료되어 자동 해제 및 무장 해제되었습니다.")
        if self._armed and self._arm_deadline_mono is not None and now >= self._arm_deadline_mono:
            self._armed = False
            self._arm_deadline_mono = None
            actor = self._holder_name or "system"
            self.audit.add("warn", actor, "arm_expired", "ARM 감시 시간(30초) 만료로 자동 무장 해제되었습니다.")

        stale_sids = [
            sid for sid, sess in self._sessions.items()
            if now - sess.last_seen_mono > max(self.presence_ttl_s * 3.0, self.lease_ttl_s + 30.0)
            and sid != self._holder_sid
        ]
        for sid in stale_sids:
            self._sessions.pop(sid, None)

    def _clear_holder_locked(self, bump_gen: bool = True) -> None:
        self._holder_sid = None
        self._holder_name = None
        self._holder_ip = None
        self._holder_nonce = None
        self._lease_deadline_mono = None
        self._armed = False
        self._arm_deadline_mono = None
        if bump_gen:
            self._generation += 1

    def ensure_session(
        self,
        sid: str | None,
        remote_ip: str,
        name: str | None = None,
        tab_nonce: str | None = None,
        now_mono: float | None = None,
    ) -> tuple[Session, bool]:
        now = time.monotonic() if now_mono is None else now_mono
        wall = time.time()
        with self._lock:
            self._expire_locked(now)
            created = False
            sess = self._sessions.get(sid) if sid else None
            if sess is None:
                new_sid = secrets.token_urlsafe(24)
                sess = Session(
                    sid=new_sid,
                    name=sanitize_name(name, f"팀원-{remote_ip.split('.')[-1] or '0'}"),
                    remote_ip=remote_ip,
                    created_at=wall,
                    last_seen_mono=now,
                    last_seen_wall=wall,
                    tab_nonce=(tab_nonce or "").strip()[:64],
                )
                self._sessions[new_sid] = sess
                created = True
            else:
                if name is not None and name.strip():
                    sess.name = sanitize_name(name, sess.name)
                    if self._holder_sid == sess.sid:
                        self._holder_name = sess.name
                if tab_nonce:
                    sess.tab_nonce = tab_nonce.strip()[:64]
                sess.remote_ip = remote_ip
                sess.last_seen_mono = now
                sess.last_seen_wall = wall
            return sess, created

    def touch_session(self, sid: str | None, now_mono: float | None = None) -> Session | None:
        if not sid:
            return None
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            sess = self._sessions.get(sid)
            if sess is not None:
                sess.last_seen_mono = now
                sess.last_seen_wall = time.time()
            return sess

    def get_session(self, sid: str | None) -> Session | None:
        if not sid:
            return None
        with self._lock:
            return self._sessions.get(sid)

    def mark_authenticated(
        self,
        sid: str | None,
        remote_ip: str,
        name: str | None = None,
        tab_nonce: str | None = None,
        now_mono: float | None = None,
    ) -> Session:
        sess, _ = self.ensure_session(sid, remote_ip, name=name, tab_nonce=tab_nonce, now_mono=now_mono)
        with self._lock:
            sess.authenticated = True
            self.audit.add("info", sess.name, "session_login", f"ip={remote_ip}")
            return sess

    def is_authenticated(self, sid: str | None) -> bool:
        if not sid:
            return False
        with self._lock:
            sess = self._sessions.get(sid)
            return bool(sess and sess.authenticated)

    def logout(self, sid: str | None, now_mono: float | None = None) -> None:
        if not sid:
            return
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            sess = self._sessions.get(sid)
            name = sess.name if sess else "unknown"
            if self._holder_sid == sid:
                self._clear_holder_locked(bump_gen=True)
                self.audit.add("info", name, "lock_released_logout", f"gen={self._generation}")
            if sess is not None:
                sess.authenticated = False
                self._sessions.pop(sid, None)
                self.audit.add("info", name, "session_logout", "")

    def acquire(
        self,
        sid: str,
        name: str,
        remote_ip: str,
        tab_nonce: str,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        nonce = (tab_nonce or "").strip()
        if len(nonce) < 8:
            raise AuthError(400, "missing_tab_nonce", "탭 식별 난수가 필요합니다.")
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            sess = self._sessions.get(sid)
            if sess is None:
                raise AuthError(401, "missing_session", "세션이 만료되었습니다. 새로고침 후 시도하세요.")
            sess.name = sanitize_name(name, sess.name)
            sess.tab_nonce = nonce[:64]
            sess.last_seen_mono = now
            sess.last_seen_wall = time.time()
            sess.visible = True

            if self._holder_sid is None:
                self._generation += 1
                self._holder_sid = sid
                self._holder_name = sess.name
                self._holder_ip = remote_ip
                self._holder_nonce = nonce[:64]
                self._lease_deadline_mono = now + self.lease_ttl_s
                self._armed = False
                self._arm_deadline_mono = None
                self.audit.add("info", sess.name, "lock_acquired", f"gen={self._generation}, ip={remote_ip}")
                return self._snapshot_locked(now, sid, nonce[:64])

            if self._holder_sid == sid and self._holder_nonce == nonce[:64]:
                self._holder_name = sess.name
                self._lease_deadline_mono = now + self.lease_ttl_s
                return self._snapshot_locked(now, sid, nonce[:64])

            raise AuthError(
                423,
                "lock_held",
                f"현재 '{self._holder_name}'님이 제어권을 보유 중입니다.",
            )

    def heartbeat(
        self,
        sid: str,
        tab_nonce: str,
        visible: bool = True,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        nonce = (tab_nonce or "").strip()[:64]
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            sess = self._sessions.get(sid)
            if sess is not None:
                sess.last_seen_mono = now
                sess.last_seen_wall = time.time()
                sess.visible = bool(visible)

            is_holder = self._holder_sid == sid and self._holder_nonce == nonce and bool(nonce)
            if is_holder:
                if not visible:
                    if self._armed:
                        self._armed = False
                        self._arm_deadline_mono = None
                        self._generation += 1
                        self.audit.add(
                            "warn",
                            self._holder_name or "owner",
                            "arm_dropped_hidden",
                            "탭 비활성화로 자동 무장 해제되었습니다.",
                        )
                else:
                    self._lease_deadline_mono = now + self.lease_ttl_s
                    if self._armed:
                        self._arm_deadline_mono = now + self.arm_ttl_s
            return self._snapshot_locked(now, sid, nonce)

    def release(self, sid: str, tab_nonce: str, now_mono: float | None = None) -> dict[str, Any]:
        nonce = (tab_nonce or "").strip()[:64]
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            if self._holder_sid is None:
                return self._snapshot_locked(now, sid, nonce)
            if self._holder_sid != sid or self._holder_nonce != nonce:
                raise AuthError(403, "not_lock_holder", "제어권 보유자만 해제할 수 있습니다.")
            prev = self._holder_name or "owner"
            self._clear_holder_locked(bump_gen=True)
            self.audit.add("info", prev, "lock_released", f"gen={self._generation}")
            return self._snapshot_locked(now, sid, nonce)

    def takeover(
        self,
        sid: str,
        name: str,
        remote_ip: str,
        tab_nonce: str,
        robot_busy: bool = False,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        nonce = (tab_nonce or "").strip()
        if len(nonce) < 8:
            raise AuthError(400, "missing_tab_nonce", "탭 식별 난수가 필요합니다.")
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            if robot_busy:
                raise AuthError(
                    409,
                    "robot_busy",
                    "로봇이 동작 중이므로 제어권을 인수할 수 없습니다. 먼저 즉시 정지를 누르세요.",
                )
            sess = self._sessions.get(sid)
            if sess is None:
                raise AuthError(401, "missing_session", "세션이 만료되었습니다. 새로고침 후 시도하세요.")
            prev = self._holder_name
            sess.name = sanitize_name(name, sess.name)
            sess.tab_nonce = nonce[:64]
            sess.last_seen_mono = now
            sess.last_seen_wall = time.time()
            sess.visible = True

            self._generation += 1
            self._holder_sid = sid
            self._holder_name = sess.name
            self._holder_ip = remote_ip
            self._holder_nonce = nonce[:64]
            self._lease_deadline_mono = now + self.lease_ttl_s
            self._armed = False
            self._arm_deadline_mono = None
            detail = f"prev={prev or 'none'} -> gen={self._generation}, ip={remote_ip}"
            self.audit.add("warn", sess.name, "lock_takeover", detail)
            return self._snapshot_locked(now, sid, nonce[:64])

    def set_arm(
        self,
        sid: str,
        tab_nonce: str,
        armed: bool,
        now_mono: float | None = None,
        external_stop_latched: bool = False,
    ) -> dict[str, Any]:
        nonce = (tab_nonce or "").strip()[:64]
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            if self._holder_sid is None or self._holder_sid != sid or self._holder_nonce != nonce:
                raise AuthError(403, "not_lock_holder", "제어권 보유자만 ARM 상태를 변경할 수 있습니다.")
            if armed and (self._stop_latched or external_stop_latched):
                raise AuthError(409, "stop_latched", "정지 잠금 상태입니다. 현장 확인 후 정지 해제를 먼저 수행하세요.")
            self._armed = bool(armed)
            self._arm_deadline_mono = (now + self.arm_ttl_s) if self._armed else None
            self._generation += 1
            self.audit.add(
                "warn" if self._armed else "info",
                self._holder_name or "owner",
                "arm_enabled" if self._armed else "arm_disabled",
                f"gen={self._generation}",
            )
            return self._snapshot_locked(now, sid, nonce)

    def force_disarm(self, reason: str, actor: str = "system", now_mono: float | None = None) -> int:
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            if self._armed:
                self._armed = False
                self._arm_deadline_mono = None
                self._generation += 1
                self.audit.add("warn", actor, "force_disarm", reason)
            return self._generation

    def trigger_stop(self, actor: str, reason: str = "web_stop_request", now_mono: float | None = None) -> int:
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            prev = self._holder_name
            self._clear_holder_locked(bump_gen=True)
            self._stop_latched = True
            self._stop_actor = sanitize_name(actor, "observer")
            self._stop_reason = reason
            self._stop_ts = utc_iso()
            self.audit.add(
                "error",
                self._stop_actor,
                "stop_requested",
                f"gen={self._generation}, prev_owner={prev or 'none'}, reason={reason}",
            )
            return self._generation

    def sync_stop_latched(self, latched: bool) -> None:
        with self._lock:
            if latched and not self._stop_latched:
                self._stop_latched = True
                self._armed = False
                self._arm_deadline_mono = None
                self._generation += 1

    def clear_stop(self, sid: str, tab_nonce: str, now_mono: float | None = None) -> dict[str, Any]:
        nonce = (tab_nonce or "").strip()[:64]
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            if self._holder_sid is None or self._holder_sid != sid or self._holder_nonce != nonce:
                raise AuthError(403, "not_lock_holder", "제어권 보유자만 정지 잠금을 해제할 수 있습니다.")
            self._stop_latched = False
            self._armed = False
            self._arm_deadline_mono = None
            self._generation += 1
            self.audit.add("warn", self._holder_name or "owner", "stop_cleared", f"gen={self._generation}")
            return self._snapshot_locked(now, sid, nonce)

    def validate_command(
        self,
        sid: str | None,
        tab_nonce: str | None,
        expected_generation: int | None = None,
        require_armed: bool = True,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        nonce = (tab_nonce or "").strip()[:64]
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            if not sid or self._holder_sid != sid or not nonce or self._holder_nonce != nonce:
                raise AuthError(403, "not_lock_holder", "제어권을 획득한 탭에서만 실행할 수 있습니다.")
            if expected_generation is not None and int(expected_generation) != self._generation:
                raise AuthError(409, "stale_generation", "제어권 세대가 변경되었습니다. 상태를 다시 확인하세요.")
            if self._stop_latched:
                raise AuthError(409, "stop_latched", "정지 잠금 상태입니다. 현장 확인 후 정지 해제가 필요합니다.")
            if require_armed and not self._armed:
                raise AuthError(403, "not_armed", "모션 활성화(ARM) 스위치가 꺼져 있습니다.")
            return {
                "generation": self._generation,
                "boot_id": self.boot_id,
                "holder_name": self._holder_name,
                "holder_ip": self._holder_ip,
            }

    def snapshot(
        self,
        viewer_sid: str | None = None,
        viewer_nonce: str | None = None,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            self._expire_locked(now)
            return self._snapshot_locked(now, viewer_sid, (viewer_nonce or "").strip()[:64])

    def _snapshot_locked(self, now: float, viewer_sid: str | None, viewer_nonce: str) -> dict[str, Any]:
        lease_rem = (
            max(0.0, self._lease_deadline_mono - now)
            if self._holder_sid is not None and self._lease_deadline_mono is not None
            else 0.0
        )
        arm_rem = (
            max(0.0, self._arm_deadline_mono - now)
            if self._armed and self._arm_deadline_mono is not None
            else 0.0
        )
        online = []
        for sess in self._sessions.values():
            age = now - sess.last_seen_mono
            if age <= self.presence_ttl_s or sess.sid == self._holder_sid:
                online.append(
                    {
                        "name": sess.name,
                        "ip": sess.remote_ip,
                        "is_holder": sess.sid == self._holder_sid,
                        "visible": sess.visible,
                        "idle_s": round(age, 1),
                    }
                )
        online.sort(key=lambda item: (not item["is_holder"], item["name"]))
        is_me = (
            viewer_sid is not None
            and self._holder_sid == viewer_sid
            and bool(viewer_nonce)
            and self._holder_nonce == viewer_nonce
        )
        return {
            "boot_id": self.boot_id,
            "generation": self._generation,
            "holder_name": self._holder_name,
            "holder_ip": self._holder_ip,
            "is_holder": is_me,
            "lease_remaining_s": round(lease_rem, 1),
            "lease_ttl_s": self.lease_ttl_s,
            "armed": self._armed,
            "arm_remaining_s": round(arm_rem, 1),
            "arm_ttl_s": self.arm_ttl_s,
            "stop_latched": self._stop_latched,
            "stop_actor": self._stop_actor,
            "stop_reason": self._stop_reason,
            "stop_ts": self._stop_ts,
            "online_count": len(online),
            "online_users": online,
        }
