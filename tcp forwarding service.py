#!/usr/bin/env python3
"""
Single-file TCP broadcast fanout service with web configuration.

Features
--------
- Multiple fanout groups
- Configurable inbound TCP host/port per group
- Configurable outbound TCP endpoints per group
- Web UI for add/edit/delete
- REST API
- Persistent JSON config file
- Runtime listener reload on configuration changes
- Per-endpoint connect timeout, write timeout, and reconnect logic
- Background reconnects that do not block healthy endpoints

Traffic semantics
-----------------
Each enabled fanout group keeps one outbound TCP connection open per endpoint.
Bytes received from any inbound client are broadcast to all currently connected
endpoints. Responses from endpoints are read and ignored. If an endpoint is
disconnected, bytes arriving while it is down are dropped for that endpoint;
reconnection proceeds in the background.

Install
-------
    python -m pip install fastapi uvicorn

Run
---
    python fanout.py --web-host 0.0.0.0 --web-port 8080 --config config.json

Open
----
    http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import socket
import struct
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field


# -----------------------------------------------------------------------------
# Globals / logging
# -----------------------------------------------------------------------------

LOG = logging.getLogger("tcp_fanout")
CONFIG_PATH = Path("config.json")
CONFIG_LOCK = asyncio.Lock()


# -----------------------------------------------------------------------------
# Data models
# -----------------------------------------------------------------------------

class Target(BaseModel):
    host: str = Field(..., min_length=1)
    port: int = Field(..., ge=1, le=65535)


class FanoutGroup(BaseModel):
    id: str = Field(..., min_length=1)
    listen_host: str = "0.0.0.0"
    listen_port: int = Field(..., ge=1, le=65535)
    enabled: bool = True
    targets: List[Target] = Field(default_factory=list)

    buffer_size: int = Field(default=65536, ge=1, le=16 * 1024 * 1024)
    connect_timeout_seconds: float = Field(default=5.0, gt=0)
    write_timeout_seconds: float = Field(default=5.0, gt=0)
    reconnect_delay_seconds: float = Field(default=2.0, ge=0)
    max_reconnect_attempts: int = Field(default=0, ge=0)  # 0 = unlimited
    tcp_keepalive_enabled: bool = True
    tcp_keepalive_idle_seconds: float = Field(default=15.0, gt=0)
    tcp_keepalive_interval_seconds: float = Field(default=5.0, gt=0)
    tcp_keepalive_probe_count: int = Field(default=3, ge=1)


class AppConfig(BaseModel):
    groups: List[FanoutGroup] = Field(default_factory=list)


# -----------------------------------------------------------------------------
# Compatibility helpers
# -----------------------------------------------------------------------------

def model_dump(model: BaseModel) -> Dict[str, Any]:
    """Support both Pydantic v1 and v2."""
    if hasattr(model, "model_dump"):
        return model.model_dump()  # type: ignore[attr-defined]
    return model.dict()  # type: ignore[no-any-return]


def parse_config_obj(data: Dict[str, Any]) -> AppConfig:
    if hasattr(AppConfig, "model_validate"):
        return AppConfig.model_validate(data)  # type: ignore[attr-defined]
    return AppConfig.parse_obj(data)  # type: ignore[attr-defined]


def parse_group_obj(data: Dict[str, Any]) -> FanoutGroup:
    if hasattr(FanoutGroup, "model_validate"):
        return FanoutGroup.model_validate(data)  # type: ignore[attr-defined]
    return FanoutGroup.parse_obj(data)  # type: ignore[attr-defined]


def configure_tcp_keepalive(sock_obj: Any, group: FanoutGroup, label: str) -> None:
    if not group.tcp_keepalive_enabled or sock_obj is None:
        return

    raw_sock = getattr(sock_obj, "_sock", sock_obj)
    sock_obj.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)

    idle_seconds = max(1, int(group.tcp_keepalive_idle_seconds))
    interval_seconds = max(1, int(group.tcp_keepalive_interval_seconds))
    probe_count = max(1, int(group.tcp_keepalive_probe_count))

    if hasattr(socket, "SIO_KEEPALIVE_VALS") and hasattr(raw_sock, "ioctl"):
        raw_sock.ioctl(
            socket.SIO_KEEPALIVE_VALS,
            struct.pack("III", 1, idle_seconds * 1000, interval_seconds * 1000),
        )
        LOG.debug(
            "upstream=%s tcp_keepalive enabled idle=%ss interval=%ss platform=windows",
            label,
            idle_seconds,
            interval_seconds,
        )
        return

    tcp_options = (
        ("TCP_KEEPIDLE", idle_seconds),
        ("TCP_KEEPALIVE", idle_seconds),
        ("TCP_KEEPINTVL", interval_seconds),
        ("TCP_KEEPCNT", probe_count),
    )

    applied: List[str] = []
    for option_name, value in tcp_options:
        option = getattr(socket, option_name, None)
        if option is None:
            continue

        try:
            sock_obj.setsockopt(socket.IPPROTO_TCP, option, value)
            applied.append(f"{option_name}={value}")
        except OSError as exc:
            LOG.debug("upstream=%s tcp_keepalive option=%s failed error=%s", label, option_name, exc)

    LOG.debug("upstream=%s tcp_keepalive enabled options=%s", label, ",".join(applied) or "default")


# -----------------------------------------------------------------------------
# Config persistence and validation
# -----------------------------------------------------------------------------

def ensure_config_file() -> None:
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(json.dumps({"groups": []}, indent=2), encoding="utf-8")


def load_config() -> AppConfig:
    ensure_config_file()

    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Config file is not valid JSON: {CONFIG_PATH}: {exc}") from exc

    if not isinstance(raw, dict):
        raise RuntimeError(f"Config root must be a JSON object: {CONFIG_PATH}")

    cfg = parse_config_obj(raw)
    validate_config(cfg)
    return cfg


def save_config(cfg: AppConfig) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = CONFIG_PATH.with_suffix(CONFIG_PATH.suffix + ".tmp")
    backup_path = CONFIG_PATH.with_suffix(CONFIG_PATH.suffix + ".bak")

    if CONFIG_PATH.exists():
        backup_path.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    tmp_path.write_text(json.dumps(model_dump(cfg), indent=2), encoding="utf-8")
    tmp_path.replace(CONFIG_PATH)


def validate_config(cfg: AppConfig) -> None:
    ids: Set[str] = set()
    bind_keys: Set[Tuple[str, int]] = set()

    for group in cfg.groups:
        gid = group.id.strip()
        if not gid:
            raise ValueError("group id cannot be blank")
        if gid in ids:
            raise ValueError(f"duplicate group id: {gid}")
        ids.add(gid)

        if len(group.targets) == 0:
            raise ValueError(f"group '{gid}' must contain at least one target")

        if group.enabled:
            bind_key = (group.listen_host, group.listen_port)
            if bind_key in bind_keys:
                raise ValueError(
                    f"duplicate enabled listener binding: {group.listen_host}:{group.listen_port}"
                )
            bind_keys.add(bind_key)


# -----------------------------------------------------------------------------
# Outbound session endpoint
# -----------------------------------------------------------------------------

class UpstreamSession:
    """One persistent outbound TCP session for one group target."""

    def __init__(
        self,
        group: FanoutGroup,
        target: Target,
        status_callback: Optional[Callable[[Target, bool], None]] = None,
    ) -> None:
        self.group = group
        self.target = target
        self.status_callback = status_callback
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None

        self.closed = False
        self.connected_reported = False
        self.reconnect_attempts = 0
        self.disconnect_event = asyncio.Event()
        self.disconnect_event.set()  # Connect immediately after start.

        self.reconnect_task: Optional[asyncio.Task[None]] = None
        self.discard_task: Optional[asyncio.Task[None]] = None
        self.send_lock = asyncio.Lock()

    @property
    def label(self) -> str:
        return f"{self.group.id}/{self.target.host}:{self.target.port}"

    async def start(self) -> None:
        self.reconnect_task = asyncio.create_task(self._reconnect_loop())

    def is_connected(self) -> bool:
        return self.writer is not None and not self.writer.is_closing()

    async def _reconnect_loop(self) -> None:
        while not self.closed:
            await self.disconnect_event.wait()
            self.disconnect_event.clear()

            if self.closed:
                break

            while not self.closed and not self.is_connected():
                if (
                    self.group.max_reconnect_attempts > 0
                    and self.reconnect_attempts >= self.group.max_reconnect_attempts
                ):
                    LOG.warning(
                        "upstream=%s giving up after %s reconnect attempts",
                        self.label,
                        self.reconnect_attempts,
                    )
                    return

                try:
                    await self._connect_once()
                    self.reconnect_attempts = 0
                    LOG.info("upstream=%s connected", self.label)
                    break
                except Exception as exc:
                    self.reconnect_attempts += 1
                    LOG.warning(
                        "upstream=%s connect failed attempt=%s error=%s",
                        self.label,
                        self.reconnect_attempts,
                        exc,
                    )
                    await asyncio.sleep(self.group.reconnect_delay_seconds)

    async def _connect_once(self) -> None:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.target.host, self.target.port),
            timeout=self.group.connect_timeout_seconds,
        )

        configure_tcp_keepalive(writer.get_extra_info("socket"), self.group, self.label)
        self.reader = reader
        self.writer = writer
        self._report_connected()
        self.discard_task = asyncio.create_task(self._discard_responses())

    def _report_connected(self) -> None:
        if self.connected_reported:
            return

        self.connected_reported = True
        if self.status_callback is not None:
            self.status_callback(self.target, True)

    def _report_disconnected(self) -> None:
        if not self.connected_reported:
            return

        self.connected_reported = False
        if self.status_callback is not None:
            self.status_callback(self.target, False)

    async def _discard_responses(self) -> None:
        try:
            reader = self.reader
            if reader is None:
                return

            while not self.closed:
                data = await reader.read(self.group.buffer_size)
                if not data:
                    break
        except Exception as exc:
            LOG.debug("upstream=%s response discard ended error=%s", self.label, exc)
        finally:
            await self._mark_disconnected()

    async def send(self, data: bytes) -> bool:
        """Attempt to send. Returns False when disconnected or the write fails."""
        async with self.send_lock:
            writer = self.writer
            if writer is None or writer.is_closing():
                return False

            try:
                writer.write(data)
                await asyncio.wait_for(
                    writer.drain(),
                    timeout=self.group.write_timeout_seconds,
                )
                return True
            except Exception as exc:
                LOG.warning("upstream=%s write failed error=%s", self.label, exc)
                await self._mark_disconnected()
                return False

    async def _mark_disconnected(self) -> None:
        writer = self.writer
        self.reader = None
        self.writer = None
        self._report_disconnected()

        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

        if not self.closed:
            self.disconnect_event.set()

    async def close(self) -> None:
        self.closed = True
        self.disconnect_event.set()

        if self.reconnect_task is not None:
            self.reconnect_task.cancel()
            try:
                await self.reconnect_task
            except asyncio.CancelledError:
                pass

        if self.discard_task is not None:
            self.discard_task.cancel()
            try:
                await self.discard_task
            except asyncio.CancelledError:
                pass

        await self._mark_disconnected()


# -----------------------------------------------------------------------------
# Inbound listener runtime
# -----------------------------------------------------------------------------

class FanoutGroupRuntime:
    def __init__(self, group: FanoutGroup) -> None:
        self.group = group
        self.server: Optional[asyncio.base_events.Server] = None
        self.upstreams: List[UpstreamSession] = []
        self.client_writers: Set[asyncio.StreamWriter] = set()
        self.client_peers: Dict[asyncio.StreamWriter, str] = {}
        self.target_connections: Dict[str, int] = {}
        self.active_client_tasks: Set[asyncio.Task[Any]] = set()

    @staticmethod
    def _format_peer(peer: Any) -> str:
        if isinstance(peer, tuple) and len(peer) >= 2:
            return f"{peer[0]}:{peer[1]}"
        return str(peer)

    @staticmethod
    def _target_key(target: Target) -> str:
        return f"{target.host}:{target.port}"

    def _mark_target_status(self, target: Target, connected: bool) -> None:
        key = self._target_key(target)
        current_count = self.target_connections.get(key, 0)

        if connected:
            self.target_connections[key] = current_count + 1
            return

        next_count = max(0, current_count - 1)
        if next_count:
            self.target_connections[key] = next_count
        else:
            self.target_connections.pop(key, None)

    async def start(self) -> None:
        if not self.group.enabled:
            return

        self.upstreams = [
            UpstreamSession(self.group, target, self._mark_target_status)
            for target in self.group.targets
        ]
        try:
            await asyncio.gather(*(upstream.start() for upstream in self.upstreams), return_exceptions=True)

            self.server = await asyncio.start_server(
                self._handle_client,
                host=self.group.listen_host,
                port=self.group.listen_port,
            )
        except Exception:
            await asyncio.gather(*(upstream.close() for upstream in self.upstreams), return_exceptions=True)
            self.upstreams.clear()
            raise

        LOG.info(
            "group=%s listening=%s:%s targets=%s",
            self.group.id,
            self.group.listen_host,
            self.group.listen_port,
            len(self.group.targets),
        )

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None

        for writer in list(self.client_writers):
            writer.close()

        for writer in list(self.client_writers):
            try:
                await writer.wait_closed()
            except Exception:
                pass

        tasks = list(self.active_client_tasks)
        for task in tasks:
            task.cancel()

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if self.upstreams:
            await asyncio.gather(*(upstream.close() for upstream in self.upstreams), return_exceptions=True)

        self.upstreams.clear()
        self.client_writers.clear()
        self.client_peers.clear()
        self.target_connections.clear()
        self.active_client_tasks.clear()
        LOG.info("group=%s stopped", self.group.id)

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self.active_client_tasks.add(task)

        self.client_writers.add(writer)
        peer = writer.get_extra_info("peername")
        self.client_peers[writer] = self._format_peer(peer)
        LOG.info("group=%s client_connected=%s", self.group.id, peer)

        try:
            while True:
                data = await reader.read(self.group.buffer_size)
                if not data:
                    break

                # One slow connected endpoint can delay this loop only until its write timeout.
                # Disconnected endpoints return False immediately while reconnecting in background.
                await asyncio.gather(*(upstream.send(data) for upstream in self.upstreams), return_exceptions=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.warning("group=%s client_error=%s error=%s", self.group.id, peer, exc)
        finally:
            self.client_writers.discard(writer)
            self.client_peers.pop(writer, None)

            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

            LOG.info("group=%s client_disconnected=%s", self.group.id, peer)
            if task is not None:
                self.active_client_tasks.discard(task)

    def status(self) -> Dict[str, Any]:
        return {
            "id": self.group.id,
            "enabled": self.group.enabled,
            "listen_host": self.group.listen_host,
            "listen_port": self.group.listen_port,
            "target_count": len(self.group.targets),
            "active_clients": len(self.client_writers),
            "clients": [
                {
                    "endpoint": self._target_key(target),
                    "status": (
                        "Active"
                        if self.target_connections.get(self._target_key(target), 0) > 0
                        else "Not active"
                    ),
                }
                for target in self.group.targets
            ],
        }


# -----------------------------------------------------------------------------
# Runtime manager
# -----------------------------------------------------------------------------

class FanoutManager:
    def __init__(self) -> None:
        self.runtimes: Dict[str, FanoutGroupRuntime] = {}
        self.current_config = AppConfig(groups=[])
        self.lock = asyncio.Lock()

    async def apply_config(self, cfg: AppConfig) -> None:
        validate_config(cfg)

        async with self.lock:
            desired_by_id = {group.id: group for group in cfg.groups}
            existing_ids = set(self.runtimes.keys())
            desired_enabled_ids = {group.id for group in cfg.groups if group.enabled}

            # Stop deleted or disabled runtimes.
            for gid in sorted(existing_ids - desired_enabled_ids):
                runtime = self.runtimes.pop(gid)
                await runtime.stop()

            # Start new or restart changed enabled groups.
            for gid, group in desired_by_id.items():
                if not group.enabled:
                    continue

                current = self.runtimes.get(gid)
                if current is not None and model_dump(current.group) == model_dump(group):
                    continue

                if current is not None:
                    await current.stop()
                    self.runtimes.pop(gid, None)

                runtime = FanoutGroupRuntime(group)
                await runtime.start()
                self.runtimes[gid] = runtime

            self.current_config = cfg

    async def shutdown(self) -> None:
        async with self.lock:
            runtimes = list(self.runtimes.values())
            self.runtimes.clear()

        for runtime in runtimes:
            await runtime.stop()

    def status(self) -> Dict[str, Any]:
        return {
            "running_groups": [runtime.status() for runtime in self.runtimes.values()],
            "configured_group_count": len(self.current_config.groups),
            "running_group_count": len(self.runtimes),
        }


MANAGER = FanoutManager()


# -----------------------------------------------------------------------------
# Config commit / rollback
# -----------------------------------------------------------------------------

async def commit_config(new_cfg: AppConfig) -> None:
    """Apply runtime changes, then persist. Roll back runtime on failure."""
    validate_config(new_cfg)

    async with CONFIG_LOCK:
        old_cfg = load_config()

        try:
            await MANAGER.apply_config(new_cfg)
            save_config(new_cfg)
        except Exception:
            LOG.exception("config apply failed; attempting runtime rollback")
            try:
                await MANAGER.apply_config(old_cfg)
            except Exception:
                LOG.exception("runtime rollback failed")
            raise


# -----------------------------------------------------------------------------
# FastAPI application lifecycle
# -----------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg = load_config()
    await MANAGER.apply_config(cfg)
    try:
        yield
    finally:
        await MANAGER.shutdown()


app = FastAPI(
    title="TCP Fanout Manager",
    version="1.0.0",
    lifespan=lifespan,
)


# -----------------------------------------------------------------------------
# Web/API routes
# -----------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return INDEX_HTML


@app.get("/api/groups")
async def list_groups() -> Dict[str, Any]:
    cfg = load_config()
    return model_dump(cfg)


@app.get("/api/status")
async def status() -> Dict[str, Any]:
    return MANAGER.status()


@app.post("/api/groups", status_code=201)
async def create_group(group: FanoutGroup) -> Dict[str, Any]:
    cfg = load_config()

    if any(existing.id == group.id for existing in cfg.groups):
        raise HTTPException(status_code=409, detail=f"group '{group.id}' already exists")

    next_cfg = AppConfig(groups=[*cfg.groups, group])

    try:
        await commit_config(next_cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"listener start failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"group": model_dump(group)}


@app.put("/api/groups/{group_id}")
async def update_group(group_id: str, group: FanoutGroup) -> Dict[str, Any]:
    if group.id != group_id:
        raise HTTPException(status_code=400, detail="path group id must match request body id")

    cfg = load_config()
    found = False
    groups: List[FanoutGroup] = []

    for existing in cfg.groups:
        if existing.id == group_id:
            groups.append(group)
            found = True
        else:
            groups.append(existing)

    if not found:
        raise HTTPException(status_code=404, detail=f"group '{group_id}' not found")

    next_cfg = AppConfig(groups=groups)

    try:
        await commit_config(next_cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"listener start failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"group": model_dump(group)}


@app.delete("/api/groups/{group_id}")
async def delete_group(group_id: str) -> Dict[str, Any]:
    cfg = load_config()
    groups = [group for group in cfg.groups if group.id != group_id]

    if len(groups) == len(cfg.groups):
        raise HTTPException(status_code=404, detail=f"group '{group_id}' not found")

    next_cfg = AppConfig(groups=groups)

    try:
        await commit_config(next_cfg)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"deleted": group_id}


# -----------------------------------------------------------------------------
# Embedded web UI
# -----------------------------------------------------------------------------

INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TCP Fanout Manager</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f7f7f8;
      --panel: #ffffff;
      --text: #171717;
      --muted: #666;
      --border: #d7d7dc;
      --accent: #1457d5;
      --danger: #b42318;
      --ok: #067647;
      --code: #f1f2f4;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #101114;
        --panel: #181a1f;
        --text: #f5f5f6;
        --muted: #b5b6ba;
        --border: #343741;
        --accent: #7aa2ff;
        --danger: #ff8d86;
        --ok: #75d6a7;
        --code: #20232a;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    main {
      max-width: 1200px;
      margin: 0 auto;
      padding: 18px 16px 30px;
    }
    h1 { margin: 0 0 4px; font-size: 1.55rem; }
    h2 { margin: 0 0 8px; font-size: 1.12rem; }
    h3 { font-size: 1rem; }
    .subtitle { color: var(--muted); margin: 0 0 14px; }
    .grid {
      display: grid;
      grid-template-columns: repeat(12, 1fr);
      gap: 12px;
      align-items: start;
    }
    .span-5 { grid-column: span 5; }
    .span-7 { grid-column: span 7; }
    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      box-shadow: 0 1px 2px rgba(0,0,0,.04);
    }
    label {
      display: block;
      font-weight: 600;
      margin: 8px 0 4px;
      font-size: .92rem;
    }
    input, textarea {
      width: 100%;
      padding: 7px 9px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: transparent;
      color: inherit;
      font: inherit;
    }
    textarea {
      min-height: 82px;
      resize: vertical;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .two {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .three {
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 8px;
    }
    .checkbox {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-top: 9px;
    }
    .checkbox input { width: auto; }
    button {
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 7px 11px;
      background: transparent;
      color: inherit;
      font: inherit;
      cursor: pointer;
      font-size: .92rem;
    }
    button.primary {
      border-color: var(--accent);
      color: var(--accent);
      font-weight: 700;
    }
    button.danger {
      color: var(--danger);
      border-color: var(--danger);
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 10px;
    }
    .muted { color: var(--muted); }
    .group-card {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
      margin-top: 8px;
    }
    .group-head {
      display: flex;
      justify-content: space-between;
      gap: 14px;
      align-items: start;
    }
    .pill {
      display: inline-block;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 3px 7px;
      font-size: .8rem;
      color: var(--muted);
    }
    .pill.ok { color: var(--ok); border-color: var(--ok); }
    .pill.off { color: var(--muted); }
    .client-list {
      display: grid;
      gap: 4px;
      margin: 6px 0 0;
    }
    .client-row {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      padding: 5px 7px;
      border: 1px solid var(--border);
      border-radius: 7px;
      font-size: .9rem;
    }
    .notice {
      margin-top: 8px;
      padding: 8px;
      border: 1px solid var(--border);
      border-radius: 7px;
      white-space: pre-wrap;
    }
    .notice.error { color: var(--danger); }
    .notice.success { color: var(--ok); }
    p {
      margin: 8px 0;
    }
    @media (max-width: 920px) {
      .span-5, .span-7 { grid-column: span 12; }
      .two, .three { grid-template-columns: 1fr; }
      .group-head { display: block; }
    }
  </style>
</head>
<body>
<main>
  <h1>TCP Fanout Manager</h1>
  <p class="subtitle">Manage inbound TCP listeners and broadcast endpoints from one web interface.</p>

  <div class="grid">
    <section class="panel span-5">
      <h2>Add or Edit Group</h2>
      <p class="muted">Targets are one per line, formatted as <code>host:port</code>.</p>

      <label for="group-id">Group ID</label>
      <input id="group-id" placeholder="sensor-feed" />

      <div class="two">
        <div>
          <label for="listen-host">Listen host</label>
          <input id="listen-host" value="0.0.0.0" />
        </div>
        <div>
          <label for="listen-port">Input port</label>
          <input id="listen-port" type="number" min="1" max="65535" value="7000" />
        </div>
      </div>

      <label for="targets">Fanout endpoints</label>
      <textarea id="targets" placeholder="192.168.1.100:9100&#10;192.168.1.101:9100"></textarea>

      <div class="three">
        <div>
          <label for="buffer-size">Buffer size</label>
          <input id="buffer-size" type="number" min="1" value="65536" />
        </div>
        <div>
          <label for="connect-timeout">Connect timeout</label>
          <input id="connect-timeout" type="number" min="0.1" step="0.1" value="5" />
        </div>
        <div>
          <label for="write-timeout">Write timeout</label>
          <input id="write-timeout" type="number" min="0.1" step="0.1" value="5" />
        </div>
      </div>

      <div class="two">
        <div>
          <label for="reconnect-delay">Reconnect delay</label>
          <input id="reconnect-delay" type="number" min="0" step="0.1" value="2" />
        </div>
        <div>
          <label for="max-reconnect">Max reconnect attempts</label>
          <input id="max-reconnect" type="number" min="0" value="0" />
        </div>
      </div>

      <label class="checkbox">
        <input id="enabled" type="checkbox" checked />
        Enabled
      </label>

      <div class="actions">
        <button type="button" class="primary" onclick="createGroup()">Add Group</button>
        <button type="button" onclick="updateGroup()">Update Group</button>
        <button type="button" onclick="clearForm()">Clear</button>
      </div>
      <div id="message" class="notice" style="display:none"></div>
    </section>

    <section class="panel span-7">
      <h2>Groups</h2>
      <div id="groups"></div>
    </section>
  </div>
</main>
<script>
function $(id) { return document.getElementById(id); }

function showMessage(message, kind) {
  const el = $('message');
  el.textContent = message;
  el.className = 'notice ' + (kind || '');
  el.style.display = 'block';
}

function clearMessage() {
  $('message').style.display = 'none';
}

function parseTargets(text) {
  return text
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(Boolean)
    .map(line => {
      const idx = line.lastIndexOf(':');
      if (idx <= 0) throw new Error('Invalid target: ' + line);
      const host = line.slice(0, idx).trim();
      const port = Number(line.slice(idx + 1).trim());
      if (!host || !Number.isInteger(port)) throw new Error('Invalid target: ' + line);
      return { host, port };
    });
}

function formGroup() {
  return {
    id: $('group-id').value.trim(),
    listen_host: $('listen-host').value.trim() || '0.0.0.0',
    listen_port: Number($('listen-port').value),
    enabled: $('enabled').checked,
    targets: parseTargets($('targets').value),
    buffer_size: Number($('buffer-size').value),
    connect_timeout_seconds: Number($('connect-timeout').value),
    write_timeout_seconds: Number($('write-timeout').value),
    reconnect_delay_seconds: Number($('reconnect-delay').value),
    max_reconnect_attempts: Number($('max-reconnect').value)
  };
}

function fillForm(group) {
  $('group-id').value = group.id;
  $('listen-host').value = group.listen_host;
  $('listen-port').value = group.listen_port;
  $('enabled').checked = group.enabled;
  $('targets').value = group.targets.map(t => t.host + ':' + t.port).join('\n');
  $('buffer-size').value = group.buffer_size;
  $('connect-timeout').value = group.connect_timeout_seconds;
  $('write-timeout').value = group.write_timeout_seconds;
  $('reconnect-delay').value = group.reconnect_delay_seconds;
  $('max-reconnect').value = group.max_reconnect_attempts;
  clearMessage();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function clearForm() {
  const targetsBox = $('targets');

  $('group-id').value = '';
  $('listen-host').value = '';
  $('listen-port').value = '';
  $('enabled').checked = true;
  targetsBox.value = '';
  targetsBox.defaultValue = '';
  targetsBox.textContent = '';
  $('buffer-size').value = '';
  $('connect-timeout').value = '';
  $('write-timeout').value = '';
  $('reconnect-delay').value = '';
  $('max-reconnect').value = '';
  clearMessage();
}

async function parseResponse(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || JSON.stringify(data));
  }
  return data;
}

async function createGroup() {
  try {
    const group = formGroup();
    const res = await fetch('/api/groups', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(group)
    });
    await parseResponse(res);
    showMessage('Group created.', 'success');
    await refresh();
  } catch (err) {
    showMessage(String(err.message || err), 'error');
  }
}

async function updateGroup() {
  try {
    const group = formGroup();
    const res = await fetch('/api/groups/' + encodeURIComponent(group.id), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(group)
    });
    await parseResponse(res);
    showMessage('Group updated.', 'success');
    await refresh();
  } catch (err) {
    showMessage(String(err.message || err), 'error');
  }
}

async function deleteGroup(id) {
  if (!confirm('Delete group ' + id + '?')) return;

  try {
    const res = await fetch('/api/groups/' + encodeURIComponent(id), {
      method: 'DELETE'
    });
    await parseResponse(res);
    showMessage('Group deleted.', 'success');
    await refresh();
  } catch (err) {
    showMessage(String(err.message || err), 'error');
  }
}

async function toggleGroupEnabled(group) {
  const nextGroup = { ...group, enabled: !group.enabled };

  try {
    const res = await fetch('/api/groups/' + encodeURIComponent(nextGroup.id), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(nextGroup)
    });
    await parseResponse(res);
    showMessage('Group ' + (nextGroup.enabled ? 'enabled.' : 'disabled.'), 'success');
    await refresh();
  } catch (err) {
    showMessage(String(err.message || err), 'error');
  }
}

function esc(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');
}

async function refreshGroups(cfg, status) {
  const groups = cfg.groups || [];
  const runningById = new Map((status.running_groups || []).map(group => [group.id, group]));

  $('groups').innerHTML = groups.length ? groups.map(group => {
    const running = runningById.get(group.id);
    const enabledClass = group.enabled ? 'ok' : 'off';
    const enabledText = group.enabled ? 'Enabled' : 'Disabled';
    const toggleText = group.enabled ? 'Disable' : 'Enable';
    const runtimeText = running ? 'Running' : 'Stopped';
    const runtimeClass = running ? 'ok' : 'off';
    const clients = running ? running.clients || [] : group.targets.map(target => ({
      endpoint: target.host + ':' + target.port,
      status: 'Not active'
    }));
    const clientStatus = clients.length ? clients.map(client => `
      <div class="client-row">
        <span>${esc(client.endpoint)}</span>
        <span class="muted">${esc(client.status)}</span>
      </div>
    `).join('') : '<p class="muted">No clients configured.</p>';
    const groupJson = esc(JSON.stringify(group));

    return `
      <article class="group-card">
        <div class="group-head">
          <div>
            <h3 style="margin:0 0 6px">${esc(group.id)}</h3>
            <div class="muted">Input ${esc(group.listen_host)}:${esc(group.listen_port)}</div>
          </div>
          <div>
            <span class="pill ${enabledClass}">${enabledText}</span>
            <span class="pill ${runtimeClass}">${runtimeText}</span>
          </div>
        </div>
        <div class="client-list">${clientStatus}</div>
        <div class="actions">
          <button onclick='toggleGroupEnabled(JSON.parse("${groupJson.replaceAll('&quot;', '\\\"')}"))'>${toggleText}</button>
          <button onclick='fillForm(JSON.parse("${groupJson.replaceAll('&quot;', '\\\"')}"))'>Edit</button>
          <button class="danger" onclick='deleteGroup(${JSON.stringify(group.id)})'>Delete</button>
        </div>
      </article>
    `;
  }).join('') : '<p class="muted">No fanout groups configured.</p>';
}

async function refresh() {
  const [groupsRes, statusRes] = await Promise.all([
    fetch('/api/groups'),
    fetch('/api/status')
  ]);
  const [cfg, status] = await Promise.all([
    parseResponse(groupsRes),
    parseResponse(statusRes)
  ]);
  await refreshGroups(cfg, status);
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


# -----------------------------------------------------------------------------
# CLI entry point
# -----------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-file TCP fanout service with web configuration")
    parser.add_argument("--config", default="config.json", help="Path to persistent JSON config file")
    parser.add_argument("--web-host", default="0.0.0.0", help="Web admin bind host")
    parser.add_argument("--web-port", type=int, default=8080, help="Web admin bind port")
    parser.add_argument("--log-level", default="INFO", help="Logging level, e.g. DEBUG, INFO, WARNING")
    return parser


def main() -> None:
    global CONFIG_PATH

    args = build_arg_parser().parse_args()
    CONFIG_PATH = Path(args.config)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    ensure_config_file()

    uvicorn.run(
        app,
        host=args.web_host,
        port=args.web_port,
        log_level=str(args.log_level).lower(),
    )


if __name__ == "__main__":
    main()


