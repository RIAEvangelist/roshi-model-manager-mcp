"""Thread-safe SQLite FTS5 state store for Roshi's Model Manager."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any


def utc_ts() -> float:
    return time.time()


class ModelManagerDB:
    """SQLite state database with WAL mode, FTS5 model search, leases, and VRAM queue."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS runners (
                        runner_id TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        installed INTEGER NOT NULL DEFAULT 0,
                        binary_path TEXT,
                        venv_path TEXT,
                        version TEXT,
                        modalities_json TEXT NOT NULL DEFAULT '[]',
                        formats_json TEXT NOT NULL DEFAULT '[]',
                        capabilities_json TEXT NOT NULL DEFAULT '{}',
                        install_strategy TEXT,
                        updated_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS models (
                        model_id TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        modality TEXT NOT NULL,
                        task_tags_json TEXT NOT NULL DEFAULT '[]',
                        format TEXT NOT NULL,
                        compatible_runners_json TEXT NOT NULL DEFAULT '[]',
                        preferred_runner TEXT,
                        file_path TEXT NOT NULL UNIQUE,
                        size_bytes INTEGER NOT NULL DEFAULT 0,
                        fast_fingerprint TEXT,
                        sha256 TEXT,
                        quantization TEXT,
                        estimated_vram_mb INTEGER NOT NULL DEFAULT 0,
                        source TEXT NOT NULL DEFAULT 'local',
                        quality_tier TEXT DEFAULT 'standard',
                        notes TEXT DEFAULT '',
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );

                    CREATE VIRTUAL TABLE IF NOT EXISTS models_fts USING fts5(
                        model_id UNINDEXED,
                        display_name,
                        modality,
                        task_tags,
                        format,
                        source,
                        notes
                    );

                    CREATE INDEX IF NOT EXISTS idx_models_modality ON models(modality);
                    CREATE INDEX IF NOT EXISTS idx_models_sha256 ON models(sha256);
                    CREATE INDEX IF NOT EXISTS idx_models_fingerprint ON models(fast_fingerprint);

                    CREATE TABLE IF NOT EXISTS profiles (
                        profile_name TEXT PRIMARY KEY,
                        model_id TEXT,
                        runner_id TEXT NOT NULL,
                        port INTEGER,
                        args_json TEXT NOT NULL DEFAULT '[]',
                        env_json TEXT NOT NULL DEFAULT '{}',
                        gpu_layers INTEGER,
                        context_size INTEGER,
                        idle_ttl_sec INTEGER,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        notes TEXT DEFAULT '',
                        updated_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS instances (
                        instance_id TEXT PRIMARY KEY,
                        model_id TEXT NOT NULL,
                        runner_id TEXT NOT NULL,
                        profile_name TEXT,
                        pid INTEGER,
                        endpoint_url TEXT,
                        port INTEGER,
                        status TEXT NOT NULL,
                        gpu_index INTEGER,
                        estimated_vram_mb INTEGER NOT NULL DEFAULT 0,
                        measured_vram_mb INTEGER NOT NULL DEFAULT 0,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        idle_ttl_sec INTEGER,
                        log_path TEXT,
                        command_json TEXT NOT NULL DEFAULT '[]',
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        started_at REAL NOT NULL,
                        last_used_at REAL NOT NULL,
                        stopped_at REAL
                    );

                    CREATE TABLE IF NOT EXISTS external_processes (
                        pid INTEGER PRIMARY KEY,
                        process_name TEXT NOT NULL,
                        cmdline TEXT,
                        vram_mb INTEGER NOT NULL DEFAULT 0,
                        ram_mb INTEGER NOT NULL DEFAULT 0,
                        gpu_index INTEGER,
                        detected_kind TEXT,
                        endpoint_url TEXT,
                        owner_hint TEXT,
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        last_seen_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS leases (
                        lease_id TEXT PRIMARY KEY,
                        instance_id TEXT,
                        model_id TEXT,
                        owner TEXT NOT NULL,
                        purpose TEXT NOT NULL DEFAULT '',
                        priority INTEGER NOT NULL DEFAULT 50,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        expires_at REAL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS vram_queue (
                        queue_id TEXT PRIMARY KEY,
                        requester TEXT NOT NULL,
                        task TEXT,
                        model_id TEXT,
                        runner_id TEXT,
                        required_vram_mb INTEGER NOT NULL DEFAULT 0,
                        priority INTEGER NOT NULL DEFAULT 50,
                        strategy_prefs_json TEXT NOT NULL DEFAULT '[]',
                        status TEXT NOT NULL DEFAULT 'queued',
                        notes TEXT DEFAULT '',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_type TEXT NOT NULL,
                        actor TEXT NOT NULL DEFAULT 'system',
                        summary TEXT NOT NULL,
                        payload_json TEXT NOT NULL DEFAULT '{}',
                        created_at REAL NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def add_event(
        self,
        event_type: str,
        summary: str,
        payload: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> dict[str, Any]:
        now = utc_ts()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO events (event_type, actor, summary, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (event_type, actor, summary, json.dumps(payload or {}), now),
                )
                event_id = cur.lastrowid
                # Keep table bounded to recent 2000 events
                conn.execute(
                    "DELETE FROM events WHERE event_id NOT IN (SELECT event_id FROM events ORDER BY event_id DESC LIMIT 2000)"
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "event_id": event_id,
            "event_type": event_type,
            "actor": actor,
            "summary": summary,
            "payload": payload or {},
            "created_at": now,
        }

    def list_events(self, limit: int = 50, since_id: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if since_id > 0:
                    rows = conn.execute(
                        "SELECT * FROM events WHERE event_id > ? ORDER BY event_id ASC LIMIT ?",
                        (since_id, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM events ORDER BY event_id DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
            finally:
                conn.close()
        items = [
            {
                "event_id": r["event_id"],
                "event_type": r["event_type"],
                "actor": r["actor"],
                "summary": r["summary"],
                "payload": json.loads(r["payload_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        if since_id <= 0:
            items.reverse()
        return items

    # ------------------------------------------------------------------
    # Runners
    # ------------------------------------------------------------------
    def upsert_runner(self, runner: dict[str, Any]) -> None:
        now = utc_ts()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO runners (
                        runner_id, display_name, installed, binary_path, venv_path,
                        version, modalities_json, formats_json, capabilities_json,
                        install_strategy, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(runner_id) DO UPDATE SET
                        display_name=excluded.display_name,
                        installed=excluded.installed,
                        binary_path=excluded.binary_path,
                        venv_path=excluded.venv_path,
                        version=excluded.version,
                        modalities_json=excluded.modalities_json,
                        formats_json=excluded.formats_json,
                        capabilities_json=excluded.capabilities_json,
                        install_strategy=excluded.install_strategy,
                        updated_at=excluded.updated_at
                    """,
                    (
                        runner["runner_id"],
                        runner.get("display_name", runner["runner_id"]),
                        1 if runner.get("installed") else 0,
                        runner.get("binary_path"),
                        runner.get("venv_path"),
                        runner.get("version"),
                        json.dumps(runner.get("modalities", [])),
                        json.dumps(runner.get("formats", [])),
                        json.dumps(runner.get("capabilities", {})),
                        runner.get("install_strategy"),
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def list_runners(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM runners ORDER BY runner_id ASC").fetchall()
            finally:
                conn.close()
        return [
            {
                "runner_id": r["runner_id"],
                "display_name": r["display_name"],
                "installed": bool(r["installed"]),
                "binary_path": r["binary_path"],
                "venv_path": r["venv_path"],
                "version": r["version"],
                "modalities": json.loads(r["modalities_json"] or "[]"),
                "formats": json.loads(r["formats_json"] or "[]"),
                "capabilities": json.loads(r["capabilities_json"] or "{}"),
                "install_strategy": r["install_strategy"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    def _row_to_model(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "model_id": r["model_id"],
            "display_name": r["display_name"],
            "modality": r["modality"],
            "task_tags": json.loads(r["task_tags_json"] or "[]"),
            "format": r["format"],
            "compatible_runners": json.loads(r["compatible_runners_json"] or "[]"),
            "preferred_runner": r["preferred_runner"],
            "file_path": r["file_path"],
            "size_bytes": r["size_bytes"],
            "size_gb": round(r["size_bytes"] / (1024**3), 3) if r["size_bytes"] else 0.0,
            "fast_fingerprint": r["fast_fingerprint"],
            "sha256": r["sha256"],
            "quantization": r["quantization"],
            "estimated_vram_mb": r["estimated_vram_mb"],
            "source": r["source"],
            "quality_tier": r["quality_tier"],
            "notes": r["notes"],
            "metadata": json.loads(r["metadata_json"] or "{}"),
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def upsert_model(self, model: dict[str, Any]) -> dict[str, Any]:
        now = utc_ts()
        file_path = str(model["file_path"])
        task_tags = list(dict.fromkeys([str(t).lower() for t in model.get("task_tags", []) if t]))
        compat = list(dict.fromkeys([str(r) for r in model.get("compatible_runners", []) if r]))
        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT model_id, created_at, task_tags_json, notes, sha256 FROM models WHERE file_path = ?",
                    (file_path,),
                ).fetchone()
                if existing:
                    model_id = existing["model_id"]
                    created_at = existing["created_at"]
                    old_tags = json.loads(existing["task_tags_json"] or "[]")
                    task_tags = list(dict.fromkeys([*old_tags, *task_tags]))
                    notes = model.get("notes") if model.get("notes") is not None else existing["notes"]
                    sha256 = model.get("sha256") or existing["sha256"]
                else:
                    model_id = model.get("model_id") or f"mdl-{uuid.uuid4().hex[:10]}"
                    created_at = now
                    notes = model.get("notes", "")
                    sha256 = model.get("sha256")

                conn.execute(
                    """
                    INSERT INTO models (
                        model_id, display_name, modality, task_tags_json, format,
                        compatible_runners_json, preferred_runner, file_path,
                        size_bytes, fast_fingerprint, sha256, quantization,
                        estimated_vram_mb, source, quality_tier, notes,
                        metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(file_path) DO UPDATE SET
                        display_name=excluded.display_name,
                        modality=excluded.modality,
                        task_tags_json=excluded.task_tags_json,
                        format=excluded.format,
                        compatible_runners_json=excluded.compatible_runners_json,
                        preferred_runner=excluded.preferred_runner,
                        size_bytes=excluded.size_bytes,
                        fast_fingerprint=excluded.fast_fingerprint,
                        sha256=COALESCE(excluded.sha256, models.sha256),
                        quantization=COALESCE(excluded.quantization, models.quantization),
                        estimated_vram_mb=excluded.estimated_vram_mb,
                        source=excluded.source,
                        quality_tier=excluded.quality_tier,
                        notes=excluded.notes,
                        metadata_json=excluded.metadata_json,
                        updated_at=excluded.updated_at
                    """,
                    (
                        model_id,
                        model["display_name"],
                        model["modality"],
                        json.dumps(task_tags),
                        model["format"],
                        json.dumps(compat),
                        model.get("preferred_runner") or (compat[0] if compat else None),
                        file_path,
                        int(model.get("size_bytes", 0)),
                        model.get("fast_fingerprint"),
                        sha256,
                        model.get("quantization"),
                        int(model.get("estimated_vram_mb", 0)),
                        model.get("source", "local"),
                        model.get("quality_tier", "standard"),
                        notes or "",
                        json.dumps(model.get("metadata", {})),
                        created_at,
                        now,
                    ),
                )
                conn.execute("DELETE FROM models_fts WHERE model_id = ?", (model_id,))
                conn.execute(
                    """
                    INSERT INTO models_fts (model_id, display_name, modality, task_tags, format, source, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        model["display_name"],
                        model["modality"],
                        " ".join(task_tags),
                        model["format"],
                        model.get("source", "local"),
                        notes or "",
                    ),
                )
                conn.commit()
                row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
                return self._row_to_model(row)
            finally:
                conn.close()

    def get_model(self, model_id_or_name: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM models WHERE model_id = ? OR lower(display_name) = lower(?) LIMIT 1",
                    (model_id_or_name, model_id_or_name),
                ).fetchone()
                if not row:
                    row = conn.execute(
                        "SELECT * FROM models WHERE lower(display_name) LIKE lower(?) ORDER BY updated_at DESC LIMIT 1",
                        (f"%{model_id_or_name}%",),
                    ).fetchone()
                return self._row_to_model(row) if row else None
            finally:
                conn.close()

    def list_models(
        self,
        modality: str | None = None,
        runner: str | None = None,
        source: str | None = None,
        query: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                clauses: list[str] = []
                params: list[Any] = []
                if modality:
                    clauses.append("m.modality = ?")
                    params.append(modality.lower())
                if source:
                    clauses.append("m.source = ?")
                    params.append(source.lower())
                if runner:
                    clauses.append("m.compatible_runners_json LIKE ?")
                    params.append(f'%"{runner}"%')

                if query:
                    safe_q = " ".join(
                        tok for tok in "".join(ch if ch.isalnum() or ch in "-_" else " " for ch in query).split() if tok
                    )
                    if safe_q:
                        fts_query = " OR ".join(f"{tok}*" for tok in safe_q.split())
                        sql = """
                            SELECT m.* FROM models m
                            JOIN models_fts f ON m.model_id = f.model_id
                            WHERE models_fts MATCH ?
                        """
                        full_params: list[Any] = [fts_query]
                        if clauses:
                            sql += " AND " + " AND ".join(clauses)
                            full_params.extend(params)
                        sql += " ORDER BY m.size_bytes DESC LIMIT ?"
                        full_params.append(limit)
                        rows = conn.execute(sql, full_params).fetchall()
                        return [self._row_to_model(r) for r in rows]

                sql = "SELECT m.* FROM models m"
                if clauses:
                    sql += " WHERE " + " AND ".join(clauses)
                sql += " ORDER BY m.modality ASC, m.display_name ASC LIMIT ?"
                params.append(limit)
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_model(r) for r in rows]
            finally:
                conn.close()

    def update_model_tags(
        self,
        model_id: str,
        modality: str | None = None,
        add_tags: list[str] | None = None,
        remove_tags: list[str] | None = None,
        quality_tier: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        m = self.get_model(model_id)
        if not m:
            return None
        tags = list(m["task_tags"])
        if add_tags:
            for t in add_tags:
                tl = t.strip().lower()
                if tl and tl not in tags:
                    tags.append(tl)
        if remove_tags:
            rm = {t.strip().lower() for t in remove_tags}
            tags = [t for t in tags if t not in rm]
        m["task_tags"] = tags
        if modality:
            m["modality"] = modality.strip().lower()
        if quality_tier:
            m["quality_tier"] = quality_tier.strip().lower()
        if notes is not None:
            m["notes"] = notes
        return self.upsert_model(m)

    def delete_model(self, model_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM models WHERE model_id = ?", (model_id,))
                conn.execute("DELETE FROM models_fts WHERE model_id = ?", (model_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def prune_missing_files(self) -> int:
        removed = 0
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT model_id, file_path, source FROM models").fetchall()
                for r in rows:
                    if r["source"] == "ollama_api":
                        continue
                    if not Path(r["file_path"]).exists():
                        conn.execute("DELETE FROM models WHERE model_id = ?", (r["model_id"],))
                        conn.execute("DELETE FROM models_fts WHERE model_id = ?", (r["model_id"],))
                        removed += 1
                conn.commit()
            finally:
                conn.close()
        return removed

    def update_model_sha256(self, model_id: str, sha256: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE models SET sha256 = ?, updated_at = ? WHERE model_id = ?",
                    (sha256, utc_ts(), model_id),
                )
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Profiles
    # ------------------------------------------------------------------
    def upsert_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        now = utc_ts()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO profiles (
                        profile_name, model_id, runner_id, port, args_json, env_json,
                        gpu_layers, context_size, idle_ttl_sec, pinned, notes, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(profile_name) DO UPDATE SET
                        model_id=excluded.model_id,
                        runner_id=excluded.runner_id,
                        port=excluded.port,
                        args_json=excluded.args_json,
                        env_json=excluded.env_json,
                        gpu_layers=excluded.gpu_layers,
                        context_size=excluded.context_size,
                        idle_ttl_sec=excluded.idle_ttl_sec,
                        pinned=excluded.pinned,
                        notes=excluded.notes,
                        updated_at=excluded.updated_at
                    """,
                    (
                        profile["profile_name"],
                        profile.get("model_id"),
                        profile["runner_id"],
                        profile.get("port"),
                        json.dumps(profile.get("args", [])),
                        json.dumps(profile.get("env", {})),
                        profile.get("gpu_layers"),
                        profile.get("context_size"),
                        profile.get("idle_ttl_sec"),
                        1 if profile.get("pinned") else 0,
                        profile.get("notes", ""),
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return self.get_profile(profile["profile_name"]) or profile

    def get_profile(self, profile_name: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                r = conn.execute("SELECT * FROM profiles WHERE profile_name = ?", (profile_name,)).fetchone()
            finally:
                conn.close()
        if not r:
            return None
        return {
            "profile_name": r["profile_name"],
            "model_id": r["model_id"],
            "runner_id": r["runner_id"],
            "port": r["port"],
            "args": json.loads(r["args_json"] or "[]"),
            "env": json.loads(r["env_json"] or "{}"),
            "gpu_layers": r["gpu_layers"],
            "context_size": r["context_size"],
            "idle_ttl_sec": r["idle_ttl_sec"],
            "pinned": bool(r["pinned"]),
            "notes": r["notes"],
            "updated_at": r["updated_at"],
        }

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT profile_name FROM profiles ORDER BY profile_name ASC").fetchall()
            finally:
                conn.close()
        return [p for r in rows if (p := self.get_profile(r["profile_name"]))]

    def delete_profile(self, profile_name: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM profiles WHERE profile_name = ?", (profile_name,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Managed Instances
    # ------------------------------------------------------------------
    def _row_to_instance(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "instance_id": r["instance_id"],
            "model_id": r["model_id"],
            "runner_id": r["runner_id"],
            "profile_name": r["profile_name"],
            "pid": r["pid"],
            "endpoint_url": r["endpoint_url"],
            "port": r["port"],
            "status": r["status"],
            "gpu_index": r["gpu_index"],
            "estimated_vram_mb": r["estimated_vram_mb"],
            "measured_vram_mb": r["measured_vram_mb"],
            "pinned": bool(r["pinned"]),
            "idle_ttl_sec": r["idle_ttl_sec"],
            "log_path": r["log_path"],
            "command": json.loads(r["command_json"] or "[]"),
            "metadata": json.loads(r["metadata_json"] or "{}"),
            "started_at": r["started_at"],
            "last_used_at": r["last_used_at"],
            "stopped_at": r["stopped_at"],
        }

    def upsert_instance(self, inst: dict[str, Any]) -> dict[str, Any]:
        now = utc_ts()
        instance_id = inst.get("instance_id") or f"inst-{uuid.uuid4().hex[:8]}"
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO instances (
                        instance_id, model_id, runner_id, profile_name, pid, endpoint_url,
                        port, status, gpu_index, estimated_vram_mb, measured_vram_mb,
                        pinned, idle_ttl_sec, log_path, command_json, metadata_json,
                        started_at, last_used_at, stopped_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(instance_id) DO UPDATE SET
                        pid=excluded.pid,
                        endpoint_url=excluded.endpoint_url,
                        port=excluded.port,
                        status=excluded.status,
                        gpu_index=excluded.gpu_index,
                        estimated_vram_mb=excluded.estimated_vram_mb,
                        measured_vram_mb=excluded.measured_vram_mb,
                        pinned=excluded.pinned,
                        idle_ttl_sec=excluded.idle_ttl_sec,
                        log_path=excluded.log_path,
                        command_json=excluded.command_json,
                        metadata_json=excluded.metadata_json,
                        last_used_at=excluded.last_used_at,
                        stopped_at=excluded.stopped_at
                    """,
                    (
                        instance_id,
                        inst["model_id"],
                        inst["runner_id"],
                        inst.get("profile_name"),
                        inst.get("pid"),
                        inst.get("endpoint_url"),
                        inst.get("port"),
                        inst.get("status", "starting"),
                        inst.get("gpu_index"),
                        int(inst.get("estimated_vram_mb", 0)),
                        int(inst.get("measured_vram_mb", 0)),
                        1 if inst.get("pinned") else 0,
                        inst.get("idle_ttl_sec"),
                        inst.get("log_path"),
                        json.dumps(inst.get("command", [])),
                        json.dumps(inst.get("metadata", {})),
                        float(inst.get("started_at", now)),
                        float(inst.get("last_used_at", now)),
                        inst.get("stopped_at"),
                    ),
                )
                conn.commit()
                row = conn.execute("SELECT * FROM instances WHERE instance_id = ?", (instance_id,)).fetchone()
                return self._row_to_instance(row)
            finally:
                conn.close()

    def get_instance(self, instance_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                r = conn.execute("SELECT * FROM instances WHERE instance_id = ?", (instance_id,)).fetchone()
                return self._row_to_instance(r) if r else None
            finally:
                conn.close()

    def list_instances(self, active_only: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if active_only:
                    rows = conn.execute(
                        "SELECT * FROM instances WHERE status IN ('starting', 'running', 'degraded') ORDER BY started_at DESC"
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM instances ORDER BY started_at DESC LIMIT 100").fetchall()
                return [self._row_to_instance(r) for r in rows]
            finally:
                conn.close()

    def mark_instance_stopped(self, instance_id: str, status: str = "stopped") -> None:
        now = utc_ts()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE instances SET status = ?, stopped_at = ? WHERE instance_id = ?",
                    (status, now, instance_id),
                )
                conn.execute("DELETE FROM leases WHERE instance_id = ?", (instance_id,))
                conn.commit()
            finally:
                conn.close()

    def touch_instance(self, instance_id: str, measured_vram_mb: int | None = None, status: str | None = None) -> None:
        now = utc_ts()
        with self._lock:
            conn = self._connect()
            try:
                if measured_vram_mb is not None and status is not None:
                    conn.execute(
                        "UPDATE instances SET last_used_at = ?, measured_vram_mb = ?, status = ? WHERE instance_id = ?",
                        (now, int(measured_vram_mb), status, instance_id),
                    )
                elif measured_vram_mb is not None:
                    conn.execute(
                        "UPDATE instances SET measured_vram_mb = ? WHERE instance_id = ?",
                        (int(measured_vram_mb), instance_id),
                    )
                else:
                    conn.execute("UPDATE instances SET last_used_at = ? WHERE instance_id = ?", (now, instance_id))
                conn.commit()
            finally:
                conn.close()

    def set_instance_pinned(self, instance_id: str, pinned: bool) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE instances SET pinned = ? WHERE instance_id = ?",
                    (1 if pinned else 0, instance_id),
                )
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # External Processes
    # ------------------------------------------------------------------
    def replace_external_processes(self, procs: list[dict[str, Any]]) -> None:
        now = utc_ts()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM external_processes")
                for p in procs:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO external_processes (
                            pid, process_name, cmdline, vram_mb, ram_mb, gpu_index,
                            detected_kind, endpoint_url, owner_hint, metadata_json, last_seen_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(p["pid"]),
                            str(p.get("process_name", "unknown")),
                            p.get("cmdline", ""),
                            int(p.get("vram_mb", 0)),
                            int(p.get("ram_mb", 0)),
                            p.get("gpu_index"),
                            p.get("detected_kind", "unknown_gpu_process"),
                            p.get("endpoint_url"),
                            p.get("owner_hint"),
                            json.dumps(p.get("metadata", {})),
                            now,
                        ),
                    )
                conn.commit()
            finally:
                conn.close()

    def list_external_processes(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM external_processes ORDER BY vram_mb DESC, pid ASC").fetchall()
            finally:
                conn.close()
        return [
            {
                "pid": r["pid"],
                "process_name": r["process_name"],
                "cmdline": r["cmdline"],
                "vram_mb": r["vram_mb"],
                "ram_mb": r["ram_mb"],
                "gpu_index": r["gpu_index"],
                "detected_kind": r["detected_kind"],
                "endpoint_url": r["endpoint_url"],
                "owner_hint": r["owner_hint"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "last_seen_at": r["last_seen_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Collaborative Leases
    # ------------------------------------------------------------------
    def create_lease(
        self,
        owner: str,
        instance_id: str | None = None,
        model_id: str | None = None,
        purpose: str = "",
        priority: int = 50,
        pinned: bool = False,
        ttl_sec: int | None = 1800,
    ) -> dict[str, Any]:
        now = utc_ts()
        lease_id = f"lease-{uuid.uuid4().hex[:8]}"
        expires_at = (now + ttl_sec) if (ttl_sec and ttl_sec > 0) else None
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO leases (
                        lease_id, instance_id, model_id, owner, purpose,
                        priority, pinned, expires_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lease_id,
                        instance_id,
                        model_id,
                        owner,
                        purpose,
                        int(priority),
                        1 if pinned else 0,
                        expires_at,
                        now,
                        now,
                    ),
                )
                if instance_id:
                    conn.execute("UPDATE instances SET last_used_at = ? WHERE instance_id = ?", (now, instance_id))
                conn.commit()
            finally:
                conn.close()
        return {
            "lease_id": lease_id,
            "instance_id": instance_id,
            "model_id": model_id,
            "owner": owner,
            "purpose": purpose,
            "priority": int(priority),
            "pinned": bool(pinned),
            "expires_at": expires_at,
            "created_at": now,
            "updated_at": now,
        }

    def renew_lease(self, lease_id: str, ttl_sec: int = 1800) -> dict[str, Any] | None:
        now = utc_ts()
        expires_at = (now + ttl_sec) if ttl_sec > 0 else None
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE leases SET expires_at = ?, updated_at = ? WHERE lease_id = ?",
                    (expires_at, now, lease_id),
                )
                if cur.rowcount == 0:
                    return None
                r = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
                conn.commit()
            finally:
                conn.close()
        return {
            "lease_id": r["lease_id"],
            "instance_id": r["instance_id"],
            "model_id": r["model_id"],
            "owner": r["owner"],
            "purpose": r["purpose"],
            "priority": r["priority"],
            "pinned": bool(r["pinned"]),
            "expires_at": r["expires_at"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def release_lease(self, lease_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM leases WHERE lease_id = ?", (lease_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def list_leases(self, instance_id: str | None = None, purge_expired: bool = True) -> list[dict[str, Any]]:
        now = utc_ts()
        with self._lock:
            conn = self._connect()
            try:
                if purge_expired:
                    conn.execute("DELETE FROM leases WHERE expires_at IS NOT NULL AND expires_at < ?", (now,))
                    conn.commit()
                if instance_id:
                    rows = conn.execute(
                        "SELECT * FROM leases WHERE instance_id = ? ORDER BY priority DESC, created_at ASC",
                        (instance_id,),
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM leases ORDER BY priority DESC, created_at ASC").fetchall()
            finally:
                conn.close()
        return [
            {
                "lease_id": r["lease_id"],
                "instance_id": r["instance_id"],
                "model_id": r["model_id"],
                "owner": r["owner"],
                "purpose": r["purpose"],
                "priority": r["priority"],
                "pinned": bool(r["pinned"]),
                "expires_at": r["expires_at"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Collaborative VRAM Queue
    # ------------------------------------------------------------------
    def enqueue_vram_request(
        self,
        requester: str,
        required_vram_mb: int,
        task: str | None = None,
        model_id: str | None = None,
        runner_id: str | None = None,
        priority: int = 50,
        strategy_prefs: list[str] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        now = utc_ts()
        queue_id = f"q-{uuid.uuid4().hex[:8]}"
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO vram_queue (
                        queue_id, requester, task, model_id, runner_id, required_vram_mb,
                        priority, strategy_prefs_json, status, notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?)
                    """,
                    (
                        queue_id,
                        requester,
                        task,
                        model_id,
                        runner_id,
                        int(required_vram_mb),
                        int(priority),
                        json.dumps(strategy_prefs or ["queue", "evict"]),
                        notes,
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "queue_id": queue_id,
            "requester": requester,
            "task": task,
            "model_id": model_id,
            "runner_id": runner_id,
            "required_vram_mb": int(required_vram_mb),
            "priority": int(priority),
            "strategy_prefs": strategy_prefs or ["queue", "evict"],
            "status": "queued",
            "notes": notes,
            "created_at": now,
            "updated_at": now,
        }

    def list_queue(self, active_only: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if active_only:
                    rows = conn.execute(
                        "SELECT * FROM vram_queue WHERE status IN ('queued', 'ready') ORDER BY priority DESC, created_at ASC"
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM vram_queue ORDER BY created_at DESC LIMIT 100").fetchall()
            finally:
                conn.close()
        return [
            {
                "queue_id": r["queue_id"],
                "requester": r["requester"],
                "task": r["task"],
                "model_id": r["model_id"],
                "runner_id": r["runner_id"],
                "required_vram_mb": r["required_vram_mb"],
                "priority": r["priority"],
                "strategy_prefs": json.loads(r["strategy_prefs_json"] or "[]"),
                "status": r["status"],
                "notes": r["notes"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def update_queue_status(self, queue_id: str, status: str, notes: str | None = None) -> bool:
        now = utc_ts()
        with self._lock:
            conn = self._connect()
            try:
                if notes is not None:
                    cur = conn.execute(
                        "UPDATE vram_queue SET status = ?, notes = ?, updated_at = ? WHERE queue_id = ?",
                        (status, notes, now, queue_id),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE vram_queue SET status = ?, updated_at = ? WHERE queue_id = ?",
                        (status, now, queue_id),
                    )
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()
