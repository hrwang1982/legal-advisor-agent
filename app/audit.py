"""持久化审计账本、会话快照存储与规则缺口归集器（P2 可追责层）。

设计目标：
1. 默认无参调用：完全基于 MySQL 关系数据库持久化保存每个 thread_id 的完整会话快照，彻底切断本地文件依赖；
2. 支持单测显式传入 db_path 临时文件隔离运行；
3. 解决法律责任追溯问题：记录每次 AI 生成与执业律师审核（含律师姓名、执业证号、角色等级、审核决定、
   修改前后 Unified Diff），并采用 SHA-256 前后哈希链（Tamper-Evident Hash Chain）防篡改；
4. 解决规则迭代闭环问题：自动将所有 PARTIAL / MISS / CONFLICT 判定归集至 rule_gaps 表，
   形成「线上暴露缺口 → 归集清单 → 补充元数据/规则」的数据飞轮。
"""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Dict, List, Optional, Tuple

from app.mysql_store import mysql_store

logger = logging.getLogger(__name__)


def compute_answer_diff(draft: str, final: str) -> str:
    """计算 AI 初稿与律师改稿/终稿之间的 Unified Diff。无差异则返回空字符串。"""
    a = (draft or "").strip()
    b = (final or "").strip()
    if a == b:
        return ""
    lines = list(
        difflib.unified_diff(
            a.splitlines(),
            b.splitlines(),
            fromfile="ai_draft",
            tofile="lawyer_final",
            lineterm="",
        )
    )
    return "\n".join(lines)


class AuditStore:
    """基于关系数据库（MySQL）的持久化审计账本与会话快照管理器。"""

    def __init__(self, db_path: Optional[str] = None):
        self._lock = RLock()
        self.db_path = db_path
        self._mem_conn: Optional[sqlite3.Connection] = None
        if self.db_path:
            if self.db_path == ":memory:":
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            else:
                parent = os.path.dirname(os.path.abspath(self.db_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
            self._init_custom_db()
        else:
            self._init_db()
        self._init_chain_boundary()

    def _init_db(self) -> None:
        mysql_store.init_schema()

    def _init_custom_db(self) -> None:
        conn = self._get_custom_conn()
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS session_snapshots (
                thread_id TEXT PRIMARY KEY,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                query TEXT,
                act_date TEXT,
                region TEXT,
                confidence TEXT,
                review_level TEXT,
                state_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                reviewer_name TEXT,
                license_no TEXT,
                reviewer_role TEXT,
                decision TEXT,
                comments TEXT,
                confidence TEXT,
                review_level TEXT,
                citations_json TEXT,
                draft_answer TEXT,
                final_answer TEXT,
                answer_diff TEXT,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS rule_gaps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                mode TEXT,
                confidence TEXT,
                review_level TEXT,
                reason TEXT,
                verify_actions_json TEXT,
                query TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS rule_proposals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                proposal_type TEXT NOT NULL,
                proposal_key TEXT,
                proposal_data_json TEXT NOT NULL,
                status TEXT DEFAULT 'PENDING',
                reviewer_name TEXT,
                review_notes TEXT,
                adopted_at TEXT,
                query TEXT
            )
            """
        )
        conn.commit()
        if self._mem_conn is None:
            conn.close()

    def _get_custom_conn(self) -> sqlite3.Connection:
        if self._mem_conn is not None:
            return self._mem_conn
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _execute(self, sql: str, params: tuple = ()) -> int:
        if self.db_path:
            with self._lock:
                conn = self._get_custom_conn()
                cur = conn.cursor()
                cur.execute(sql, params)
                last_id = cur.lastrowid
                conn.commit()
                if self._mem_conn is None:
                    conn.close()
                return last_id or cur.rowcount
        else:
            return mysql_store.execute(sql, params)

    def _query(self, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
        if self.db_path:
            with self._lock:
                conn = self._get_custom_conn()
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute(sql, params)
                rows = [dict(r) for r in cur.fetchall()]
                if self._mem_conn is None:
                    conn.close()
                return rows
        else:
            return mysql_store.query(sql, params)

    def _query_one(self, sql: str, params: tuple = ()) -> Optional[Dict[str, Any]]:
        rows = self._query(sql, params)
        return rows[0] if rows else None

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _calc_hash(
        prev_hash: str,
        thread_id: str,
        timestamp: str,
        event_type: str,
        reviewer_name: str,
        license_no: str,
        decision: str,
        final_answer: str,
    ) -> str:
        raw = "|".join(
            [
                prev_hash or "GENESIS",
                thread_id or "",
                timestamp or "",
                event_type or "",
                reviewer_name or "",
                license_no or "",
                decision or "",
                final_answer or "",
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def save_snapshot(
        self,
        thread_id: str,
        status: str,
        state_data: Dict[str, Any],
    ) -> None:
        """保存或更新会话状态快照。"""
        now = self._now_iso()
        plan = state_data.get("rule_plan") or {}
        payload_str = json.dumps(state_data, ensure_ascii=False, default=str)

        try:
            sql = """
                REPLACE INTO session_snapshots
                    (thread_id, updated_at, status, query, act_date, region, confidence, review_level, state_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            self._execute(
                sql,
                (
                    thread_id,
                    now,
                    status,
                    state_data.get("query", ""),
                    state_data.get("act_date", ""),
                    state_data.get("region", ""),
                    state_data.get("answer_confidence") or plan.get("confidence", ""),
                    plan.get("review", ""),
                    payload_str,
                ),
            )
        except Exception as e:
            logger.error(f"[AuditStore] save_snapshot 失败: {e}")

    def get_snapshot(self, thread_id: str) -> Optional[Dict[str, Any]]:
        """按 thread_id 读取持久化的会话快照。"""
        try:
            row = self._query_one(
                "SELECT updated_at, status, state_json FROM session_snapshots WHERE thread_id = ?",
                (thread_id,),
            )
            if row and row.get("state_json"):
                return {
                    "thread_id": thread_id,
                    "updated_at": row["updated_at"],
                    "status": row["status"],
                    "state": json.loads(row["state_json"]),
                }
        except Exception as e:
            logger.error(f"[AuditStore] get_snapshot 失败: {e}")
        return None

    def delete_snapshot(self, thread_id: str) -> bool:
        """按 thread_id 删除会话快照及关联审计记录。"""
        return self.delete_snapshots([thread_id]) > 0

    def delete_snapshots(self, thread_ids: List[str]) -> int:
        """批量删除会话快照及关联审计日志。"""
        clean_ids = [str(t).strip() for t in thread_ids if t and str(t).strip()]
        if not clean_ids:
            return 0
        with self._chain_transaction() as cur:
            # Keep each IN list below SQLite's parameter limit, within one transaction.
            deleted = 0
            for offset in range(0, len(clean_ids), 500):
                batch = clean_ids[offset:offset + 500]
                placeholders = ",".join([self._param] * len(batch))
                condition = f"thread_id IN ({placeholders})"
                cur.execute(f"DELETE FROM audit_legacy_links WHERE audit_id IN "
                            f"(SELECT id FROM audit_logs WHERE {condition})", batch)
                for table in ("audit_logs", "rule_gaps", "session_snapshots"):
                    cur.execute(f"DELETE FROM {table} WHERE {condition}", batch)
                deleted += cur.rowcount  # session_snapshots removed
            return deleted

    def record_audit_event(
        self,
        thread_id: str,
        event_type: str,
        decision: str = "",
        reviewer_name: str = "",
        license_no: str = "",
        reviewer_role: str = "",
        comments: str = "",
        confidence: str = "",
        review_level: str = "",
        citations: Optional[List[Dict]] = None,
        draft_answer: str = "",
        final_answer: str = "",
    ) -> Dict[str, Any]:
        """追加一条防篡改哈希链审计记录，并返回该记录摘要（含 entry_hash 与 answer_diff）。"""
        now = self._now_iso()
        diff_text = compute_answer_diff(draft_answer, final_answer)
        cites_str = json.dumps(
            [
                f"《{c.get('law_name', '')}》{c.get('article', '')}{c.get('paragraph', '')}"
                for c in (citations or [])
            ],
            ensure_ascii=False,
        )

        with self._chain_transaction() as cur:
            thread_column = "BINARY thread_id" if self._param == "%s" else "thread_id"
            cur.execute(f"SELECT entry_hash FROM audit_logs WHERE {thread_column}={self._param} "
                        "ORDER BY id DESC LIMIT 1", (thread_id,))
            last = cur.fetchone()
            prev_hash = last["entry_hash"] if last else "GENESIS"
            record = dict(thread_id=thread_id, timestamp=now, event_type=event_type,
                          reviewer_name=reviewer_name, license_no=license_no, reviewer_role=reviewer_role,
                          decision=decision, comments=comments, confidence=confidence,
                          review_level=review_level, citations_json=cites_str, draft_answer=draft_answer,
                          final_answer=final_answer, answer_diff=diff_text, prev_hash=prev_hash)
            entry_hash = self._thread_hash(record)
            record["entry_hash"] = entry_hash
            columns = ", ".join(record)
            placeholders = ", ".join([self._param] * len(record))
            cur.execute(f"INSERT INTO audit_logs ({columns}) VALUES ({placeholders})", tuple(record.values()))
            row_id = cur.lastrowid

        return {
            "audit_id": row_id,
            "thread_id": thread_id,
            "timestamp": now,
            "event_type": event_type,
            "decision": decision,
            "reviewer_name": reviewer_name,
            "license_no": license_no,
            "reviewer_role": reviewer_role,
            "answer_diff": diff_text,
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
        }

    def record_rule_gap(
        self,
        thread_id: str,
        plan: Dict[str, Any],
        query: str = "",
    ) -> None:
        """当规则引擎处于非确定性命中（mode != deterministic）时，自动归集至规则缺口表。"""
        mode = (plan or {}).get("mode", "deterministic")
        if mode == "deterministic":
            return
        now = self._now_iso()

        try:
            self._execute(
                """
                INSERT INTO rule_gaps (thread_id, timestamp, mode, confidence, review_level, reason, verify_actions_json, query)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id, now, mode, plan.get("confidence", ""),
                    plan.get("review", ""), plan.get("reason", ""),
                    json.dumps(plan.get("verify_actions", []), ensure_ascii=False),
                    query,
                ),
            )
        except Exception as e:
            logger.error(f"[AuditStore] record_rule_gap 写入失败: {e}")

    def list_audit_logs(self, thread_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """查询审计日志列表。"""
        if thread_id:
            rows = self._query(
                """
                SELECT id, thread_id, timestamp, event_type, reviewer_name, license_no, reviewer_role,
                       decision, comments, confidence, review_level, citations_json, answer_diff, prev_hash, entry_hash
                FROM audit_logs WHERE thread_id = ? ORDER BY id ASC LIMIT ?
                """,
                (thread_id, limit),
            )
        else:
            rows = self._query(
                """
                SELECT id, thread_id, timestamp, event_type, reviewer_name, license_no, reviewer_role,
                       decision, comments, confidence, review_level, citations_json, answer_diff, prev_hash, entry_hash
                FROM audit_logs ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            )

        out = []
        for r in rows:
            item = dict(r)
            try:
                item["citations"] = json.loads(item.pop("citations_json", None) or "[]")
            except Exception:
                item["citations"] = []
            out.append(item)
        return out

    def list_rule_gaps(self, limit: int = 50) -> List[Dict[str, Any]]:
        """查询归集的规则缺口清单（供法务与规则工程师迭代规则库）。"""
        rows = self._query(
            """
            SELECT id, thread_id, timestamp, mode, confidence, review_level, reason, verify_actions_json, query
            FROM rule_gaps ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        )
        out = []
        for r in rows:
            verify_act = []
            try:
                verify_act = json.loads(r.get("verify_actions_json") or "[]")
            except Exception:
                pass
            out.append(
                {
                    "id": r["id"],
                    "thread_id": r["thread_id"],
                    "timestamp": r["timestamp"],
                    "mode": r.get("mode"),
                    "confidence": r.get("confidence"),
                    "review_level": r.get("review_level"),
                    "reason": r.get("reason"),
                    "verify_actions": verify_act,
                    "query": r.get("query"),
                }
            )
        return out

    def record_rule_proposal(
        self,
        thread_id: str,
        proposal_type: str,
        proposal_key: str,
        proposal_data: Dict[str, Any],
        query: str = "",
    ) -> int:
        """记录大模型推导的规则提案（用于知识飞轮一键采纳）。
        如果已有同 thread_id, 同 proposal_type, 同 proposal_key 处于 PENDING 状态，则避免重复记录。
        """
        existing = self._query_one(
            """
            SELECT id FROM rule_proposals
            WHERE thread_id = ? AND proposal_type = ? AND proposal_key = ? AND status = 'PENDING'
            """,
            (thread_id, proposal_type, proposal_key),
        )
        if existing and existing.get("id"):
            return int(existing["id"])

        now = self._now_iso()
        self._execute(
            """
            INSERT INTO rule_proposals
                (thread_id, timestamp, proposal_type, proposal_key, proposal_data_json, status, query)
            VALUES (?, ?, ?, ?, ?, 'PENDING', ?)
            """,
            (
                thread_id,
                now,
                proposal_type,
                proposal_key,
                json.dumps(proposal_data, ensure_ascii=False),
                query,
            ),
        )
        max_row = self._query_one("SELECT MAX(id) as id FROM rule_proposals")
        return int(max_row["id"]) if max_row and max_row.get("id") else 0

    def list_rule_proposals(self, status: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """查询待审或已处理的规则提案列表。"""
        if status:
            rows = self._query(
                """
                SELECT id, thread_id, timestamp, proposal_type, proposal_key, proposal_data_json, status, reviewer_name, review_notes, adopted_at, query
                FROM rule_proposals WHERE status = ? ORDER BY id DESC LIMIT ?
                """,
                (status, limit),
            )
        else:
            rows = self._query(
                """
                SELECT id, thread_id, timestamp, proposal_type, proposal_key, proposal_data_json, status, reviewer_name, review_notes, adopted_at, query
                FROM rule_proposals ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            )
        out = []
        for r in rows:
            data = {}
            try:
                data = json.loads(r.get("proposal_data_json") or "{}")
            except Exception:
                pass
            out.append(
                {
                    "id": r["id"],
                    "thread_id": r["thread_id"],
                    "timestamp": r["timestamp"],
                    "proposal_type": r["proposal_type"],
                    "proposal_key": r.get("proposal_key"),
                    "proposal_data": data,
                    "status": r["status"],
                    "reviewer_name": r.get("reviewer_name"),
                    "review_notes": r.get("review_notes"),
                    "adopted_at": r.get("adopted_at"),
                    "query": r.get("query"),
                }
            )
        return out

    def adopt_rule_proposal(
        self,
        proposal_id: int,
        reviewer_name: str = "执业律师/规则专家",
        review_notes: str = "",
    ) -> Tuple[bool, str]:
        """知识飞轮一键采纳：将提案自动合并写入 MySQL 业务规则表并标记状态为 ADOPTED。"""
        row = self._query_one(
            """
            SELECT id, proposal_type, proposal_key, proposal_data_json, status
            FROM rule_proposals WHERE id = ?
            """,
            (proposal_id,),
        )
        if not row:
            return False, f"未找到 ID 为 {proposal_id} 的提案"

        if row.get("status") == "ADOPTED":
            return True, "该提案已采纳，无需重复操作"

        try:
            p_data = json.loads(row.get("proposal_data_json") or "{}")
        except Exception as e:
            return False, f"解析提案数据失败: {e}"

        try:
            from app.knowledge import knowledge_center
            from app.nodes import _BRACKET_CITE_RE

            p_type = row.get("proposal_type")
            p_key = row.get("proposal_key")
            cfg = knowledge_center.get_all()
            if p_type == "case_type_rules":
                rules = cfg.setdefault("case_type_rules", {})
                target_key = p_key or p_data.get("name") or "未命名案由"
                rules[target_key] = p_data
                knowledge_center.save(cfg)
            elif p_type == "suggested_citations":
                cits = p_data if isinstance(p_data, list) else p_data.get("citations", [])
                meta_list = cfg.setdefault("allowed_procedural_meta_citations", [])
                for cit in cits:
                    m = _BRACKET_CITE_RE.search(str(cit))
                    if m:
                        pair = [m.group(1).strip(), m.group(2).strip()]
                        if pair not in meta_list:
                            meta_list.append(pair)
                knowledge_center.save(cfg)
            elif p_type == "synonym":
                syn_map = cfg.setdefault("legal_synonym_map", {})
                syn_map[p_key] = p_data.get("formal", "")
                knowledge_center.save(cfg)
            elif p_type == "cross_reference_graph":
                from app.graph_builder import apply_cross_references_to_config
                refs_list = p_data if isinstance(p_data, list) else [p_data]
                apply_cross_references_to_config(refs_list)
            elif p_type == "article_succession":
                succ_list = cfg.setdefault("article_succession_list", [])
                items = p_data if isinstance(p_data, list) else [p_data]
                for it in items:
                    entry = {
                        "old_law": it.get("old_law", ""),
                        "old_article": it.get("old_article", ""),
                        "new_law": it.get("new_law", ""),
                        "new_article": it.get("new_article", ""),
                        "switch_date": it.get("switch_date", ""),
                        "diff_note": it.get("diff_note", "新旧法条承继"),
                    }
                    if not any(
                        s.get("old_law") == entry["old_law"]
                        and s.get("old_article") == entry["old_article"]
                        and s.get("new_law") == entry["new_law"]
                        and s.get("new_article") == entry["new_article"]
                        for s in succ_list
                    ):
                        succ_list.append(entry)
                knowledge_center.update_section("article_succession_list", succ_list)
            else:
                knowledge_center.save(cfg)
        except Exception as e:
            return False, f"规则合入配置失败: {e}"

        now = self._now_iso()
        self._execute(
            """
            UPDATE rule_proposals
            SET status = 'ADOPTED', reviewer_name = ?, review_notes = ?, adopted_at = ?
            WHERE id = ?
            """,
            (reviewer_name, review_notes, now, proposal_id),
        )
        return True, f"提案 #{proposal_id} 已成功采纳并持久化"

    def reject_rule_proposal(
        self,
        proposal_id: int,
        reviewer_name: str = "",
        review_notes: str = "",
    ) -> Tuple[bool, str]:
        """驳回提案并标记为 REJECTED。"""
        now = self._now_iso()
        self._execute(
            """
            UPDATE rule_proposals
            SET status = 'REJECTED', reviewer_name = ?, review_notes = ?, adopted_at = ?
            WHERE id = ?
            """,
            (reviewer_name, review_notes, now, proposal_id),
        )
        return True, f"提案 #{proposal_id} 已驳回"

    @property
    def _param(self):
        return "%s" if not self.db_path and mysql_store.is_mysql else "?"

    @contextmanager
    def _chain_transaction(self, *, initialize=False):
        """Serialize migration, appends and deletes across processes on the same database."""
        with self._lock:
            conn = self._get_custom_conn() if self.db_path else mysql_store.get_connection()
            sqlite = isinstance(conn, sqlite3.Connection)
            if sqlite:
                conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            try:
                if initialize:
                    cur.execute("CREATE TABLE IF NOT EXISTS audit_chain_boundary "
                                "(id INTEGER PRIMARY KEY, legacy_last_id BIGINT NOT NULL, "
                                "legacy_count BIGINT NOT NULL, legacy_failed_at BIGINT NOT NULL)")
                    cur.execute("CREATE TABLE IF NOT EXISTS audit_legacy_links "
                                "(audit_id BIGINT PRIMARY KEY, link_hash VARCHAR(64) NOT NULL)")
                if sqlite:
                    cur.execute("BEGIN IMMEDIATE")
                else:
                    conn.begin()
                if initialize:
                    insert = "INSERT OR IGNORE" if sqlite else "INSERT IGNORE"
                    cur.execute(f"{insert} INTO audit_chain_boundary "
                                "(id, legacy_last_id, legacy_count, legacy_failed_at) VALUES (1,-1,0,0)")
                cur.execute("SELECT legacy_last_id FROM audit_chain_boundary WHERE id=1"
                            + ("" if sqlite else " FOR UPDATE"))
                boundary = cur.fetchone()
                if boundary is None:
                    raise RuntimeError("审计链迁移边界缺失")
                yield cur
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cur.close()
                if conn is not self._mem_conn:
                    conn.close()

    @staticmethod
    def _thread_hash(row):
        fields = {key: row[key] for key in (
            "prev_hash", "thread_id", "timestamp", "event_type", "reviewer_name", "license_no",
            "reviewer_role", "decision", "comments", "confidence", "review_level", "citations_json",
            "draft_answer", "final_answer", "answer_diff",
        )}
        payload = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _legacy_hash(self, row):
        return self._calc_hash(*(row[k] for k in (
            "prev_hash", "thread_id", "timestamp", "event_type", "reviewer_name",
            "license_no", "decision", "final_answer"
        )))

    @classmethod
    def _legacy_link(cls, previous, row):
        snapshot = cls._thread_hash(row)
        return hashlib.sha256(f"{previous}|{snapshot}".encode("utf-8")).hexdigest()

    def _init_chain_boundary(self):
        # Keep original global hashes intact. Each retained legacy entry also gets
        # a commitment to its own thread predecessor as observed at migration.
        with self._chain_transaction(initialize=True) as cur:
            cur.execute("SELECT legacy_last_id FROM audit_chain_boundary WHERE id=1")
            if cur.fetchone()["legacy_last_id"] >= 0:
                return
            cur.execute("SELECT * FROM audit_logs ORDER BY id")
            rows = cur.fetchall()
            previous = "GENESIS"
            heads = {}
            failed_at = 0
            for row in rows:
                tid = row["thread_id"]
                if not failed_at and (row["prev_hash"] != previous or self._legacy_hash(row) != row["entry_hash"]):
                    failed_at = row["id"]
                previous = row["entry_hash"]
                link = self._legacy_link(heads.get(tid, "GENESIS"), row)
                cur.execute(f"INSERT INTO audit_legacy_links (audit_id, link_hash) "
                            f"VALUES ({self._param}, {self._param})", (row["id"], link))
                heads[tid] = previous
            last = rows[-1]["id"] if rows else 0
            cur.execute(f"UPDATE audit_chain_boundary SET legacy_last_id={self._param}, "
                        f"legacy_count={self._param}, legacy_failed_at={self._param} WHERE id=1",
                        (last, len(rows), failed_at))

    def verify_hash_chain(self) -> Tuple[bool, int, str]:
        report = self.chain_report()
        message = " ".join(filter(None, (report["verification_message"], report["legacy_summary"])))
        return report["chain_valid"], report["total_records"], message

    def chain_report(self):
        boundary = self._query_one("SELECT * FROM audit_chain_boundary WHERE id=1")
        if not boundary or boundary["legacy_last_id"] < 0:
            raise RuntimeError("缺少已完成的审计链迁移记录")
        rows = self._query("SELECT a.*, l.link_hash FROM audit_logs a LEFT JOIN audit_legacy_links l "
                           "ON l.audit_id=a.id ORDER BY a.id")
        heads = {}
        failures = {}
        passed = 0
        for row in rows:
            tid = row["thread_id"]
            if tid in failures:
                continue
            prev = heads.get(tid, "GENESIS")
            if row["id"] <= boundary["legacy_last_id"]:
                linked = row["link_hash"] == self._legacy_link(prev, row)
                computed = self._legacy_hash(row)
            else:
                linked = row["prev_hash"] == prev
                computed = self._thread_hash(row)
            if not linked or computed != row["entry_hash"]:
                reason = "前序链接校验失败" if not linked else "记录内容校验失败"
                failures[tid] = f"流水 {tid} 的记录 #{row['id']} {reason}"
                continue
            passed += 1
            heads[tid] = row["entry_hash"]

        message = f"现存 {len(rows)} 条，校验通过 {passed} 条"
        if failures:
            skipped = len(rows) - passed - len(failures)
            message += f"，失败 {len(failures)} 条，同流水后续跳过 {skipped} 条。" + "。".join(failures.values())
        elif not rows:
            message += "，暂无可校验记录"
        history = ""
        if boundary["legacy_count"]:
            failed_at = boundary["legacy_failed_at"]
            result = f"旧链未通过，首个异常为 #{failed_at}。" if failed_at else "旧链通过。"
            history = f"独立验链起点：迁移时共 {boundary['legacy_count']} 条，截至 #{boundary['legacy_last_id']}。{result}"
        return {"chain_valid": not failures and not boundary["legacy_failed_at"],
                "thread_chains_valid": not failures, "total_records": len(rows), "passed_records": passed,
                "verified_at": self._now_iso(), "verification_message": message,
                "legacy_summary": history, "legacy_failed_at": boundary["legacy_failed_at"] or None}


# 默认全局持久化审计实例
audit_store = AuditStore()
