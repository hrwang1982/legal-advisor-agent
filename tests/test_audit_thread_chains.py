"""Per-thread chain isolation, migration evidence and atomic deletion."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.audit import AuditStore


def test_thread_isolation_and_tampering(tmp_path):
    store = AuditStore(str(tmp_path / "audit.db"))
    for tid in ("a", "b", "c"):
        store.save_snapshot(tid, "needs_review", {})
    for _ in range(2):
        for tid in ("a", "b", "c"):
            store.record_audit_event(tid, "review", comments="approved")
    assert store.delete_snapshot("a")
    assert store.chain_report()["passed_records"] == 4
    store._execute("UPDATE audit_logs SET comments='changed' WHERE id=2")
    report = store.chain_report()
    assert not report["chain_valid"]
    assert "流水 b 的记录 #2" in report["verification_message"]
    assert report["passed_records"] == 2
    assert store.delete_snapshots(["b", "c"]) == 2
    assert store.chain_report()["total_records"] == 0


def test_delete_rolls_back(tmp_path):
    store = AuditStore(str(tmp_path / "audit.db"))
    for tid in ("a", "b"):
        store.save_snapshot(tid, "done", {})
        store.record_audit_event(tid, "review")
    store._execute("CREATE TRIGGER refuse BEFORE DELETE ON session_snapshots "
                   "BEGIN SELECT RAISE(ABORT, 'test rollback'); END")
    with pytest.raises(sqlite3.IntegrityError):
        store.delete_snapshots(["a", "b"])
    assert all(store.get_snapshot(tid) for tid in ("a", "b"))
    assert store.chain_report()["passed_records"] == 2


def test_concurrent_appends_across_store_instances(tmp_path):
    path = str(tmp_path / "parallel.db")
    stores = [AuditStore(path) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda i: stores[i % 4].record_audit_event("one", "step")["audit_id"], range(16)))
    assert len(set(ids)) == 16
    assert stores[0].chain_report()["passed_records"] == 16


def test_legacy_break_survives_migration_and_deletion(tmp_path):
    path = str(tmp_path / "old.db")
    # Reproduce an old global ledger with one missing predecessor.
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE audit_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT, "
                   "timestamp TEXT, event_type TEXT, reviewer_name TEXT, license_no TEXT, reviewer_role TEXT, "
                   "decision TEXT, comments TEXT, confidence TEXT, review_level TEXT, citations_json TEXT, "
                   "draft_answer TEXT, final_answer TEXT, answer_diff TEXT, prev_hash TEXT, entry_hash TEXT)")
        for rid, tid, prev in [(30, "a", "GENESIS"), (64, "b", "missing")]:
            digest = AuditStore._calc_hash(prev, tid, "now", "q", "", "", "", "answer")
            db.execute("INSERT INTO audit_logs (id, thread_id, timestamp, event_type, final_answer, "
                       "prev_hash, entry_hash) VALUES (?,?, 'now','q','answer',?,?)", (rid, tid, prev, digest))
    store = AuditStore(path)
    report = store.chain_report()
    assert report["legacy_failed_at"] == 64 and report["passed_records"] == 2
    assert report["thread_chains_valid"] and not report["chain_valid"]
    assert store.list_audit_logs("b")[0]["prev_hash"] == "missing"
    store.record_audit_event("b", "review")
    store.save_snapshot("a", "done", {})
    store.delete_snapshot("a")
    report = AuditStore(path).chain_report()
    assert report["legacy_failed_at"] == 64 and report["passed_records"] == 2
