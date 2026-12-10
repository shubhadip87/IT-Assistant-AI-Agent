import database.db as db
from tools.ticket_lookup import ticket_lookup, closure_label


def _lookup():
    return ticket_lookup.invoke({"employee_id": "EMP001", "keyword": ""})


def test_closed_ticket_is_not_reported_as_pending_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "t.db")
    db.init_db()
    with db.get_connection() as conn:
        conn.execute("""INSERT INTO tickets (ticket_id, employee_id, category, description, priority, status, created_at)
                        VALUES ('INCLOOKUP1','EMP001','Email','Mail could not be sent','Low','Open','2026-01-01T00:00:00+00:00')""")
    db.update_ticket_status("EMP030", "INCLOOKUP1", "Resolved", "Fixed")
    db.request_ticket_closure("EMP001", "INCLOOKUP1")
    assert "Closure request: Pending IT Admin approval" in _lookup()      # genuinely pending
    db.update_ticket_status("EMP030", "INCLOOKUP1", "Closed", "Approved")
    out = _lookup()
    assert "Status: Closed" in out and "Pending IT Admin approval" not in out
    assert "Closed by IT Admin" in out


def test_ticket_lookup_filters_by_status(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "t.db")
    db.init_db()
    with db.get_connection() as conn:
        conn.executemany(
            """INSERT INTO tickets
               (ticket_id, employee_id, category, description, priority, status, created_at)
               VALUES (?, 'EMP001', 'Network', ?, 'Low', ?, '2026-01-01T00:00:00+00:00')""",
            [
                ("INCOPEN1", "VPN will not connect", "Open"),
                ("INCRES1", "Email sync is fixed", "Resolved"),
            ],
        )

    out = ticket_lookup.invoke({"employee_id": "EMP001", "status": "open"})
    assert "INCOPEN1" in out
    assert "INCRES1" not in out


def test_ticket_lookup_treats_exact_status_keyword_as_status(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "t.db")
    db.init_db()
    with db.get_connection() as conn:
        conn.executemany(
            """INSERT INTO tickets
               (ticket_id, employee_id, category, description, priority, status, created_at)
               VALUES (?, 'EMP001', 'Network', ?, 'Low', ?, '2026-01-01T00:00:00+00:00')""",
            [
                ("INCOPEN2", "VPN will not connect", "Open"),
                ("INCRES2", "Email sync is fixed", "Resolved"),
            ],
        )

    out = ticket_lookup.invoke({"employee_id": "EMP001", "keyword": "open"})
    assert "INCOPEN2" in out
    assert "INCRES2" not in out


def test_ticket_lookup_rejects_unknown_status(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "t.db")
    db.init_db()
    out = ticket_lookup.invoke({"employee_id": "EMP001", "status": "active"})
    assert "Unsupported ticket status" in out


def test_closure_label_by_status():
    assert closure_label({"status": "Open", "closure_requested_at": None}) == "Not requested"
    assert closure_label({"status": "Closed", "closure_requested_at": "x"}).startswith("Closed")
    assert closure_label({"status": "Closure Requested", "closure_requested_at": "x"}) == "Pending IT Admin approval"
