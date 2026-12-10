"""SQLite operations for employee records and support-ticket workflows."""

import csv
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from config import DATABASE_PATH

ADMIN_STATUSES = ("Open", "In Progress", "Pending", "Escalated", "Resolved", "Closed")
USER_VISIBLE_STATUSES = (*ADMIN_STATUSES, "Closure Requested")


def get_connection():
    """Open a SQLite connection with row access and foreign-key checks enabled."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def import_employees_from_csv(csv_path=None):
    """Import employee records and mark the last five CSV entries as admins.

    The employee table is refreshed from the CSV while historical ticket owners
    are retained as inactive records.
    """
    csv_path = Path(csv_path) if csv_path else Path(__file__).resolve().parents[1] / "employees.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Employee CSV file not found: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"employee_id", "name", "department", "email_id"}
    if not rows or not required.issubset(rows[0].keys()):
        raise ValueError("Employee CSV must contain employee_id, name, department and email_id columns.")
    if len(rows) < 5:
        raise ValueError("Employee CSV must contain at least five employees for the admin group.")
    admin_ids = {row["employee_id"].strip().upper() for row in rows[-5:]}
    imported_ids = set()
    with get_connection() as conn:
        for row in rows:
            employee_id = row["employee_id"].strip().upper()
            name = row["name"].strip()
            department = row["department"].strip()
            email = row["email_id"].strip()
            if not all((employee_id, name, department, email)):
                raise ValueError(f"Employee CSV contains an incomplete record: {row}")
            if employee_id in imported_ids:
                raise ValueError(f"Duplicate employee_id in CSV: {employee_id}")
            imported_ids.add(employee_id)
            role = "it_admin" if employee_id in admin_ids else "employee"
            conn.execute("""INSERT INTO employees
                (employee_id, full_name, department, email, role, is_active)
                VALUES (?, ?, ?, ?, ?, 1)
                ON CONFLICT(employee_id) DO UPDATE SET
                    full_name=excluded.full_name,
                    department=excluded.department,
                    email=excluded.email,
                    role=excluded.role,
                    is_active=1""",
                (employee_id, name, department, email, role))
        # Keep historical ticket owners in the database, but do not offer them as active demo users.
        conn.execute("UPDATE employees SET is_active=0 WHERE employee_id NOT IN ({})".format(
            ",".join("?" for _ in imported_ids)), tuple(imported_ids))
    return len(rows), len(admin_ids)


def init_db(employee_csv_path=None):
    """Create or migrate the database, then refresh the employee directory."""
    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    with get_connection() as conn:
        conn.executescript(schema)
        employee_columns = {row[1] for row in conn.execute("PRAGMA table_info(employees)").fetchall()}
        if "role" not in employee_columns:
            conn.execute("ALTER TABLE employees ADD COLUMN role TEXT NOT NULL DEFAULT 'employee'")
        if "is_active" not in employee_columns:
            conn.execute("ALTER TABLE employees ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")
        ticket_columns = {row[1] for row in conn.execute("PRAGMA table_info(tickets)").fetchall()}
        migrations = {
            "escalated_at": "TEXT", "escalation_note": "TEXT",
            "updated_at": "TEXT", "updated_by": "TEXT", "resolution_notes": "TEXT",
            "closure_requested_at": "TEXT", "closure_requested_by": "TEXT",
        }
        for column, definition in migrations.items():
            if column not in ticket_columns:
                conn.execute(f"ALTER TABLE tickets ADD COLUMN {column} {definition}")
    import_employees_from_csv(employee_csv_path)


def get_employee(employee_id):
    """Return one active employee by ID, or `None` when no active record exists."""
    with get_connection() as conn:
        row = conn.execute("""SELECT employee_id, full_name, department, email, role, is_active
            FROM employees WHERE employee_id = ? AND is_active = 1""",
            ((employee_id or "").strip().upper(),)).fetchone()
        return dict(row) if row else None


def list_employees(active_only=True):
    """Return employees ordered by ID, optionally excluding inactive records."""
    sql = "SELECT employee_id, full_name, department, email, role, is_active FROM employees"
    if active_only:
        sql += " WHERE is_active = 1"
    sql += " ORDER BY employee_id"
    with get_connection() as conn:
        return [dict(row) for row in conn.execute(sql).fetchall()]


def find_tickets(employee_id, keyword="", status=""):
    """Find an employee's tickets, optionally filtering by status and text."""
    sql = """
        SELECT ticket_id, employee_id, category, description, priority, status,
               created_at, escalated_at, escalation_note, updated_at, updated_by,
               resolution_notes, closure_requested_at
        FROM tickets
        WHERE employee_id = ?
    """
    params = [(employee_id or "").strip().upper()]
    if keyword.strip():
        sql += " AND (LOWER(description) LIKE ? OR LOWER(category) LIKE ?)"
        term = f"%{keyword.strip().lower()}%"
        params.extend([term, term])
    if status.strip():
        sql += " AND LOWER(status) = LOWER(?)"
        params.append(status.strip())
    sql += " ORDER BY created_at DESC"
    with get_connection() as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def list_all_tickets():
    """Return all tickets with employee details, escalated tickets first."""
    sql = """SELECT t.ticket_id, t.employee_id, e.full_name AS employee_name,
        e.department, t.category, t.description, t.priority, t.status,
        t.created_at, t.escalated_at, t.updated_at, t.updated_by, t.resolution_notes,
        t.closure_requested_at, t.closure_requested_by
        FROM tickets t LEFT JOIN employees e ON e.employee_id=t.employee_id
        ORDER BY CASE WHEN t.status='Escalated' THEN 0 ELSE 1 END, t.created_at DESC"""
    with get_connection() as conn:
        return [dict(row) for row in conn.execute(sql).fetchall()]


def update_ticket_status(admin_employee_id, ticket_id, new_status, note=""):
    """Update a ticket as an admin and write the change to the audit history.

    Returns a result dictionary with `success` and either the updated status
    values or a user-readable error message.
    """
    admin_employee_id = (admin_employee_id or "").strip().upper()
    ticket_id = (ticket_id or "").strip().upper()
    new_status = (new_status or "").strip().title()
    if new_status not in ADMIN_STATUSES:
        return {
            "success": False,
            "message": f"Invalid status. Choose from: {', '.join(ADMIN_STATUSES)}.",
        }
    admin = get_employee(admin_employee_id)
    if not admin or admin["role"] != "it_admin":
        return {
            "success": False,
            "message": "Only an IT Admin can update ticket status.",
        }
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_connection() as conn:
        row = conn.execute("SELECT status, closure_requested_at FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
        if not row:
            return {"success": False, "message": f"Ticket {ticket_id} was not found."}
        old_status = row["status"]
        if old_status == "Closed":
            return {
                "success": False,
                "message": "Closed tickets are final and cannot be changed.",
            }
        if new_status == "Closed" and not row["closure_requested_at"]:
            return {
                "success": False,
                "message": "The employee must request ticket closure before an IT Admin can close it.",
            }
        if old_status == new_status and not note.strip():
            return {"success": False, "message": "The ticket already has this status."}
        conn.execute("""UPDATE tickets SET status=?, updated_at=?, updated_by=?,
            resolution_notes=CASE WHEN ? <> '' THEN ? ELSE resolution_notes END
            WHERE ticket_id=?""", (new_status, now, admin_employee_id, note.strip(), note.strip(), ticket_id))
        conn.execute("""INSERT INTO ticket_status_history
            (ticket_id, old_status, new_status, updated_by, note, changed_at)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (ticket_id, old_status, new_status, admin_employee_id, note.strip(), now))
    return {
        "success": True,
        "ticket_id": ticket_id,
        "old_status": old_status,
        "new_status": new_status,
        "updated_by": admin_employee_id,
        "updated_at": now,
    }


def request_ticket_closure(employee_id, ticket_id, note=""):
    """Record an employee's closure request for their resolved ticket.

    This changes the status to `Closure Requested`; an admin must close it later.
    """
    employee_id = (employee_id or "").strip().upper()
    ticket_id = (ticket_id or "").strip().upper()
    employee = get_employee(employee_id)
    if not employee or employee["role"] != "employee":
        return {
            "success": False,
            "message": "Only an employee can request closure of their ticket.",
        }
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_connection() as conn:
        row = conn.execute(
            "SELECT status, closure_requested_at FROM tickets WHERE ticket_id=? AND employee_id=?",
            (ticket_id, employee_id),
        ).fetchone()
        if not row:
            return {
                "success": False,
                "message": f"Ticket {ticket_id} was not found under your employee profile.",
            }
        if row["status"] == "Closed":
            return {
                "success": False,
                "message": f"Ticket {ticket_id} is already closed.",
            }
        if row["closure_requested_at"] or row["status"] == "Closure Requested":
            return {
                "success": False,
                "message": (
                    f"A closure request for ticket {ticket_id} is already pending "
                    "with the IT Admin team."
                ),
            }
        if row["status"] != "Resolved":
            return {
                "success": False,
                "message": (
                    f"Ticket {ticket_id} must be Resolved before you can request "
                    f"closure. Its current status is {row['status']}."
                ),
            }
        conn.execute(
            "UPDATE tickets SET status='Closure Requested', closure_requested_at=?, closure_requested_by=? WHERE ticket_id=?",
            (now, employee_id, ticket_id),
        )
        conn.execute("""INSERT INTO ticket_status_history
            (ticket_id, old_status, new_status, updated_by, note, changed_at)
            VALUES (?, 'Resolved', 'Closure Requested', ?, ?, ?)""",
            (ticket_id, employee_id, (note or "Employee requested ticket closure.").strip(), now),
        )
    return {
        "success": True,
        "ticket_id": ticket_id,
        "status": "Closure Requested",
        "message": (
            f"Your request to close ticket {ticket_id} has been sent to the IT Admin "
            "team. The ticket will be permanently closed after an IT Admin approves it."
        ),
    }


def get_ticket_status_history(ticket_id):
    """Return status changes for a ticket, newest first."""
    with get_connection() as conn:
        return [dict(row) for row in conn.execute("""SELECT h.*, e.full_name AS actor_name
            FROM ticket_status_history h LEFT JOIN employees e ON e.employee_id=h.updated_by
            WHERE h.ticket_id=? ORDER BY h.changed_at DESC""", (ticket_id.strip().upper(),)).fetchall()]


def insert_ticket(employee_id, category, description, priority):
    """Create a ticket for an active employee and return its generated details."""
    from uuid import uuid4
    employee = get_employee(employee_id)
    if not employee:
        raise ValueError("Employee profile is inactive or does not exist.")
    ticket_id = "INC" + str(int(datetime.now(timezone.utc).timestamp()))[-6:] + uuid4().hex[:2].upper()
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute("""INSERT INTO tickets
            (ticket_id, employee_id, category, description, priority, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'Open', ?)""",
            (ticket_id, employee_id.strip().upper(), category, description, priority, created_at))
    return {"ticket_id": ticket_id, "status": "Open", "created_at": created_at}


def _parse_timestamp(value):
    """Parse ISO timestamps and normalize them to UTC."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def request_ticket_escalation(employee_id, ticket_id, note=""):
    """Escalate an owned unresolved ticket after its four-hour waiting period.

    Returns a result code and message; early requests include the remaining wait.
    """
    from math import ceil
    employee_id = (employee_id or "").strip().upper()
    ticket_id = (ticket_id or "").strip().upper()
    now = datetime.now(timezone.utc)
    with get_connection() as conn:
        row = conn.execute(
            "SELECT ticket_id, employee_id, status, created_at, escalated_at FROM tickets WHERE ticket_id = ? AND employee_id = ?",
            (ticket_id, employee_id),
        ).fetchone()
        if not row:
            return {
                "success": False,
                "code": "not_found",
                "message": "I couldn't find that ticket under your employee profile.",
            }
        ticket = dict(row)
        if ticket.get("escalated_at") or ticket["status"].lower() == "escalated":
            return {
                "success": False,
                "code": "already_escalated",
                "message": f"Ticket {ticket_id} has already been escalated.",
            }
        if ticket["status"].lower() in {"resolved", "closed", "cancelled"}:
            return {
                "success": False,
                "code": "not_eligible",
                "message": f"Ticket {ticket_id} is {ticket['status']} and cannot be escalated.",
            }
        try:
            created = _parse_timestamp(ticket["created_at"])
        except (TypeError, ValueError):
            return {
                "success": False,
                "code": "invalid_created_at",
                "message": "The ticket creation timestamp is invalid. Please contact the service desk.",
            }
        elapsed_seconds = max(0.0, (now - created).total_seconds())
        required_seconds = 4 * 60 * 60
        if elapsed_seconds < required_seconds:
            remaining = required_seconds - elapsed_seconds
            total_minutes = ceil(remaining / 60)
            hours, minutes = divmod(total_minutes, 60)
            wait_text = (f"{hours} hour(s) and {minutes} minute(s)" if hours else f"{minutes} minute(s)")
            return {
                "success": False,
                "code": "too_early",
                "remaining_seconds": int(remaining),
                "message": (
                    f"Ticket {ticket_id} is not yet eligible for escalation. Please "
                    f"wait {wait_text}; escalation becomes available after 4 hours "
                    "from ticket creation."
                ),
            }
        escalated_at = now.isoformat(timespec="seconds")
        cursor = conn.execute(
            "UPDATE tickets SET status = 'Escalated', escalated_at = ?, escalation_note = ? "
            "WHERE ticket_id = ? AND employee_id = ? AND escalated_at IS NULL AND LOWER(status) NOT IN ('resolved','closed','cancelled')",
            (escalated_at, (note or "User requested escalation after 4-hour threshold.").strip(), ticket_id, employee_id),
        )
        if cursor.rowcount != 1:
            return {"success": False, "code": "already_escalated", "message": f"Ticket {ticket_id} was already escalated or is no longer eligible."}
        return {
            "success": True,
            "code": "escalated",
            "ticket_id": ticket_id,
            "status": "Escalated",
            "escalated_at": escalated_at,
            "message": f"Ticket {ticket_id} has been successfully escalated.",
        }
