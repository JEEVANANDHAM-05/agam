import sqlite3
import os


def sync_database_schema():
    """
    Adds missing columns to existing SQLite tables for backward compatibility.
    Runs at startup before SQLAlchemy's create_all().
    New columns default to safe values so existing rows are unaffected.
    """
    db_path = "agam.db"
    if not os.path.exists(db_path):
        return

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    def add_columns(table: str, columns: list[tuple[str, str]]):
        cursor.execute(f"PRAGMA table_info({table})")
        existing = {row[1] for row in cursor.fetchall()}
        for col_name, col_def in columns:
            if col_name not in existing:
                print(f"  [db_sync] Adding '{col_name}' to '{table}'...")
                try:
                    cursor.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
                except Exception as e:
                    print(f"  [db_sync] Warning: {e}")

    # ── properties ────────────────────────────────────────────────────────────
    add_columns("properties", [
        ("seller_id",         "INTEGER"),
        ("status",            "TEXT DEFAULT 'published'"),   # existing rows are already live
        ("moderation_status", "TEXT DEFAULT 'approved'"),
        ("moderation_reason", "TEXT DEFAULT ''"),
        ("report_count",      "INTEGER DEFAULT 0"),
        ("gallery",           "TEXT DEFAULT '[]'"),
        ("detections",        "TEXT DEFAULT '[]'"),
        ("raw_quality",       "TEXT DEFAULT '{}'"),
        ("sqft",              "TEXT"),
        ("ai_verified",       "INTEGER DEFAULT 0"),
        ("created_at",        "DATETIME DEFAULT CURRENT_TIMESTAMP"),
        ("updated_at",        "DATETIME DEFAULT CURRENT_TIMESTAMP"),
        ("processed_at",      "DATETIME"),
    ])

    # ── users ─────────────────────────────────────────────────────────────────
    add_columns("users", [
        ("status",     "TEXT DEFAULT 'active'"),
        ("created_at", "DATETIME DEFAULT CURRENT_TIMESTAMP"),
        ("updated_at", "DATETIME DEFAULT CURRENT_TIMESTAMP"),
    ])

    conn.commit()
    conn.close()
    print("[db_sync] Schema sync complete.")


if __name__ == "__main__":
    sync_database_schema()
