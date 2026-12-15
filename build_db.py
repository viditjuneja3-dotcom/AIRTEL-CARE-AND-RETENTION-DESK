
import os
import sqlite3
import csv
import pandas as pd


# ==========================================
# FILE PATHS
# ==========================================

DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ==========================================
# DATABASE CONNECTION
# ==========================================

def connect_db():
    """Create a database connection and enable foreign keys."""
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


# ==========================================
# CREATE DATABASE
# ==========================================

def create_database():

    # Remove old database to allow a fresh rebuild
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = connect_db()

    with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
        schema = file.read()

    con.executescript(schema)
    con.commit()

    con.close()

    print("Database created successfully.")


# ==========================================
# LOAD CSV DATA
# ==========================================

def load_data():

    con = connect_db()

    # --------------------------------------
    # 1. Load plans
    # --------------------------------------

    plans = pd.read_csv("data/plans.csv", dtype=str)

    plans.to_sql(
        "plans",
        con,
        if_exists="append",
        index=False
    )

    # --------------------------------------
    # 2. Load agents
    # --------------------------------------

    agents = pd.read_csv("data/agents.csv", dtype=str)

    agents.to_sql(
        "agents",
        con,
        if_exists="append",
        index=False
    )

    # --------------------------------------
    # 3. Load subscribers
    # --------------------------------------

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    # Convert autopay Yes/No into 1/0
    subscribers["autopay"] = (
        subscribers["autopay"]
        .map({"Yes": 1, "No": 0})
    )

    # Convert numeric and integer columns
    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for col in integer_columns:
        subscribers[col] = subscribers[col].astype(int)

    # Read the clean total_billed_inr value (calculate from tenure_months * monthly_charges_inr)
    # or load it if present, but since the schema expects total_billed_inr, let's pull it from raw or calculate it.
    # According to generate_data.py, total_billed_inr = tenure_months * monthly_charges_inr.
    subscribers["total_billed_inr"] = subscribers["tenure_months"].astype(float) * subscribers["monthly_charges_inr"].astype(float)

    # Only database columns are loaded.
    # Bookkeeping columns are excluded.

    subscriber_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned"
    ]

    subscribers = subscribers[subscriber_columns]

    subscribers.to_sql(
        "subscribers",
        con,
        if_exists="append",
        index=False
    )

    # --------------------------------------
    # 4. Load tickets
    # --------------------------------------

    tickets = pd.read_csv(
        "data/clean/tickets.csv",
        dtype=str,
        keep_default_na=False
    )

    ticket_columns = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text"
    ]

    tickets = tickets[ticket_columns]

    tickets.to_sql(
        "tickets",
        con,
        if_exists="append",
        index=False
    )

    # --------------------------------------
    # 5. Load monthly usage
    # --------------------------------------

    usage = pd.read_csv(
        "data/clean/monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    usage = usage[
        ["subscriber_id", "month", "data_gb"]
    ]

    usage.to_sql(
        "monthly_usage",
        con,
        if_exists="append",
        index=False
    )

    con.commit()
    con.close()

    print("All five tables loaded successfully.")


# ==========================================
# DATABASE ROW COUNTS
# ==========================================

def create_db_counts():

    con = connect_db()

    tables = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage"
    ]

    results = []

    for table in tables:

        count = con.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        results.append({
            "table": table,
            "rows": count
        })

    con.close()

    pd.DataFrame(results).to_csv(
        "outputs/db_counts.csv",
        index=False
    )

    print("Database counts saved.")


# ==========================================
# CONSTRAINT TESTS
# ==========================================

def run_constraint_tests():

    con = connect_db()
    cursor = con.cursor()

    results = []

    # Get an existing subscriber
    existing = cursor.execute(
        "SELECT * FROM subscribers ORDER BY subscriber_id LIMIT 1"
    ).fetchone()

    subscriber_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "country"
    ]

    base = dict(zip(subscriber_columns, existing))

    def insert_subscriber(values):
        columns = list(values.keys())
        placeholders = ", ".join(["?"] * len(columns))
        column_names = ", ".join(columns)

        cursor.execute(
            f"INSERT INTO subscribers ({column_names}) "
            f"VALUES ({placeholders})",
            list(values.values())
        )

    def test_insert(test_name, values):

        cursor.execute("SAVEPOINT test_case")

        try:
            insert_subscriber(values)

            results.append({
                "test": test_name,
                "raised": False,
                "message": "No error"
            })

        except sqlite3.IntegrityError as error:

            results.append({
                "test": test_name,
                "raised": True,
                "message": str(error)
            })

        finally:
            cursor.execute("ROLLBACK TO test_case")
            cursor.execute("RELEASE test_case")

    # --------------------------------------
    # Test 1: Foreign key - unknown plan
    # --------------------------------------

    row = base.copy()
    row["subscriber_id"] = "TEST_FK"
    row["phone"] = "9999999901"
    row["plan_id"] = "P99"

    test_insert("fk_unknown_plan", row)

    # --------------------------------------
    # Test 2: Duplicate primary key
    # --------------------------------------

    row = base.copy()
    row["subscriber_id"] = "S0001"

    test_insert("pk_duplicate", row)

    # --------------------------------------
    # Test 3: Duplicate phone
    # --------------------------------------

    row = base.copy()
    row["subscriber_id"] = "TEST_PHONE"

    test_insert("unique_phone", row)

    # --------------------------------------
    # Test 4: NOT NULL name
    # --------------------------------------

    row = base.copy()
    row["subscriber_id"] = "TEST_NAME"
    row["phone"] = "9999999902"
    row["name"] = None

    test_insert("not_null_name", row)

    # --------------------------------------
    # Test 5: Unknown subscriber in ticket
    # --------------------------------------

    cursor.execute("SAVEPOINT test_case")

    try:

        agent_id = cursor.execute(
            "SELECT agent_id FROM agents LIMIT 1"
        ).fetchone()[0]

        cursor.execute("""
            INSERT INTO tickets (
                ticket_id,
                subscriber_id,
                created_at,
                category,
                channel,
                priority,
                city,
                agent_id,
                resolution_hours,
                text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            "TEST_TICKET",
            "S9999",
            "2026-10-31T10:00:00",
            "Billing",
            "App",
            "Low",
            "Delhi",
            agent_id,
            2.0,
            "Test ticket"
        ))

        results.append({
            "test": "fk_unknown_subscriber",
            "raised": False,
            "message": "No error"
        })

    except sqlite3.IntegrityError as error:

        results.append({
            "test": "fk_unknown_subscriber",
            "raised": True,
            "message": str(error)
        })

    finally:
        cursor.execute("ROLLBACK TO test_case")
        cursor.execute("RELEASE test_case")

    # --------------------------------------
    # Test 6: Default values
    # --------------------------------------

    cursor.execute("SAVEPOINT test_case")

    try:

        default_row = base.copy()

        default_row["subscriber_id"] = "TEST_DEFAULTS"
        default_row["phone"] = "9999999903"

        # Omit country and support_calls_30d
        default_row.pop("support_calls_30d")
        if "country" in default_row:
            default_row.pop("country")

        insert_subscriber(default_row)

        values = cursor.execute("""
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = 'TEST_DEFAULTS'
        """).fetchone()

        results.append({
            "test": "defaults",
            "raised": False,
            "message": (
                f"country={values[0]};"
                f"support_calls_30d={values[1]}"
            )
        })

    except sqlite3.IntegrityError as error:

        results.append({
            "test": "defaults",
            "raised": True,
            "message": str(error)
        })

    finally:
        cursor.execute("ROLLBACK TO test_case")
        cursor.execute("RELEASE test_case")

    con.commit()
    con.close()

    # Save constraint test results
    pd.DataFrame(results).to_csv(
        "outputs/constraint_tests.csv",
        index=False
    )

    print("Constraint tests completed.")


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    create_database()

    load_data()

    create_db_counts()

    run_constraint_tests()

    print("\nPart B database setup completed successfully.")


if __name__ == "__main__":
    main()
