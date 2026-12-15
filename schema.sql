import sqlite3
import pandas as pd
import os
from pathlib import Path

def setup_and_load_db():
    db_path = 'data/care.db'
    os.makedirs('data', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)

    # Connect to sqlite
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Enforce Foreign Keys
    cursor.execute("PRAGMA foreign_keys = ON;")

    # Drop tables if they exist to start fresh
    cursor.execute("DROP TABLE IF EXISTS monthly_usage;")
    cursor.execute("DROP TABLE IF EXISTS tickets;")
    cursor.execute("DROP TABLE IF EXISTS subscribers;")
    cursor.execute("DROP TABLE IF EXISTS agents;")
    cursor.execute("DROP TABLE IF EXISTS plans;")

    # 1. Create plans table
    cursor.execute("""
    CREATE TABLE plans (
        plan_id TEXT PRIMARY KEY,
        plan_name TEXT NOT NULL UNIQUE,
        line TEXT NOT NULL,
        monthly_price_inr INTEGER NOT NULL,
        data_cap_gb INTEGER NOT NULL
    );
    """)

    # 2. Create agents table
    cursor.execute("""
    CREATE TABLE agents (
        agent_id TEXT PRIMARY KEY,
        agent_name TEXT NOT NULL,
        city TEXT NOT NULL,
        hours_before REAL NOT NULL,
        hours_after REAL NOT NULL
    );
    """)

    # 3. Create subscribers table
    cursor.execute("""
    CREATE TABLE subscribers (
        subscriber_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        phone TEXT NOT NULL UNIQUE,
        city TEXT NOT NULL,
        plan_id TEXT NOT NULL,
        contract TEXT NOT NULL,
        tenure_months INTEGER NOT NULL,
        monthly_charges_inr REAL NOT NULL,
        support_calls_30d INTEGER NOT NULL DEFAULT 0,
        autopay INTEGER NOT NULL,
        signup_date TEXT,
        cancellation_reason TEXT,
        retention_offer_declined INTEGER NOT NULL,
        churned INTEGER NOT NULL,
        country TEXT NOT NULL DEFAULT 'India',
        FOREIGN KEY (plan_id) REFERENCES plans (plan_id)
    );
    """)

    # 4. Create tickets table
    cursor.execute("""
    CREATE TABLE tickets (
        ticket_id TEXT PRIMARY KEY,
        subscriber_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        category TEXT NOT NULL,
        channel TEXT NOT NULL,
        priority TEXT NOT NULL,
        city TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        resolution_hours REAL,
        text TEXT NOT NULL,
        FOREIGN KEY (subscriber_id) REFERENCES subscribers (subscriber_id),
        FOREIGN KEY (agent_id) REFERENCES agents (agent_id)
    );
    """)

    # 5. Create monthly_usage table
    cursor.execute("""
    CREATE TABLE monthly_usage (
        subscriber_id TEXT NOT NULL,
        month TEXT NOT NULL,
        data_gb REAL NOT NULL,
        PRIMARY KEY (subscriber_id, month),
        FOREIGN KEY (subscriber_id) REFERENCES subscribers (subscriber_id)
    );
    """)
    
    conn.commit()

    # Load datasets
    plans_df = pd.read_csv('data/plans.csv')
    agents_df = pd.read_csv('data/agents.csv')
    subs_df = pd.read_csv('data/clean/subscribers.csv')
    tickets_df = pd.read_csv('data/clean/tickets.csv')
    usage_df = pd.read_csv('data/clean/monthly_usage.csv')

    # Prepare plans data insertion
    plans_df.to_sql('plans', conn, if_exists='append', index=False)

    # Prepare agents data insertion
    agents_df.to_sql('agents', conn, if_exists='append', index=False)

    # Prepare subscribers data: exclude bookkeeping columns (*_imputed, *_invalid, *_mismatch)
    sub_cols_to_keep = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned"
    ]
    subs_db_df = subs_df[sub_cols_to_keep].copy()
    
    # Convert autopay to 1 for Yes and 0 for No
    subs_db_df['autopay'] = subs_db_df['autopay'].map({'Yes': 1, 'No': 0})
    
    # Replace empty/NaN string values in optional columns with None/Null for SQL
    subs_db_df['signup_date'] = subs_db_df['signup_date'].replace('', None)
    subs_db_df['cancellation_reason'] = subs_db_df['cancellation_reason'].fillna('').replace('', None)
    
    subs_db_df.to_sql('subscribers', conn, if_exists='append', index=False)

    # Prepare tickets data: handle optional resolution_hours conversion
    tickets_db_df = tickets_df.copy()
    tickets_db_df['resolution_hours'] = pd.to_numeric(tickets_db_df['resolution_hours'], errors='coerce')
    tickets_db_df['resolution_hours'] = tickets_db_df['resolution_hours'].astype(object).where(tickets_db_df['resolution_hours'].notna(), None)
    tickets_db_df.to_sql('tickets', conn, if_exists='append', index=False)

    # Prepare monthly_usage data insertion
    usage_df.to_sql('monthly_usage', conn, if_exists='append', index=False)

    conn.commit()

    # Count records
    counts = []
    for table in ['plans', 'subscribers', 'agents', 'tickets', 'monthly_usage']:
        cursor.execute(f"SELECT COUNT(*) FROM {table};")
        row_count = cursor.fetchone()[0]
        counts.append({"table": table, "rows": row_count})

    conn.close()

    # Write outputs/db_counts.csv
    counts_df = pd.DataFrame(counts)
    counts_df.to_csv('outputs/db_counts.csv', index=False)
    print("Database populations successfully complete! Counts saved:")
    print(counts_df)

setup_and_load_db()
