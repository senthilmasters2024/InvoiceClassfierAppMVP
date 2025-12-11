"""
SQLite Database Viewer for Invoice Classifier
This script helps you view and explore the embeddings database.
"""
import sqlite3
import pandas as pd
from pathlib import Path

# Database location
BASE_DIR = Path(__file__).resolve().parent
SQLITE_PATH = BASE_DIR / "results" / "embeddings_store.db"

def print_separator(title=""):
    print("\n" + "="*80)
    if title:
        print(f" {title}")
        print("="*80)

def get_table_info(cursor, table_name):
    """Get column information for a table"""
    cursor.execute(f"PRAGMA table_info({table_name})")
    return cursor.fetchall()

def get_row_count(cursor, table_name):
    """Get total row count for a table"""
    cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
    return cursor.fetchone()[0]

def view_database():
    print_separator("📊 INVOICE CLASSIFIER - SQLITE DATABASE VIEWER")
    print(f"\n📁 Database Location: {SQLITE_PATH}")
    print(f"   Exists: {'✅ Yes' if SQLITE_PATH.exists() else '❌ No'}")

    if not SQLITE_PATH.exists():
        print("\n⚠️  Database file not found! Please train a model first.")
        return

    # Connect to database
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()

    # Get all tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]

    print_separator("📋 AVAILABLE TABLES")
    for i, table in enumerate(tables, 1):
        row_count = get_row_count(cursor, table)
        print(f"{i}. {table:30s} ({row_count} rows)")

    # Show details for each table
    for table in tables:
        print_separator(f"TABLE: {table}")

        # Show schema
        print("\n🏗️  Schema:")
        columns = get_table_info(cursor, table)
        for col in columns:
            col_id, name, dtype, notnull, default, pk = col
            pk_str = " [PRIMARY KEY]" if pk else ""
            notnull_str = " NOT NULL" if notnull else ""
            print(f"   - {name:20s} {dtype:15s}{notnull_str}{pk_str}")

        # Show row count and sample data
        row_count = get_row_count(cursor, table)
        print(f"\n📊 Total Rows: {row_count}")

        if row_count > 0:
            # Get sample data (excluding embedding column for readability)
            columns_list = [col[1] for col in columns]

            # Exclude 'embedding' column if it exists (too long to display)
            display_columns = [col for col in columns_list if col != 'embedding']
            columns_str = ", ".join(display_columns)

            print(f"\n📝 Sample Data (first 5 rows):")
            cursor.execute(f"SELECT {columns_str} FROM {table} LIMIT 5")
            rows = cursor.fetchall()

            # Create DataFrame for nice display
            df = pd.DataFrame(rows, columns=display_columns)
            print(df.to_string(index=False))

            # Show label distribution if label column exists
            if 'label' in columns_list:
                print(f"\n📈 Label Distribution:")
                cursor.execute(f"SELECT label, COUNT(*) as count FROM {table} GROUP BY label")
                label_counts = cursor.fetchall()
                for label, count in label_counts:
                    label_str = str(label) if label is not None else "None"
                    print(f"   - {label_str:15s}: {count:4d} documents")

    conn.close()

    print_separator("✅ DATABASE INSPECTION COMPLETE")
    print("\n💡 How to explore further:")
    print("   1. Run this script: python view_database.py")
    print("   2. Use DB Browser for SQLite (free GUI): https://sqlitebrowser.org/")
    print("   3. Use Python sqlite3 module in your own scripts")
    print("   4. Use VSCode extension: SQLite Viewer")
    print("\n📦 Sample queries you can run:")
    print("   conn = sqlite3.connect(r'D:\\InvoiceClassfierAppMVP\\results\\embeddings_store.db')")
    print("   df = pd.read_sql_query('SELECT * FROM ff_embeddings WHERE label=\"First\"', conn)")
    print()

if __name__ == "__main__":
    view_database()
