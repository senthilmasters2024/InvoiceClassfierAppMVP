"""
Check Database Setup - Verify all required tables exist
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager
from utils.config import Config


def check_database_setup():
    """Check if all required tables exist"""
    print("\n" + "="*70)
    print("DATABASE SETUP CHECK")
    print("="*70)

    db = DatabaseManager()

    try:
        db.connect()

        # Required tables
        required_tables = [
            'kbd_f_pages',
            'input_formats',
            'embedding_models',
            'page_embeddings_768',
            'page_embeddings_384',
            'page_vector_catalog'
        ]

        print("\n📋 Checking required tables...")

        all_exist = True
        for table in required_tables:
            exists = db.table_exists(table)
            status = "✅" if exists else "❌"
            print(f"   {status} {table}")

            if not exists:
                all_exist = False
            elif exists:
                # Show count
                try:
                    count = db.get_table_count(table)
                    print(f"      → {count} records")
                except:
                    pass

        if not all_exist:
            print("\n❌ MISSING TABLES DETECTED!")
            print("\n💡 You need to create the database schema first.")
            print("   Run this SQL script in your PostgreSQL database:")
            print("   - Create tables: input_formats, embedding_models, page_embeddings_768, etc.")
            print("\n   Check the file: vector_db_schema.sql")
        else:
            print("\n✅ All required tables exist!")

        # Test a simple query
        print("\n📋 Testing kbd_f_pages access...")
        try:
            result = db.execute_query("SELECT COUNT(*) as count FROM kbd_f_pages")
            count = result[0]['count']
            print(f"   ✅ Found {count} pages in kbd_f_pages")

            # Sample a few pages
            sample = db.execute_query("SELECT id, page_unique_id, filename FROM kbd_f_pages LIMIT 3")
            if sample:
                print("\n   Sample pages:")
                for page in sample:
                    print(f"      ID: {page['id']}, Unique ID: {page.get('page_unique_id')}, Filename: {page.get('filename')}")
        except Exception as e:
            print(f"   ❌ Error accessing kbd_f_pages: {e}")

        db.disconnect()

    except Exception as e:
        print(f"\n❌ Database connection error: {e}")
        print(f"\n   Config: {Config.POSTGRES_CONFIG}")


if __name__ == "__main__":
    check_database_setup()
