"""
Fix Embedding Tables Schema - Add missing columns and update unique constraints
This script adds text_percentage and page_unique_id columns to all page_embeddings_* tables
and updates the unique constraint to include text_percentage
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager


def fix_embedding_table(db: DatabaseManager, dimension: int):
    """Fix embedding table schema for specific dimension"""
    table_name = f"page_embeddings_{dimension}"

    print(f"\n🔧 Fixing {table_name} table schema...")

    try:
        # 1. Add page_unique_id column if it doesn't exist
        add_page_unique_id_sql = f"""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = '{table_name}' AND column_name = 'page_unique_id'
            ) THEN
                ALTER TABLE {table_name} ADD COLUMN page_unique_id VARCHAR(255);
                RAISE NOTICE 'Added page_unique_id column';
            ELSE
                RAISE NOTICE 'page_unique_id column already exists';
            END IF;
        END $$;
        """
        db.execute_update(add_page_unique_id_sql)

        # 2. Add text_percentage column if it doesn't exist
        add_text_percentage_sql = f"""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = '{table_name}' AND column_name = 'text_percentage'
            ) THEN
                ALTER TABLE {table_name} ADD COLUMN text_percentage DECIMAL(3,2) DEFAULT 1.0 NOT NULL;
                RAISE NOTICE 'Added text_percentage column';
            ELSE
                RAISE NOTICE 'text_percentage column already exists';
            END IF;
        END $$;
        """
        db.execute_update(add_text_percentage_sql)

        # 3. Drop old unique constraint if it exists
        drop_constraint_sql = f"""
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM information_schema.table_constraints
                WHERE constraint_name = 'unique_page_embedding_{dimension}'
                AND table_name = '{table_name}'
            ) THEN
                ALTER TABLE {table_name} DROP CONSTRAINT unique_page_embedding_{dimension};
                RAISE NOTICE 'Dropped old unique constraint';
            ELSE
                RAISE NOTICE 'Old unique constraint does not exist';
            END IF;
        END $$;
        """
        db.execute_update(drop_constraint_sql)

        # Also try to drop the constraint with the format_model naming
        drop_constraint_alt_sql = f"""
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM information_schema.table_constraints
                WHERE constraint_name = 'unique_page_format_model_{dimension}'
                AND table_name = '{table_name}'
            ) THEN
                ALTER TABLE {table_name} DROP CONSTRAINT unique_page_format_model_{dimension};
                RAISE NOTICE 'Dropped old unique_page_format_model constraint';
            ELSE
                RAISE NOTICE 'Old unique_page_format_model constraint does not exist';
            END IF;
        END $$;
        """
        db.execute_update(drop_constraint_alt_sql)

        # 4. Add new unique constraint with text_percentage
        add_constraint_sql = f"""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.table_constraints
                WHERE constraint_name = 'unique_page_embedding_pct_{dimension}'
                AND table_name = '{table_name}'
            ) THEN
                ALTER TABLE {table_name}
                ADD CONSTRAINT unique_page_embedding_pct_{dimension}
                UNIQUE(page_id, input_format_id, embedding_model_id, text_percentage);
                RAISE NOTICE 'Added new unique constraint with text_percentage';
            ELSE
                RAISE NOTICE 'New unique constraint already exists';
            END IF;
        END $$;
        """
        db.execute_update(add_constraint_sql)

        # 5. Create index on text_percentage
        create_index_sql = f"""
        CREATE INDEX IF NOT EXISTS idx_pe{dimension}_text_pct
        ON {table_name}(text_percentage);
        """
        db.execute_update(create_index_sql)

        print(f"   ✅ {table_name} schema fixed")

    except Exception as e:
        print(f"   ❌ Error fixing {table_name}: {e}")
        raise


def fix_all_tables():
    """Fix all embedding tables"""
    print("\n" + "="*70)
    print("FIX EMBEDDING TABLES SCHEMA")
    print("="*70)
    print("\nThis will:")
    print("  1. Add page_unique_id column (if missing)")
    print("  2. Add text_percentage column (if missing)")
    print("  3. Drop old unique constraint")
    print("  4. Add new unique constraint including text_percentage")
    print("  5. Create index on text_percentage")

    # All supported dimensions
    dimensions = [384, 768, 1536, 3072]

    db = DatabaseManager()

    try:
        db.connect()

        # Check which tables exist
        tables_query = """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
        AND table_name LIKE 'page_embeddings_%'
        ORDER BY table_name;
        """
        existing_tables = db.execute_query(tables_query)

        if not existing_tables:
            print("\n⚠️  No page_embeddings_* tables found. Please run setup_database_tables.py first.")
            return

        print(f"\n📋 Found {len(existing_tables)} embedding table(s):")
        for table in existing_tables:
            print(f"   - {table['table_name']}")

        # Fix each dimension that has a table
        for dim in dimensions:
            table_name = f"page_embeddings_{dim}"
            if any(t['table_name'] == table_name for t in existing_tables):
                fix_embedding_table(db, dim)

        # Verify schema
        print("\n" + "="*70)
        print("VERIFICATION - SCHEMA CHECK")
        print("="*70)

        for table in existing_tables:
            table_name = table['table_name']

            # Check columns
            columns_query = f"""
            SELECT column_name, data_type, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_name = '{table_name}'
            AND column_name IN ('page_unique_id', 'text_percentage')
            ORDER BY column_name;
            """
            columns = db.execute_query(columns_query)

            # Check constraints
            constraints_query = f"""
            SELECT constraint_name, constraint_type
            FROM information_schema.table_constraints
            WHERE table_name = '{table_name}'
            AND constraint_type = 'UNIQUE'
            ORDER BY constraint_name;
            """
            constraints = db.execute_query(constraints_query)

            print(f"\n✅ {table_name}:")
            print(f"   Columns:")
            for col in columns:
                print(f"      - {col['column_name']}: {col['data_type']} (nullable: {col['is_nullable']})")

            print(f"   Unique Constraints:")
            for constraint in constraints:
                print(f"      - {constraint['constraint_name']}")

        print("\n" + "="*70)
        print("✅ SCHEMA FIX COMPLETE!")
        print("="*70)

        print("\n💡 You can now run create_embeddings.py with multiple text percentages:")
        print("   python create_embeddings.py --model gemma --percentages 1.0,0.4")

        db.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    fix_all_tables()
