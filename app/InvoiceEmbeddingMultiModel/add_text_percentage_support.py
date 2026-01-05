"""
Add Text Percentage Support - Store Multiple Embeddings Per Page
Allows: Same page + Same model + Same format + DIFFERENT text percentages
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager


def add_text_percentage_support():
    """Add text_percentage column and update constraints"""
    print("\n" + "="*70)
    print("ADD TEXT PERCENTAGE SUPPORT")
    print("="*70)
    print("\nThis allows storing multiple embeddings per page:")
    print("  - Same page, same model, same format")
    print("  - Different text percentages (e.g., 100%, 40%)")

    db = DatabaseManager()

    try:
        db.connect()

        dimensions = [384, 768, 1536, 3072]

        for dim in dimensions:
            table_name = f"page_embeddings_{dim}"

            print(f"\n{'='*70}")
            print(f"Upgrading {table_name}")
            print(f"{'='*70}")

            # 1. Add text_percentage column
            check_column = f"""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = '{table_name}'
            AND column_name = 'text_percentage';
            """

            result = db.execute_query(check_column)

            if not result:
                add_column_sql = f"""
                ALTER TABLE {table_name}
                ADD COLUMN text_percentage DECIMAL(3,2) DEFAULT 1.00 NOT NULL;
                """

                db.execute_update(add_column_sql)
                print(f"✅ Added text_percentage column")

                # Update existing records
                update_sql = f"""
                UPDATE {table_name}
                SET text_percentage = 1.00;
                """

                db.execute_update(update_sql)
                print(f"✅ Set existing records to 1.00 (100%)")
            else:
                print(f"✅ text_percentage column already exists")

            # 2. Create index
            create_index_sql = f"""
            CREATE INDEX IF NOT EXISTS idx_pe{dim}_text_pct
            ON {table_name}(text_percentage);
            """

            db.execute_update(create_index_sql)
            print(f"✅ Created index on text_percentage")

            # 3. Update unique constraint
            drop_constraint = f"""
            ALTER TABLE {table_name}
            DROP CONSTRAINT IF EXISTS unique_page_embedding_{dim};
            """

            db.execute_update(drop_constraint)
            print(f"✅ Dropped old unique constraint")

            # New constraint includes text_percentage
            add_constraint = f"""
            ALTER TABLE {table_name}
            ADD CONSTRAINT unique_page_embedding_{dim}
            UNIQUE(page_unique_id, input_format_id, embedding_model_id, text_percentage);
            """

            db.execute_update(add_constraint)
            print(f"✅ Added new constraint (includes text_percentage)")

        # Update page_vector_catalog
        print(f"\n{'='*70}")
        print(f"Upgrading page_vector_catalog")
        print(f"{'='*70}")

        check_catalog = """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_name = 'page_vector_catalog'
        AND column_name = 'text_percentage';
        """

        result = db.execute_query(check_catalog)

        if not result:
            add_catalog_col = """
            ALTER TABLE page_vector_catalog
            ADD COLUMN text_percentage DECIMAL(3,2) DEFAULT 1.00 NOT NULL;
            """

            db.execute_update(add_catalog_col)
            print(f"✅ Added text_percentage column")

            update_catalog = """
            UPDATE page_vector_catalog
            SET text_percentage = 1.00;
            """

            db.execute_update(update_catalog)
            print(f"✅ Set existing records to 1.00")

            create_catalog_idx = """
            CREATE INDEX IF NOT EXISTS idx_pvc_text_pct
            ON page_vector_catalog(text_percentage);
            """

            db.execute_update(create_catalog_idx)
            print(f"✅ Created index")
        else:
            print(f"✅ text_percentage already exists")

        print("\n" + "="*70)
        print("✅ TEXT PERCENTAGE SUPPORT COMPLETE!")
        print("="*70)

        print("\n📊 What this enables:")
        print("   ✅ Store 100% text embeddings")
        print("   ✅ Store 40% text embeddings")
        print("   ✅ Both stored separately for same page+model+format")
        print("   ✅ Compare which percentage works better for classification")

        print("\n🚀 Next step:")
        print("   Run: python create_embeddings.py --model gemma --percentages 1.0,0.4")
        print("   This creates embeddings with both 100% and 40% text")

        db.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    add_text_percentage_support()
