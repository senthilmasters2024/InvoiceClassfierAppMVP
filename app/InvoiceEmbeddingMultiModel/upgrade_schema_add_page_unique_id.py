"""
Upgrade Schema - Add page_unique_id to all embedding tables
This gives us both fast lookups (page_id) and metadata (page_unique_id)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager


def upgrade_embedding_tables():
    """Add page_unique_id column to all embedding tables"""
    print("\n" + "="*70)
    print("SCHEMA UPGRADE - ADD page_unique_id TO EMBEDDING TABLES")
    print("="*70)

    db = DatabaseManager()

    try:
        db.connect()

        # All embedding tables
        dimensions = [384, 768, 1536, 3072]

        for dim in dimensions:
            table_name = f"page_embeddings_{dim}"

            print(f"\n🔧 Upgrading {table_name}...")

            # Check if column already exists
            check_column = f"""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = '{table_name}'
            AND column_name = 'page_unique_id';
            """

            result = db.execute_query(check_column)

            if result:
                print(f"   ✅ page_unique_id already exists")
                continue

            # Add page_unique_id column
            add_column_sql = f"""
            ALTER TABLE {table_name}
            ADD COLUMN page_unique_id VARCHAR(255);
            """

            db.execute_update(add_column_sql)
            print(f"   ✅ Added page_unique_id column")

            # Create index on page_unique_id for fast lookups
            create_index_sql = f"""
            CREATE INDEX IF NOT EXISTS idx_pe{dim}_page_unique_id
            ON {table_name}(page_unique_id);
            """

            db.execute_update(create_index_sql)
            print(f"   ✅ Created index on page_unique_id")

            # Update the unique constraint to include page_unique_id
            # First drop old constraint
            drop_constraint_sql = f"""
            ALTER TABLE {table_name}
            DROP CONSTRAINT IF EXISTS unique_page_embedding_{dim};
            """

            db.execute_update(drop_constraint_sql)
            print(f"   ✅ Dropped old unique constraint")

            # Add new constraint with page_unique_id
            add_constraint_sql = f"""
            ALTER TABLE {table_name}
            ADD CONSTRAINT unique_page_embedding_{dim}
            UNIQUE(page_unique_id, input_format_id, embedding_model_id);
            """

            db.execute_update(add_constraint_sql)
            print(f"   ✅ Added new unique constraint with page_unique_id")

        # Also upgrade page_vector_catalog
        print(f"\n🔧 Upgrading page_vector_catalog...")

        check_catalog_column = """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_name = 'page_vector_catalog'
        AND column_name = 'page_unique_id';
        """

        result = db.execute_query(check_catalog_column)

        if not result:
            add_catalog_column_sql = """
            ALTER TABLE page_vector_catalog
            ADD COLUMN page_unique_id VARCHAR(255);
            """

            db.execute_update(add_catalog_column_sql)
            print(f"   ✅ Added page_unique_id column to page_vector_catalog")

            # Create index
            create_catalog_index_sql = """
            CREATE INDEX IF NOT EXISTS idx_pvc_page_unique_id
            ON page_vector_catalog(page_unique_id);
            """

            db.execute_update(create_catalog_index_sql)
            print(f"   ✅ Created index on page_unique_id")
        else:
            print(f"   ✅ page_unique_id already exists in page_vector_catalog")

        # Verify schema
        print("\n" + "="*70)
        print("VERIFICATION")
        print("="*70)

        for dim in dimensions:
            table_name = f"page_embeddings_{dim}"

            columns_query = f"""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = '{table_name}'
            ORDER BY ordinal_position;
            """

            columns = db.execute_query(columns_query)
            column_names = [col['column_name'] for col in columns]

            has_page_id = 'page_id' in column_names
            has_page_unique_id = 'page_unique_id' in column_names

            status = "✅" if (has_page_id and has_page_unique_id) else "⚠️"
            print(f"\n{status} {table_name}:")
            print(f"   - page_id: {'✅' if has_page_id else '❌'}")
            print(f"   - page_unique_id: {'✅' if has_page_unique_id else '❌'}")

        print("\n" + "="*70)
        print("✅ SCHEMA UPGRADE COMPLETE!")
        print("="*70)

        print("\n💡 Benefits of this schema:")
        print("   ✅ Fast joins using page_id (integer)")
        print("   ✅ Metadata access via page_unique_id (vendor, stack, page)")
        print("   ✅ Can query by vendor without joining kbd_f_pages")
        print("   ✅ Can group by stack number for document-level features")
        print("   ✅ Better traceability and debugging")

        db.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    upgrade_embedding_tables()
