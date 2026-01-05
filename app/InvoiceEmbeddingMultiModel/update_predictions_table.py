"""
Update ff_predictions table to add split_type and fix page_id/page_unique_id
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager


def update_predictions_table():
    """Update ff_predictions table schema"""
    print("\n" + "="*70)
    print("UPDATE FF_PREDICTIONS TABLE SCHEMA")
    print("="*70)

    db = DatabaseManager()

    try:
        db.connect()

        # Add split_type column
        print("\n🔧 Adding split_type column...")
        add_split_type = """
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'ff_predictions' AND column_name = 'split_type'
            ) THEN
                ALTER TABLE ff_predictions ADD COLUMN split_type VARCHAR(10) DEFAULT 'test';
                RAISE NOTICE 'Added split_type column';
            ELSE
                RAISE NOTICE 'split_type column already exists';
            END IF;
        END $$;
        """
        db.execute_update(add_split_type)
        print("   ✅ Done")

        # Create index on split_type
        print("\n🔧 Creating index on split_type...")
        create_index = """
        CREATE INDEX IF NOT EXISTS idx_ff_pred_split_type ON ff_predictions(split_type);
        """
        db.execute_update(create_index)
        print("   ✅ Index created")

        # Verify schema
        print("\n" + "="*70)
        print("VERIFICATION")
        print("="*70)

        columns_query = """
        SELECT column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_name = 'ff_predictions'
        ORDER BY ordinal_position;
        """
        columns = db.execute_query(columns_query)

        print("\n📋 ff_predictions columns:")
        for col in columns:
            print(f"   - {col['column_name']}: {col['data_type']} (nullable: {col['is_nullable']})")

        print("\n" + "="*70)
        print("✅ UPDATE COMPLETE!")
        print("="*70)

        db.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    update_predictions_table()
