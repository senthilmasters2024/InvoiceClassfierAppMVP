"""
Setup Database Tables - Create missing tables for multi-model support
Creates tables for all embedding dimensions: 384, 768, 1536, 3072
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager


def create_embedding_table(db: DatabaseManager, dimension: int):
    """Create embedding table for specific dimension"""
    table_name = f"page_embeddings_{dimension}"
    create_table_sql = f"""
    CREATE TABLE IF NOT EXISTS {table_name} (
        id SERIAL PRIMARY KEY,
        page_id INTEGER NOT NULL,
        input_format_id INTEGER NOT NULL REFERENCES input_formats(id),
        embedding_model_id INTEGER NOT NULL REFERENCES embedding_models(id),
        milvus_id BIGINT NOT NULL,
        parameter_set JSONB,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        CONSTRAINT unique_page_embedding_{dimension} UNIQUE(page_id, input_format_id, embedding_model_id)
    );
    """

    create_indexes_sql = f"""
    CREATE INDEX IF NOT EXISTS idx_pe{dimension}_page_id ON {table_name}(page_id);
    CREATE INDEX IF NOT EXISTS idx_pe{dimension}_format_id ON {table_name}(input_format_id);
    CREATE INDEX IF NOT EXISTS idx_pe{dimension}_model_id ON {table_name}(embedding_model_id);
    CREATE INDEX IF NOT EXISTS idx_pe{dimension}_milvus_id ON {table_name}(milvus_id);
    """

    print(f"\n🔧 Creating {table_name} table...")
    db.execute_update(create_table_sql)
    print(f"   ✅ Table created")

    print(f"🔧 Creating indexes for {table_name}...")
    db.execute_update(create_indexes_sql)
    print(f"   ✅ Indexes created")


def create_missing_tables():
    """Create all missing embedding tables for different dimensions"""
    print("\n" + "="*70)
    print("DATABASE SETUP - CREATE ALL EMBEDDING TABLES")
    print("="*70)

    # All supported dimensions
    dimensions = [
        (384, "MiniLM"),
        (768, "Gemma, MPNet"),
        (1536, "OpenAI text-embedding-3-small"),
        (3072, "OpenAI text-embedding-3-large")
    ]

    db = DatabaseManager()

    try:
        db.connect()

        print("\n📋 Creating tables for all embedding dimensions...")
        for dim, models in dimensions:
            print(f"\n{'='*70}")
            print(f"Dimension: {dim} - Used by: {models}")
            print(f"{'='*70}")
            create_embedding_table(db, dim)

        # Verify all tables
        print("\n" + "="*70)
        print("VERIFICATION - ALL EMBEDDING TABLES")
        print("="*70)

        tables_query = """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
        AND table_name LIKE 'page_embeddings_%'
        ORDER BY table_name;
        """

        tables = db.execute_query(tables_query)

        if tables:
            print("\n✅ All embedding tables:")
            for table in tables:
                table_name = table['table_name']
                count = db.get_table_count(table_name)
                # Extract dimension from table name
                dim = table_name.replace('page_embeddings_', '')
                print(f"   ✅ {table_name}: {count} records")
        else:
            print("\n⚠️  No embedding tables found")

        print("\n" + "="*70)
        print("✅ DATABASE SETUP COMPLETE!")
        print("="*70)

        print("\n💡 You can now train with all supported models:")
        print("   - gemma (768D) - google/embeddinggemma-300m")
        print("   - minilm (384D) - sentence-transformers/all-MiniLM-L6-v2")
        print("   - mpnet (768D) - sentence-transformers/all-mpnet-base-v2")
        print("   - openai-small (1536D) - text-embedding-3-small")
        print("   - openai-large (3072D) - text-embedding-3-large")

        print("\n🚀 Ready to train:")
        print("   python create_embeddings.py --all")

        db.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    create_missing_tables()
