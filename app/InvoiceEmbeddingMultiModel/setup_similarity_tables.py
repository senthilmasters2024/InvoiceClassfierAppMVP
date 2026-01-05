"""
Setup Similarity Tables - Create tables for cosine similarity storage

Two types of similarities:
1. Percentage Similarity - Compare different text percentages for same page
2. Page Similarity - Compare different pages with each other
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager


def create_percentage_similarity_table(db: DatabaseManager):
    """
    Create table for storing percentage-to-percentage similarities
    Compares same page, same model, different text percentages
    """
    print("\n🔧 Creating embedding_percentage_similarity table...")

    create_table_sql = """
    CREATE TABLE IF NOT EXISTS embedding_percentage_similarity (
        id SERIAL PRIMARY KEY,
        page_id INTEGER NOT NULL,
        page_unique_id VARCHAR(255),
        embedding_model_id INTEGER NOT NULL REFERENCES embedding_models(id),
        input_format_id INTEGER NOT NULL REFERENCES input_formats(id),
        percentage_1 DECIMAL(3,2) NOT NULL,
        percentage_2 DECIMAL(3,2) NOT NULL,
        cosine_similarity FLOAT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        CONSTRAINT unique_percentage_similarity
            UNIQUE(page_id, embedding_model_id, input_format_id, percentage_1, percentage_2)
    );
    """

    create_indexes_sql = """
    CREATE INDEX IF NOT EXISTS idx_pct_sim_page_id ON embedding_percentage_similarity(page_id);
    CREATE INDEX IF NOT EXISTS idx_pct_sim_model_id ON embedding_percentage_similarity(embedding_model_id);
    CREATE INDEX IF NOT EXISTS idx_pct_sim_format_id ON embedding_percentage_similarity(input_format_id);
    CREATE INDEX IF NOT EXISTS idx_pct_sim_similarity ON embedding_percentage_similarity(cosine_similarity);
    CREATE INDEX IF NOT EXISTS idx_pct_sim_page_unique_id ON embedding_percentage_similarity(page_unique_id);
    """

    db.execute_update(create_table_sql)
    print("   ✅ Table created")

    db.execute_update(create_indexes_sql)
    print("   ✅ Indexes created")


def create_page_similarity_table(db: DatabaseManager):
    """
    Create table for storing page-to-page similarities
    Compares different pages with same model and text percentage
    """
    print("\n🔧 Creating embedding_page_similarity table...")

    create_table_sql = """
    CREATE TABLE IF NOT EXISTS embedding_page_similarity (
        id SERIAL PRIMARY KEY,
        page_id_1 INTEGER NOT NULL,
        page_id_2 INTEGER NOT NULL,
        page_unique_id_1 VARCHAR(255),
        page_unique_id_2 VARCHAR(255),
        embedding_model_id INTEGER NOT NULL REFERENCES embedding_models(id),
        input_format_id INTEGER NOT NULL REFERENCES input_formats(id),
        text_percentage DECIMAL(3,2) NOT NULL,
        cosine_similarity FLOAT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        CONSTRAINT unique_page_similarity
            UNIQUE(page_id_1, page_id_2, embedding_model_id, input_format_id, text_percentage),
        CONSTRAINT page_order_check CHECK (page_id_1 < page_id_2)
    );
    """

    create_indexes_sql = """
    CREATE INDEX IF NOT EXISTS idx_page_sim_page1 ON embedding_page_similarity(page_id_1);
    CREATE INDEX IF NOT EXISTS idx_page_sim_page2 ON embedding_page_similarity(page_id_2);
    CREATE INDEX IF NOT EXISTS idx_page_sim_model_id ON embedding_page_similarity(embedding_model_id);
    CREATE INDEX IF NOT EXISTS idx_page_sim_format_id ON embedding_page_similarity(input_format_id);
    CREATE INDEX IF NOT EXISTS idx_page_sim_similarity ON embedding_page_similarity(cosine_similarity);
    CREATE INDEX IF NOT EXISTS idx_page_sim_pct ON embedding_page_similarity(text_percentage);
    CREATE INDEX IF NOT EXISTS idx_page_sim_unique1 ON embedding_page_similarity(page_unique_id_1);
    CREATE INDEX IF NOT EXISTS idx_page_sim_unique2 ON embedding_page_similarity(page_unique_id_2);
    """

    db.execute_update(create_table_sql)
    print("   ✅ Table created")

    db.execute_update(create_indexes_sql)
    print("   ✅ Indexes created")


def setup_similarity_tables():
    """Main setup function"""
    print("\n" + "="*70)
    print("SETUP COSINE SIMILARITY TABLES")
    print("="*70)
    print("\nCreating two tables:")
    print("1. embedding_percentage_similarity - Compare text percentages")
    print("2. embedding_page_similarity - Compare pages with each other")

    db = DatabaseManager()

    try:
        db.connect()

        # Create both tables
        create_percentage_similarity_table(db)
        create_page_similarity_table(db)

        # Verify
        print("\n" + "="*70)
        print("VERIFICATION")
        print("="*70)

        tables = ['embedding_percentage_similarity', 'embedding_page_similarity']
        for table in tables:
            count = db.get_table_count(table)
            print(f"\n✅ {table}: {count} records")

        print("\n" + "="*70)
        print("✅ SIMILARITY TABLES SETUP COMPLETE!")
        print("="*70)

        print("\n💡 Table purposes:")
        print("\n1. embedding_percentage_similarity:")
        print("   - Compares same page with different text percentages")
        print("   - Example: How similar is 100% vs 40% text for page X?")
        print("   - Use case: Determine if partial text is enough")

        print("\n2. embedding_page_similarity:")
        print("   - Compares different pages with same settings")
        print("   - Example: How similar is page A to page B?")
        print("   - Use case: Find duplicate invoices, cluster similar documents")

        print("\n🚀 Next step:")
        print("   python create_embeddings.py --model gemma --percentages 1.0,0.4")
        print("   This will automatically calculate and store similarities")

        db.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    setup_similarity_tables()
