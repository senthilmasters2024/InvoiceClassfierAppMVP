"""
Setup Experiment Tracking Tables
Creates tables to store First/Following classification experiment results
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager


def create_experiment_tables():
    """Create tables for experiment tracking"""
    print("\n" + "="*70)
    print("SETUP EXPERIMENT TRACKING TABLES")
    print("="*70)

    db = DatabaseManager()

    try:
        db.connect()

        # Create ff_experiments table
        print("\n🔧 Creating ff_experiments table...")
        create_experiments_table = """
        CREATE TABLE IF NOT EXISTS ff_experiments (
            id SERIAL PRIMARY KEY,
            experiment_name VARCHAR(255) NOT NULL,
            model_key VARCHAR(50) NOT NULL,
            model_name VARCHAR(255) NOT NULL,
            embedding_dimension INTEGER NOT NULL,
            text_percentage DECIMAL(3,2) DEFAULT 1.0,
            k_neighbors INTEGER DEFAULT 3,
            n_samples INTEGER NOT NULL,
            n_train_samples INTEGER NOT NULL,
            n_test_samples INTEGER NOT NULL,
            cv_mean_accuracy DECIMAL(6,4),
            cv_std_accuracy DECIMAL(6,4),
            test_accuracy DECIMAL(6,4),
            confusion_matrix JSONB,
            classification_report JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            notes TEXT
        );
        """
        db.execute_update(create_experiments_table)
        print("   ✅ Table created")

        # Create indexes
        print("\n🔧 Creating indexes...")
        create_indexes = """
        CREATE INDEX IF NOT EXISTS idx_ff_exp_model_key ON ff_experiments(model_key);
        CREATE INDEX IF NOT EXISTS idx_ff_exp_created_at ON ff_experiments(created_at);
        CREATE INDEX IF NOT EXISTS idx_ff_exp_accuracy ON ff_experiments(test_accuracy DESC);
        """
        db.execute_update(create_indexes)
        print("   ✅ Indexes created")

        # Create ff_predictions table (stores individual predictions)
        print("\n🔧 Creating ff_predictions table...")
        create_predictions_table = """
        CREATE TABLE IF NOT EXISTS ff_predictions (
            id SERIAL PRIMARY KEY,
            experiment_id INTEGER NOT NULL REFERENCES ff_experiments(id) ON DELETE CASCADE,
            filename VARCHAR(255) NOT NULL,
            page_id INTEGER,
            page_unique_id VARCHAR(255),
            actual_label VARCHAR(20) NOT NULL,
            predicted_label VARCHAR(20) NOT NULL,
            is_correct BOOLEAN NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        db.execute_update(create_predictions_table)
        print("   ✅ Table created")

        # Create indexes
        print("\n🔧 Creating indexes for predictions...")
        create_pred_indexes = """
        CREATE INDEX IF NOT EXISTS idx_ff_pred_exp_id ON ff_predictions(experiment_id);
        CREATE INDEX IF NOT EXISTS idx_ff_pred_filename ON ff_predictions(filename);
        CREATE INDEX IF NOT EXISTS idx_ff_pred_is_correct ON ff_predictions(is_correct);
        """
        db.execute_update(create_pred_indexes)
        print("   ✅ Indexes created")

        # Verify tables
        print("\n" + "="*70)
        print("VERIFICATION")
        print("="*70)

        tables = ['ff_experiments', 'ff_predictions']
        for table_name in tables:
            count = db.get_table_count(table_name)
            print(f"   ✅ {table_name}: {count} records")

        print("\n" + "="*70)
        print("✅ EXPERIMENT TABLES SETUP COMPLETE!")
        print("="*70)

        print("\n💡 Tables created:")
        print("   - ff_experiments: Stores experiment runs and metrics")
        print("   - ff_predictions: Stores individual prediction results")

        print("\n💡 You can now run experiments and results will be stored in database")

        db.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    create_experiment_tables()
