"""
Rerun Full Experiment - Clear existing data and run fresh experiments

This script:
1. Clears all existing experiment data
2. Creates embeddings for all files
3. Runs page number classification experiments
"""
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*70}")
    print(f"▶️  {description}")
    print(f"{'='*70}")

    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=False,
            text=True
        )
        print(f"✅ {description} - COMPLETE")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - FAILED")
        print(f"Error: {e}")
        return False


def rerun_full_experiment(
    model='gemma',
    k_neighbors=3,
    weights='distance',
    use_milvus=False,
    skip_clear=False
):
    """Run complete experiment workflow"""

    print("\n" + "="*70)
    print("🚀 RERUN FULL EXPERIMENT")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"   Model: {model}")
    print(f"   K neighbors: {k_neighbors}")
    print(f"   Weight function: {weights}")
    print(f"   Use Milvus: {use_milvus}")
    print(f"   Skip clear: {skip_clear}")

    # Step 1: Clear existing data
    if not skip_clear:
        if not run_command(
            "python clear_experiment_data.py --yes",
            "Step 1: Clear existing experiment data"
        ):
            print("\n❌ Failed to clear data - aborting")
            return False

    # Step 2: Create embeddings
    if not run_command(
        f"python create_embeddings.py --model {model}",
        f"Step 2: Create embeddings ({model})"
    ):
        print("\n❌ Failed to create embeddings - aborting")
        return False

    # Step 3: Run classification experiment
    milvus_flag = "--use-milvus" if use_milvus else ""
    if not run_command(
        f"python run_page_nr_classification.py --model {model} --k {k_neighbors} --weights {weights} {milvus_flag}",
        "Step 3: Run page number classification"
    ):
        print("\n❌ Failed to run experiment - aborting")
        return False

    print("\n" + "="*70)
    print("🎉 EXPERIMENT COMPLETE!")
    print("="*70)

    print("\n📊 Results saved to:")
    print(f"   - Database: ff_experiments and ff_predictions tables")
    print(f"   - CSV: results/page_nr_results_{model}_{weights}.csv")
    print(f"   - Model: models/page_nr_knn_{model}_{weights}.pkl")

    print("\n💡 Next steps:")
    print("   - Check results in database")
    print("   - Review CSV file for detailed predictions")
    print("   - Use model for predictions")

    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Rerun full experiment workflow',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--model', type=str, default='gemma',
                       choices=['gemma', 'minilm', 'mpnet'],
                       help='Embedding model to use (default: gemma)')

    parser.add_argument('--k', type=int, default=3,
                       help='K neighbors (default: 3)')

    parser.add_argument('--weights', type=str, default='distance',
                       choices=['uniform', 'distance', 'rank', 'gaussian'],
                       help='Weight function (default: distance)')

    parser.add_argument('--use-milvus', action='store_true',
                       help='Use Milvus vector search instead of loading all vectors')

    parser.add_argument('--skip-clear', action='store_true',
                       help='Skip clearing existing data (use existing embeddings)')

    args = parser.parse_args()

    success = rerun_full_experiment(
        model=args.model,
        k_neighbors=args.k,
        weights=args.weights,
        use_milvus=args.use_milvus,
        skip_clear=args.skip_clear
    )

    sys.exit(0 if success else 1)
