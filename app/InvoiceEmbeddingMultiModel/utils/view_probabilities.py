"""
Utility to View and Analyze Probability Distributions

Displays detailed probability distributions for predictions,
helping to understand classifier confidence and decision boundaries.

Usage:
    python utils/view_probabilities.py                     # Latest experiment
    python utils/view_probabilities.py --experiment-id 5   # Specific experiment
    python utils/view_probabilities.py --low-confidence    # Show low confidence
    python utils/view_probabilities.py --errors            # Show errors only
"""
import sys
from pathlib import Path
import json
import argparse
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).parent.parent))

from storage.database_manager import DatabaseManager


def get_latest_experiment(db: DatabaseManager) -> dict:
    """Get latest experiment"""
    query = """
    SELECT id, experiment_name, model_key, test_accuracy,
           n_classes, weight_function, created_at
    FROM ff_experiments
    ORDER BY created_at DESC
    LIMIT 1
    """
    result = db.execute_query(query)
    return result[0] if result else None


def get_experiment_info(db: DatabaseManager, experiment_id: int) -> dict:
    """Get experiment details"""
    query = """
    SELECT id, experiment_name, model_key, test_accuracy,
           weighted_f1_score, macro_f1_score, n_classes,
           weight_function, distance_metric, k_neighbors,
           class_distribution, created_at
    FROM ff_experiments
    WHERE id = %s
    """
    result = db.execute_query(query, (experiment_id,))
    return result[0] if result else None


def get_predictions(
    db: DatabaseManager,
    experiment_id: int,
    only_errors: bool = False,
    only_low_confidence: bool = False,
    max_confidence: float = 0.75,
    limit: int = 100
):
    """Get predictions with filters"""

    where_clauses = ["experiment_id = %s"]
    params = [experiment_id]

    if only_errors:
        where_clauses.append("is_correct = false")

    if only_low_confidence:
        where_clauses.append(f"prediction_confidence < {max_confidence}")

    where_clause = " AND ".join(where_clauses)

    query = f"""
    SELECT
        filename,
        actual_label,
        predicted_label,
        is_correct,
        prediction_confidence,
        class_probabilities,
        split_type,
        k_neighbors_used,
        neighbor_labels,
        neighbor_distances,
        neighbor_weights
    FROM ff_predictions
    WHERE {where_clause}
    ORDER BY prediction_confidence ASC
    LIMIT {limit}
    """

    return db.execute_query(query, params)


def format_probabilities(prob_json: str, top_k: int = 5) -> str:
    """Format probability distribution"""
    if not prob_json:
        return "N/A"

    probs = json.loads(prob_json)

    # Sort by probability descending
    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

    # Take top K
    top_probs = sorted_probs[:top_k]

    # Format
    formatted = []
    for label, prob in top_probs:
        bar_length = int(prob * 20)  # Max 20 chars
        bar = "█" * bar_length
        formatted.append(f"{label:<12} {prob:>6.2%} {bar}")

    return "\n   ".join(formatted)


def display_predictions_table(predictions: list):
    """Display predictions in table format"""
    if not predictions:
        print("   No predictions found.")
        return

    table_data = []
    for pred in predictions:
        # Parse probabilities
        probs = json.loads(pred['class_probabilities']) if pred['class_probabilities'] else {}
        top_3 = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]
        prob_str = ", ".join([f"{k}={v:.2%}" for k, v in top_3])

        status = "✓" if pred['is_correct'] else "✗"

        table_data.append([
            status,
            pred['filename'][:40],
            pred['actual_label'],
            pred['predicted_label'],
            f"{pred['prediction_confidence']:.2%}",
            prob_str
        ])

    headers = ["✓", "Filename", "Actual", "Predicted", "Confidence", "Top 3 Probabilities"]
    print(tabulate(table_data, headers=headers, tablefmt="simple"))


def display_prediction_details(pred: dict):
    """Display detailed view of a single prediction"""
    print("\n" + "=" * 70)
    print("PREDICTION DETAILS")
    print("=" * 70)

    print(f"\n📄 File: {pred['filename']}")
    print(f"   Actual: {pred['actual_label']}")
    print(f"   Predicted: {pred['predicted_label']}")
    print(f"   Correct: {'✓ Yes' if pred['is_correct'] else '✗ No'}")
    print(f"   Confidence: {pred['prediction_confidence']:.2%}")
    print(f"   Split: {pred['split_type']}")

    print(f"\n📊 Probability Distribution:")
    print("   " + format_probabilities(pred['class_probabilities']))

    if pred['neighbor_labels']:
        print(f"\n🔍 K-Nearest Neighbors (k={pred['k_neighbors_used']}):")
        neighbors = json.loads(pred['neighbor_labels'])
        distances = json.loads(pred['neighbor_distances'])
        weights = json.loads(pred['neighbor_weights'])

        for i, (label, dist, weight) in enumerate(zip(neighbors, distances, weights), 1):
            print(f"   {i}. Label: {label:<12} Distance: {dist:.4f}  Weight: {weight:.4f}")


def display_class_distribution(class_dist_json: str):
    """Display class distribution"""
    if not class_dist_json:
        return

    dist = json.loads(class_dist_json)

    print("\n📊 Class Distribution in Training Set:")
    total = sum(dist.values())

    table_data = []
    for label in sorted(dist.keys()):
        count = dist[label]
        percentage = count / total * 100
        bar = "█" * int(percentage / 2)  # Max 50 chars
        table_data.append([label, count, f"{percentage:.1f}%", bar])

    headers = ["Class", "Count", "Percentage", "Distribution"]
    print(tabulate(table_data, headers=headers, tablefmt="simple"))


def main():
    parser = argparse.ArgumentParser(
        description='View probability distributions from classification experiments'
    )
    parser.add_argument('--experiment-id', type=int, help='Experiment ID to view')
    parser.add_argument('--errors', action='store_true', help='Show only misclassifications')
    parser.add_argument('--low-confidence', action='store_true', help='Show low confidence predictions')
    parser.add_argument('--max-confidence', type=float, default=0.75,
                        help='Max confidence threshold for low-confidence filter (default: 0.75)')
    parser.add_argument('--limit', type=int, default=20, help='Max predictions to show (default: 20)')
    parser.add_argument('--details', type=int, help='Show detailed view for specific prediction row')
    args = parser.parse_args()

    # Connect to database
    db = DatabaseManager()
    db.connect()

    try:
        # Get experiment
        if args.experiment_id:
            exp = get_experiment_info(db, args.experiment_id)
            if not exp:
                print(f"❌ Experiment {args.experiment_id} not found")
                return
        else:
            exp = get_latest_experiment(db)
            if not exp:
                print("❌ No experiments found")
                return

        # Display experiment info
        print("\n" + "=" * 70)
        print("EXPERIMENT INFORMATION")
        print("=" * 70)
        print(f"\nID: {exp['id']}")
        print(f"Name: {exp['experiment_name']}")
        print(f"Model: {exp['model_key']}")
        print(f"Created: {exp['created_at']}")
        print(f"\nPerformance:")
        print(f"   Test Accuracy: {exp['test_accuracy']:.2%}")

        if exp.get('weighted_f1_score'):
            print(f"   Weighted F1: {exp['weighted_f1_score']:.4f}")
        if exp.get('macro_f1_score'):
            print(f"   Macro F1: {exp['macro_f1_score']:.4f}")

        if exp.get('weight_function'):
            print(f"\nClassifier:")
            print(f"   K neighbors: {exp.get('k_neighbors', 'N/A')}")
            print(f"   Weight function: {exp['weight_function']}")
            print(f"   Distance metric: {exp.get('distance_metric', 'N/A')}")
            print(f"   Number of classes: {exp.get('n_classes', 'N/A')}")

        # Display class distribution
        if exp.get('class_distribution'):
            display_class_distribution(exp['class_distribution'])

        # Get predictions
        predictions = get_predictions(
            db,
            exp['id'],
            only_errors=args.errors,
            only_low_confidence=args.low_confidence,
            max_confidence=args.max_confidence,
            limit=args.limit
        )

        if args.details is not None:
            # Show detailed view of specific prediction
            if 0 <= args.details < len(predictions):
                display_prediction_details(predictions[args.details])
            else:
                print(f"\n❌ Row {args.details} not found (0-{len(predictions)-1})")
        else:
            # Show table
            print("\n" + "=" * 70)
            filter_str = ""
            if args.errors:
                filter_str += "ERRORS ONLY "
            if args.low_confidence:
                filter_str += f"LOW CONFIDENCE (<{args.max_confidence:.0%}) "
            print(f"PREDICTIONS {filter_str}(Limit: {args.limit})")
            print("=" * 70)

            display_predictions_table(predictions)

            print(f"\n💡 Tip: Use --details N to see full details for row N")
            print(f"   Example: python utils/view_probabilities.py --details 0")

    finally:
        db.disconnect()


if __name__ == "__main__":
    main()
