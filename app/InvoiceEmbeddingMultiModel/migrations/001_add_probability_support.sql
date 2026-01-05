-- ========================================
-- Add Probability Distribution Support
-- ========================================
-- Extends existing ff_experiments and ff_predictions tables
-- to support weighted KNN with probability distributions
-- ========================================

-- 1. Extend ff_experiments table
-- ========================================
DO $$
BEGIN
    -- Add weighted KNN parameters
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_experiments' AND column_name='weight_function') THEN
        ALTER TABLE ff_experiments ADD COLUMN weight_function VARCHAR(50) DEFAULT 'distance';
        COMMENT ON COLUMN ff_experiments.weight_function IS 'Weighting function: uniform, distance, rank, gaussian';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_experiments' AND column_name='distance_metric') THEN
        ALTER TABLE ff_experiments ADD COLUMN distance_metric VARCHAR(50) DEFAULT 'cosine';
        COMMENT ON COLUMN ff_experiments.distance_metric IS 'Distance metric: cosine, euclidean, manhattan';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_experiments' AND column_name='n_classes') THEN
        ALTER TABLE ff_experiments ADD COLUMN n_classes INTEGER;
        COMMENT ON COLUMN ff_experiments.n_classes IS 'Number of classes in classification';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_experiments' AND column_name='weighted_f1_score') THEN
        ALTER TABLE ff_experiments ADD COLUMN weighted_f1_score DECIMAL(6,4);
        COMMENT ON COLUMN ff_experiments.weighted_f1_score IS 'Weighted F1 score';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_experiments' AND column_name='macro_f1_score') THEN
        ALTER TABLE ff_experiments ADD COLUMN macro_f1_score DECIMAL(6,4);
        COMMENT ON COLUMN ff_experiments.macro_f1_score IS 'Macro-averaged F1 score';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_experiments' AND column_name='class_distribution') THEN
        ALTER TABLE ff_experiments ADD COLUMN class_distribution JSONB;
        COMMENT ON COLUMN ff_experiments.class_distribution IS 'Distribution of classes in dataset';
    END IF;
END $$;


-- 2. Extend ff_predictions table with probability distributions
-- ========================================
DO $$
BEGIN
    -- Full probability distribution for all classes
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_predictions' AND column_name='class_probabilities') THEN
        ALTER TABLE ff_predictions ADD COLUMN class_probabilities JSONB;
        COMMENT ON COLUMN ff_predictions.class_probabilities IS 'Full probability distribution: {"first": 0.75, "following": 0.20, "cover": 0.05}';
    END IF;

    -- Confidence (max probability)
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_predictions' AND column_name='prediction_confidence') THEN
        ALTER TABLE ff_predictions ADD COLUMN prediction_confidence DECIMAL(5,4);
        COMMENT ON COLUMN ff_predictions.prediction_confidence IS 'Confidence of prediction (max probability)';
    END IF;

    -- K-neighbors information
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_predictions' AND column_name='k_neighbors_used') THEN
        ALTER TABLE ff_predictions ADD COLUMN k_neighbors_used INTEGER;
        COMMENT ON COLUMN ff_predictions.k_neighbors_used IS 'Number of neighbors used';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_predictions' AND column_name='neighbor_page_ids') THEN
        ALTER TABLE ff_predictions ADD COLUMN neighbor_page_ids JSONB;
        COMMENT ON COLUMN ff_predictions.neighbor_page_ids IS 'IDs of K nearest neighbor pages';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_predictions' AND column_name='neighbor_distances') THEN
        ALTER TABLE ff_predictions ADD COLUMN neighbor_distances JSONB;
        COMMENT ON COLUMN ff_predictions.neighbor_distances IS 'Distances to K nearest neighbors';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_predictions' AND column_name='neighbor_labels') THEN
        ALTER TABLE ff_predictions ADD COLUMN neighbor_labels JSONB;
        COMMENT ON COLUMN ff_predictions.neighbor_labels IS 'Labels of K nearest neighbors';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ff_predictions' AND column_name='neighbor_weights') THEN
        ALTER TABLE ff_predictions ADD COLUMN neighbor_weights JSONB;
        COMMENT ON COLUMN ff_predictions.neighbor_weights IS 'Weights applied to K nearest neighbors';
    END IF;
END $$;


-- 3. Create indexes for new columns
-- ========================================
CREATE INDEX IF NOT EXISTS idx_ff_pred_confidence ON ff_predictions(prediction_confidence DESC);
CREATE INDEX IF NOT EXISTS idx_ff_pred_class_probs ON ff_predictions USING GIN(class_probabilities);
CREATE INDEX IF NOT EXISTS idx_ff_exp_n_classes ON ff_experiments(n_classes);
CREATE INDEX IF NOT EXISTS idx_ff_exp_weight_func ON ff_experiments(weight_function);


-- 4. Create helper view for low-confidence predictions
-- ========================================
CREATE OR REPLACE VIEW v_low_confidence_predictions AS
SELECT
    p.id,
    p.experiment_id,
    p.filename,
    p.actual_label,
    p.predicted_label,
    p.prediction_confidence,
    p.class_probabilities,
    p.is_correct,
    e.experiment_name,
    e.model_key
FROM ff_predictions p
JOIN ff_experiments e ON p.experiment_id = e.id
WHERE p.prediction_confidence IS NOT NULL
  AND p.prediction_confidence < 0.75
ORDER BY p.prediction_confidence ASC;

COMMENT ON VIEW v_low_confidence_predictions IS 'Predictions with confidence < 75% for manual review';


-- ========================================
-- MIGRATION COMPLETE
-- ========================================
-- Summary:
--   ✅ Extended ff_experiments with weighted KNN parameters
--   ✅ Extended ff_predictions with probability distributions
--   ✅ Added K-nearest neighbors tracking
--   ✅ Created indexes for performance
--   ✅ Created helper view for low-confidence predictions
--
-- No new tables created - only extended existing ones!
-- ========================================
