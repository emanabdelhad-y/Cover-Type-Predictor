# -*- coding: utf-8 -*-
"""
CSCE 360201 - Project Phase V: Backend API Server with CORS for Web
Forest Cover Type Prediction - Flask REST API + Online Learning + Web Support

This backend now supports:
- Cross-Origin Resource Sharing (CORS) for web access
- Remote server deployment
- Online learning with automatic retraining

Author: CSCE 360201 Project Team
Date: November 2025
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import logging
from datetime import datetime
import os
import json
import threading
import time

# =============================================================================
# Configuration
# =============================================================================

MODEL_PATH = "covertype_rf_full_pipeline.pkl"
ORIGINAL_DATA_PATH = "covertype_cleaned.csv"
FEEDBACK_LOG = "feedback_log.jsonl"
RETRAINING_THRESHOLD = 50
RETRAINING_INTERVAL = 3600

# Forest cover type labels
COVER_TYPE_LABELS = {
    1: "Spruce-Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood-Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz"
}

# Wilderness area mapping
WILDERNESS_AREAS = {
    "Rawah": 0,
    "Neota": 1,
    "Comanche": 2,
    "Cache": 3
}

# Soil type mapping (40 types)
SOIL_TYPES = {
    "Cathedral Family": 0,
    "Vanadium Family": 1,
    "Ratake Family": 2,
    "Vanadium-Ratake Complex": 3,
    "Ratake Family-Cryptic Complex": 4,
    "Gothic Family": 5,
    "Rogert Family": 6,
    "Typic Cryumbrepts": 7,
    "Typic Gelisols": 8,
    "Mollisol": 9,
    "Soil Type 10": 10, "Soil Type 11": 11, "Soil Type 12": 12,
    "Soil Type 13": 13, "Soil Type 14": 14, "Soil Type 15": 15,
    "Soil Type 16": 16, "Soil Type 17": 17, "Soil Type 18": 18,
    "Soil Type 19": 19, "Soil Type 20": 20, "Soil Type 21": 21,
    "Soil Type 22": 22, "Soil Type 23": 23, "Soil Type 24": 24,
    "Soil Type 25": 25, "Soil Type 26": 26, "Soil Type 27": 27,
    "Soil Type 28": 28, "Soil Type 29": 29, "Soil Type 30": 30,
    "Soil Type 31": 31, "Soil Type 32": 32, "Soil Type 33": 33,
    "Soil Type 34": 34, "Soil Type 35": 35, "Soil Type 36": 36,
    "Soil Type 37": 37, "Soil Type 38": 38, "Soil Type 39": 39
}

# =============================================================================
# Flask App Setup with CORS
# =============================================================================

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Enable CORS for web access
CORS(app, resources={
    r"/*": {
        "origins": "*",
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global state
pipeline = None
last_feedback_count = 0
last_retraining_time = datetime.now()

# =============================================================================
# Model Loading
# =============================================================================

def load_model():
    """Load the trained model pipeline."""
    global pipeline
    logger.info("Loading trained model pipeline...")
    try:
        pipeline = joblib.load(MODEL_PATH)
        logger.info(f"✓ Model loaded successfully from {MODEL_PATH}")
    except FileNotFoundError:
        logger.error(f"✗ Model file not found: {MODEL_PATH}")
        raise
    except Exception as e:
        logger.error(f"✗ Failed to load model: {e}")
        raise

load_model()

# =============================================================================
# Online Learning Functions
# =============================================================================

def get_feedback_count():
    """Get number of feedback samples logged."""
    if not os.path.exists(FEEDBACK_LOG):
        return 0
    count = 0
    with open(FEEDBACK_LOG, 'r') as f:
        count = sum(1 for line in f)
    return count

def build_feature_vector_from_dict(data_dict):
    """Convert human-friendly input into 53-feature vector."""
    continuous_cols = [
        'Elevation', 'Slope', 'Aspect_sin', 'Aspect_cos',
        'Horizontal_Distance_To_Hydrology',
        'Vertical_Distance_To_Hydrology',
        'Horizontal_Distance_To_Roadways',
        'Horizontal_Distance_To_Fire_Points',
        'Hillshade_Noon'
    ]
    
    binary_cols = (
        [f'Wilderness_Area_{i}' for i in range(4)] +
        [f'Soil_Type_{i}' for i in range(40)]
    )
    
    feature_dict = {}
    
    for col in continuous_cols:
        if col in data_dict:
            feature_dict[col] = data_dict[col]
        elif col.startswith('Aspect_'):
            pass
        else:
            raise ValueError(f"Missing continuous feature: {col}")
    
    # Handle Aspect -> Aspect_sin, Aspect_cos conversion
    if 'Aspect' in data_dict and 'Aspect_sin' not in feature_dict:
        aspect_deg = data_dict['Aspect']
        aspect_rad = np.deg2rad(aspect_deg)
        feature_dict['Aspect_sin'] = np.sin(aspect_rad)
        feature_dict['Aspect_cos'] = np.cos(aspect_rad)
    
    # Initialize binary features
    for col in binary_cols:
        feature_dict[col] = 0
    
    # Encode Wilderness_Area
    if 'Wilderness_Area' in data_dict:
        wilderness_name = data_dict['Wilderness_Area']
        if wilderness_name not in WILDERNESS_AREAS:
            raise ValueError(f"Unknown Wilderness Area: {wilderness_name}")
        wilderness_idx = WILDERNESS_AREAS[wilderness_name]
        feature_dict[f'Wilderness_Area_{wilderness_idx}'] = 1
    else:
        raise ValueError("Missing Wilderness_Area")
    
    # Encode Soil_Type
    if 'Soil_Type' in data_dict:
        soil_name = data_dict['Soil_Type']
        if soil_name not in SOIL_TYPES:
            raise ValueError(f"Unknown Soil Type: {soil_name}")
        soil_idx = SOIL_TYPES[soil_name]
        feature_dict[f'Soil_Type_{soil_idx}'] = 1
    else:
        raise ValueError("Missing Soil_Type")
    
    # Create dataframe
    all_features = continuous_cols + binary_cols
    feature_df = pd.DataFrame([feature_dict])
    feature_df = feature_df[all_features]
    
    return feature_df

def log_feedback(request_data, prediction, actual_label):
    """Log user feedback for online learning."""
    feedback_entry = {
        'timestamp': datetime.now().isoformat(),
        'request': request_data,
        'prediction': int(prediction),
        'actual_label': int(actual_label)
    }
    with open(FEEDBACK_LOG, 'a') as f:
        f.write(json.dumps(feedback_entry) + '\n')

def retrain_model_with_feedback():
    """Retrain model using original data + user feedback."""
    global pipeline, last_feedback_count
    
    logger.info("\n" + "="*80)
    logger.info("STARTING ONLINE LEARNING RETRAINING")
    logger.info("="*80)
    
    try:
        # Load original dataset
        logger.info(f"Loading original dataset: {ORIGINAL_DATA_PATH}")
        df_original = pd.read_csv(ORIGINAL_DATA_PATH)
        logger.info(f"✓ Original data: {df_original.shape[0]} samples")
        
        # Load feedback samples
        feedback_samples = []
        if os.path.exists(FEEDBACK_LOG):
            with open(FEEDBACK_LOG, 'r') as f:
                for line in f:
                    try:
                        feedback_samples.append(json.loads(line))
                    except:
                        pass
        
        logger.info(f"✓ Feedback samples collected: {len(feedback_samples)}")
        
        if feedback_samples:
            # Convert feedback to DataFrame
            feedback_data = []
            continuous_cols = [
                'Elevation', 'Slope', 'Aspect_sin', 'Aspect_cos',
                'Horizontal_Distance_To_Hydrology',
                'Vertical_Distance_To_Hydrology',
                'Horizontal_Distance_To_Roadways',
                'Horizontal_Distance_To_Fire_Points',
                'Hillshade_Noon'
            ]
            binary_cols = (
                [f'Wilderness_Area_{i}' for i in range(4)] +
                [f'Soil_Type_{i}' for i in range(40)]
            )
            
            for sample in feedback_samples:
                try:
                    features = build_feature_vector_from_dict(sample['request'])
                    features['Cover_Type'] = sample['actual_label']
                    feedback_data.append(features.iloc[0].to_dict())
                except:
                    pass
            
            if feedback_data:
                df_feedback = pd.DataFrame(feedback_data)
                logger.info(f"✓ Converted feedback to DataFrame: {df_feedback.shape}")
                
                # Combine datasets
                df_combined = pd.concat([df_original, df_feedback], ignore_index=True)
                logger.info(f"✓ Combined dataset: {df_combined.shape[0]} samples")
                
                # Prepare X, y
                X_combined = df_combined.drop(columns=['Cover_Type'])
                y_combined = df_combined['Cover_Type']
                
                # Retrain pipeline
                logger.info("  Retraining model with combined dataset...")
                pipeline.fit(X_combined, y_combined)
                
                # Save updated model
                joblib.dump(pipeline, MODEL_PATH, compress=3)
                logger.info(f"✓ Model saved to: {MODEL_PATH}")
                
                last_feedback_count = len(feedback_samples)
                logger.info(f"✓ Retraining complete! Model updated.")
                logger.info("="*80 + "\n")
            else:
                logger.warning("No valid feedback samples to retrain with")
        else:
            logger.info("No feedback samples yet. Skipping retraining.")
    
    except Exception as e:
        logger.error(f"✗ Error during retraining: {e}")

def periodic_retraining():
    """Periodically check if retraining is needed."""
    global last_feedback_count
    
    while True:
        try:
            time.sleep(RETRAINING_INTERVAL)
            current_count = get_feedback_count()
            
            if current_count - last_feedback_count >= RETRAINING_THRESHOLD:
                logger.info(f"\n✓ Feedback threshold reached ({current_count} samples)")
                retrain_model_with_feedback()
        except Exception as e:
            logger.error(f"Error in periodic retraining: {e}")

# Start retraining thread
retraining_thread = threading.Thread(target=periodic_retraining, daemon=True)
retraining_thread.start()
logger.info("✓ Online learning retraining thread started")

# =============================================================================
# Helper Functions
# =============================================================================

def build_feature_vector(data_dict):
    """Convert human-friendly JSON input into 53-feature vector."""
    return build_feature_vector_from_dict(data_dict)

# =============================================================================
# API Endpoints
# =============================================================================

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'model': 'Random Forest (Phase V with Online Learning)',
        'features': 53,
        'online_learning': True,
        'feedback_samples': get_feedback_count(),
        'timestamp': datetime.now().isoformat()
    }), 200

@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint."""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        logger.info(f"Prediction request: Elevation={data.get('Elevation')}")
        
        # Build feature vector
        X = build_feature_vector(data)
        
        # Make prediction
        y_pred = pipeline.predict(X)
        y_proba = pipeline.predict_proba(X)
        
        predicted_class = int(y_pred[0])
        predicted_label = COVER_TYPE_LABELS.get(predicted_class, "Unknown")
        confidence = float(y_proba[0][predicted_class - 1])
        
        # Get top 3 predictions
        proba_dict = {str(i+1): float(y_proba[0][i]) for i in range(7)}
        top3_indices = np.argsort(y_proba[0])[-3:][::-1]
        top3 = [
            {
                'class': int(idx + 1),
                'label': COVER_TYPE_LABELS.get(idx + 1, "Unknown"),
                'probability': float(y_proba[0][idx])
            }
            for idx in top3_indices
        ]
        
        response = {
            'success': True,
            'prediction': {
                'cover_type': predicted_class,
                'label': predicted_label,
                'confidence': confidence
            },
            'probabilities': proba_dict,
            'top_3': top3,
            'input_features': data
        }
        
        logger.info(f"✓ Prediction: {predicted_label} ({confidence:.1%})")
        
        return jsonify(response), 200
    
    except ValueError as e:
        logger.warning(f"Validation error: {str(e)}")
        return jsonify({'error': f'Invalid input: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

@app.route('/feedback', methods=['POST'])
def feedback():
    """Feedback endpoint for online learning."""
    try:
        data = request.get_json()
        
        if not data or 'actual_label' not in data:
            return jsonify({'error': 'Missing actual_label in feedback'}), 400
        
        prediction = data.get('prediction')
        actual_label = data.get('actual_label')
        request_features = data.get('request_features', {})
        
        if not (1 <= actual_label <= 7):
            return jsonify({'error': 'actual_label must be between 1 and 7'}), 400
        
        log_feedback(request_features, prediction, actual_label)
        
        current_count = get_feedback_count()
        next_retrain = RETRAINING_THRESHOLD - (current_count % RETRAINING_THRESHOLD)
        
        response = {
            'success': True,
            'message': f'Feedback logged: predicted {prediction}, actual {actual_label}',
            'feedback_id': datetime.now().isoformat(),
            'total_feedback': current_count,
            'samples_until_retrain': next_retrain
        }
        
        logger.info(f"✓ Feedback: Predicted {prediction}, Actual {actual_label}")
        
        return jsonify(response), 200
    
    except Exception as e:
        logger.error(f"Feedback error: {str(e)}")
        return jsonify({'error': f'Feedback error: {str(e)}'}), 500

@app.route('/info', methods=['GET'])
def info():
    """Get information about available features and cover types."""
    return jsonify({
        'cover_types': COVER_TYPE_LABELS,
        'wilderness_areas': WILDERNESS_AREAS,
        'soil_types': SOIL_TYPES,
        'continuous_features': [
            'Elevation', 'Slope', 'Aspect_sin', 'Aspect_cos',
            'Horizontal_Distance_To_Hydrology',
            'Vertical_Distance_To_Hydrology',
            'Horizontal_Distance_To_Roadways',
            'Horizontal_Distance_To_Fire_Points',
            'Hillshade_Noon'
        ],
        'binary_features_count': 44,
        'online_learning_enabled': True,
        'retraining_threshold': RETRAINING_THRESHOLD
    }), 200

@app.route('/retrain', methods=['POST'])
def manual_retrain():
    """Manual trigger for model retraining."""
    try:
        logger.info("Manual retraining requested by user")
        retrain_model_with_feedback()
        return jsonify({
            'success': True,
            'message': 'Model retraining completed',
            'timestamp': datetime.now().isoformat()
        }), 200
    except Exception as e:
        logger.error(f"Manual retrain error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def stats():
    """Get model and learning statistics."""
    return jsonify({
        'model_file': MODEL_PATH,
        'model_exists': os.path.exists(MODEL_PATH),
        'total_feedback': get_feedback_count(),
        'retraining_threshold': RETRAINING_THRESHOLD,
        'online_learning_enabled': True,
        'last_retraining': last_retraining_time.isoformat() if last_retraining_time else None
    }), 200

# =============================================================================
# Error Handlers
# =============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    logger.info("=" * 80)
    logger.info("FOREST COVER TYPE PREDICTION API SERVER")
    logger.info("WITH ONLINE LEARNING + CORS (Web Support)")
    logger.info("=" * 80)
    logger.info(f"Model: {MODEL_PATH}")
    logger.info(f"Online Learning: ENABLED")
    logger.info(f"CORS: ENABLED (accessible from any domain)")
    logger.info(f"Retraining Threshold: {RETRAINING_THRESHOLD} samples")
    logger.info(f"\nEndpoints:")
    logger.info(f"  - GET  /health       : Health check")
    logger.info(f"  - GET  /info         : Feature reference")
    logger.info(f"  - GET  /stats        : Statistics")
    logger.info(f"  - POST /predict      : Make prediction")
    logger.info(f"  - POST /feedback     : Submit feedback")
    logger.info(f"  - POST /retrain      : Manual retrain")
    logger.info("=" * 80)
    logger.info("Starting Flask server on http://0.0.0.0:5000")
    logger.info("Press CTRL+C to stop")
    logger.info("=" * 80)
    
    # Run Flask app (0.0.0.0 makes it accessible from any network)
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
