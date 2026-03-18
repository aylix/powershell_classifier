# pylint: disable=missing-module-docstring
# pylint: disable=missing-class-docstring

import mlflow
import uuid
import json
import anxprocessor
import os
import logging
import traceback
import sys
import joblib
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any, Tuple, List
from malicious_classifier import MaliciousTextClassifier


def extract_nested_field(data, field_path):
    """
    Extract a nested field from a dictionary using dot notation.
    
    Args:
        data (dict): The dictionary to extract from
        field_path (str): Dot-separated path to the field (e.g., "event.taxonomy.External.Access.object.Process.Script.content")
    
    Returns:
        The value at the specified path, or None if not found
    """
    if not field_path or not isinstance(data, dict):
        return None
    
    keys = field_path.split('.')
    current = data
    
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return None
    
    return current


class MaliciousScriptClassifier(
    anxprocessor.KafkaProducerMixin,
    anxprocessor.KafkaConsumerMixin,
    anxprocessor.BaseProcessor,
):

    def _get_nested_keys(self, data, prefix="", max_depth=5):
        """
        Get all nested keys in a dictionary for debugging purposes.
        """
        if max_depth <= 0:
            return []
        
        keys = []
        if isinstance(data, dict):
            for key, value in data.items():
                current_path = f"{prefix}.{key}" if prefix else key
                keys.append(current_path)
                if isinstance(value, dict):
                    keys.extend(self._get_nested_keys(value, current_path, max_depth - 1))
        return keys[:20]  # Limit to first 20 keys to avoid spam

    def prepareConfigSchema(self):
        """
        Configure the processor schema with all necessary options.
        """
        # Input/Processing Configuration
        self.config.builder.addOption("input.settings.text_field", "string", description="field containing text to classify", required=True, default="text")
        self.config.builder.addOption("input.settings.confidence_threshold", "number", description="confidence threshold for classification (0.0-1.0)", default=0.7)
        self.config.builder.addOption("input.settings.ensemble_strategy", "string", description="ensemble strategy: 'majority_vote', 'unanimous', 'average_probability'", default="majority_vote")
        self.config.builder.addOption("input.settings.malicious_threshold", "number", description="malicious probability threshold (0.0-1.0)", default=0.5)
        
        # MLflow Configuration
        self.config.builder.addOption("input.settings.mlflow.experiment_name", "string", description="MLflow experiment name", default="maliciousScriptClassification")
        self.config.builder.addOption("input.settings.mlflow.S3_ENDPOINT_URL", "string", description="S3_ENDPOINT_URL", default="http://10.11.9.81:9000")
        self.config.builder.addOption("input.settings.mlflow.MINIO_ACCESS_KEY_ID", "string", description="MINIO_ACCESS_KEY_ID", default="minio_access_key")
        self.config.builder.addOption("input.settings.mlflow.MINIO_SECRET_ACCESS_KEY", "string", description="MINIO_SECRET_ACCESS_KEY", default="minio_secret_key")
        self.config.builder.addOption("input.settings.mlflow.MLFLOW_TRACKING_URI", "string", description="MLFLOW_TRACKING_URI", default="http://10.11.9.81:5000")
        self.config.builder.addOption("input.settings.mlflow.model_name", "string", description="model name for saving/loading", default="malicious_script_classifier")
        
        # Model Run IDs Configuration
        self.config.builder.addOption("input.settings.mlflow.run_ids.logistic_regression", "string", description="MLflow run ID for logistic regression model", default="086aff5086ad40e3be2684d3dc7bc490")
        self.config.builder.addOption("input.settings.mlflow.run_ids.random_forest", "string", description="MLflow run ID for random forest model", default="a8a0fac682be4a86bde192afd9469e30")
        self.config.builder.addOption("input.settings.mlflow.run_ids.svm", "string", description="MLflow run ID for SVM model", default="500d40c8782e44c983dac7d525dcc2cd")
        
        # Model Configuration
        self.config.builder.addOption("input.settings.model.local_model_path", "string", description="local path to model directory", default="./model")
        self.config.builder.addOption("input.settings.model.auto_upload", "boolean", description="automatically upload local model to MLflow", default=True)
        self.config.builder.addOption("input.settings.model.prefer_mlflow", "boolean", description="prefer MLflow model over local model", default=True)
        
        # DO NOT REMOVE:
        super().prepareConfigSchema()
        
    def get_or_create_singleton_run(self, experiment_name):
        """
        Get or create a singleton MLflow run for the experiment.
        """
        mlflow.set_tracking_uri(self.config.getOption("input.settings.mlflow.MLFLOW_TRACKING_URI"))

        experiment = mlflow.get_experiment_by_name(experiment_name)
        if not experiment:
            self.logger.info(f" MLflow experiment '{experiment_name}' does not exist. Creating new experiment...")
            experiment_id = mlflow.create_experiment(experiment_name)
            experiment = mlflow.get_experiment(experiment_id)
            self.logger.info(f" Successfully created MLflow experiment '{experiment_name}' with ID: {experiment_id}")
        else:
            self.logger.info(f" Using existing MLflow experiment '{experiment_name}' (ID: {experiment.experiment_id})")

        experiment_id = experiment.experiment_id

        # Search for existing runs
        runs = mlflow.search_runs(experiment_ids=[experiment_id])

        if not runs.empty:
            run_id = runs.iloc[0].run_id
            self.logger.info(f"Found existing singleton run with ID: {run_id}")
            return run_id, experiment_id

        # Create new run if none exists
        with mlflow.start_run(experiment_id=experiment_id) as run:
            run_id = run.info.run_id
            self.logger.info(f"Created new singleton run with ID: {run_id}")
            return run_id, experiment_id

    def setup_mlflow(self):
        """
        Configure MLflow settings and environment.
        """
        try:
            # Set MLflow tracking URI and environment variables
            mlflow.set_tracking_uri(self.config.getOption("input.settings.mlflow.MLFLOW_TRACKING_URI"))
            
            os.environ['MLFLOW_S3_ENDPOINT_URL'] = self.config.getOption("input.settings.mlflow.S3_ENDPOINT_URL")
            os.environ['AWS_ACCESS_KEY_ID'] = self.config.getOption("input.settings.mlflow.MINIO_ACCESS_KEY_ID")
            os.environ['AWS_SECRET_ACCESS_KEY'] = self.config.getOption("input.settings.mlflow.MINIO_SECRET_ACCESS_KEY")
            os.environ['MLFLOW_TRACKING_URI'] = self.config.getOption("input.settings.mlflow.MLFLOW_TRACKING_URI")
            
            return self.get_or_create_singleton_run(
                experiment_name=self.config.getOption("input.settings.mlflow.experiment_name")
            )
            
        except Exception as e:
            self.logger.error("Error occurred while setting up MLflow.")
            self.logger.error(f"Exception: {str(e)}")
            self.logger.error(traceback.format_exc())
            raise

    def upload_local_model_to_mlflow(self):
        """
        Upload the local model to MLflow.
        """
        try:
            local_model_path = self.config.getOption("input.settings.model.local_model_path")
            
            if not os.path.exists(local_model_path):
                self.logger.warning(f"Local model path not found: {local_model_path}")
                return False
                
            run_id, experiment_id = self.setup_mlflow()
            
            self.logger.info(f" Uploading local model from {local_model_path} to MLflow...")
            
            with mlflow.start_run(experiment_id=experiment_id, run_id=run_id):
                # Upload the entire model directory
                mlflow.log_artifacts(local_model_path, "model")
                
                # Log metadata from the local model
                metadata_path = os.path.join(local_model_path, "metadata.json")
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    
                    mlflow.log_param("model_type", metadata.get("model_type", "unknown"))
                    mlflow.log_param("timestamp", metadata.get("timestamp", datetime.now().isoformat()))
                    mlflow.log_param("source", "local_upload")
                
                # Log current configuration
                mlflow.log_param("processor_version", "1.0.0")
                mlflow.log_param("upload_timestamp", datetime.now().isoformat())
                
            self.logger.info(" Successfully uploaded local model to MLflow")
            return True
            
        except Exception as e:
            self.logger.error(f"Error uploading local model to MLflow: {str(e)}")
            self.logger.error(traceback.format_exc())
            return False

    def load_all_models_from_mlflow(self) -> Dict[str, Optional[Any]]:
        """
        Load all 3 classification models (complete pipelines) from MLflow.
        """
        models = {}
        model_types = ['logistic_regression', 'random_forest', 'svm']
        
        # Get run IDs from configuration
        run_ids = {
            'logistic_regression': self.config.getOption("input.settings.mlflow.run_ids.logistic_regression"),
            'random_forest': self.config.getOption("input.settings.mlflow.run_ids.random_forest"),
            'svm': self.config.getOption("input.settings.mlflow.run_ids.svm")
        }
        
        try:
            self.setup_mlflow()
            
            # Load each complete pipeline
            for model_type in model_types:
                run_id = run_ids[model_type]
                try:
                    self.logger.info(f" Loading {model_type.upper()} pipeline from MLflow (run_id: {run_id})...")
                    
                    # Load complete pipeline (vectorizer + classifier) using MLflow sklearn interface
                    model_uri = f"runs:/{run_id}/model"
                    pipeline = mlflow.sklearn.load_model(model_uri)
                    
                    models[model_type] = pipeline
                    self.logger.info(f" {model_type.upper()} pipeline loaded successfully")
                    
                except Exception as e:
                    self.logger.warning(f" Failed to load {model_type} model: {str(e)}")
                    self.logger.warning(f" Full error: {traceback.format_exc()}")
                    models[model_type] = None
            
            return models
            
        except Exception as e:
            self.logger.error(f"Error loading models from MLflow: {str(e)}")
            self.logger.error(traceback.format_exc())
            return {model_type: None for model_type in model_types}

    def check_malicious_patterns(self, text: str) -> Dict[str, Any]:
        """
        Check for obvious malicious patterns that should override ML predictions.
        """
        malicious_indicators = []
        confidence_boost = 0.0
        
        text_lower = text.lower()
        
        # Base64 + execution patterns (high risk)
        if 'frombase64string' in text_lower and 'invoke-expression' in text_lower:
            malicious_indicators.append("Base64 decoding + code execution")
            confidence_boost += 0.4
        
        # Individual dangerous patterns
        if 'invoke-expression' in text_lower:
            malicious_indicators.append("Dynamic code execution (Invoke-Expression)")
            confidence_boost += 0.2
            
        if 'frombase64string' in text_lower:
            malicious_indicators.append("Base64 decoding")
            confidence_boost += 0.15
            
        if any(pattern in text_lower for pattern in ['downloadstring', 'downloadfile', 'webrequest']):
            malicious_indicators.append("Web download commands")
            confidence_boost += 0.2
            
        if any(pattern in text_lower for pattern in ['bypass', 'unrestricted', 'executionpolicy']):
            malicious_indicators.append("Execution policy bypass")
            confidence_boost += 0.15
            
        return {
            'indicators': malicious_indicators,
            'confidence_boost': min(confidence_boost, 0.6),  # Cap at 60% boost
            'pattern_detected': len(malicious_indicators) > 0
        }

    def predict_with_ensemble(self, text: str) -> Dict[str, Any]:
        """
        Predict using all available models and create ensemble result.
        """
        results = {}
        individual_predictions = {}
        
        for model_type, model in self.classifiers.items():
            if model is not None:
                try:
                    # For MLflow wrapped models or sklearn pipelines
                    if hasattr(model, 'predict') and hasattr(model, 'predict_proba'):
                        # Direct prediction with text input
                        prediction_binary = model.predict([text])[0]
                        probabilities = model.predict_proba([text])[0]
                        
                        # Convert binary prediction to string
                        prediction_str = 'malicious' if prediction_binary == 1 else 'benign'
                        
                        # Extract probabilities (assuming binary classification)
                        if len(probabilities) == 2:
                            benign_prob = probabilities[0]
                            malicious_prob = probabilities[1] 
                        else:
                            # Fallback for single-class predictions
                            malicious_prob = probabilities[0] if prediction_binary == 1 else (1 - probabilities[0])
                            benign_prob = 1 - malicious_prob
                        
                        confidence = max(benign_prob, malicious_prob)
                        
                        result = {
                            'prediction': prediction_str,
                            'confidence': confidence,
                            'malicious_probability': malicious_prob,
                            'benign_probability': benign_prob
                        }
                    else:
                        # Fallback for custom MaliciousTextClassifier
                        result = model.predict_text(text, return_probabilities=True)
                    
                    # Force correct prediction based on probability
                    malicious_threshold = self.config.getOption("input.settings.malicious_threshold")
                    if result['malicious_probability'] >= malicious_threshold:
                        result['prediction'] = 'malicious'
                    else:
                        result['prediction'] = 'benign'
                    
                    individual_predictions[model_type] = result
                    self.logger.info(f" {model_type.upper()}: {result['prediction']} ({result['confidence']:.2%}) - Malicious: {result['malicious_probability']:.4f}")
                except Exception as e:
                    self.logger.warning(f" Error with {model_type} model: {str(e)}")
                    individual_predictions[model_type] = None
        
        if not individual_predictions or all(pred is None for pred in individual_predictions.values()):
            raise RuntimeError("No models available for prediction")
        
        # Calculate ensemble prediction
        valid_predictions = [pred for pred in individual_predictions.values() if pred is not None]
        
        # Get ensemble strategy and thresholds
        ensemble_strategy = self.config.getOption("input.settings.ensemble_strategy")
        malicious_threshold = self.config.getOption("input.settings.malicious_threshold")
        
        # Count votes based on individual predictions and probabilities
        malicious_votes = sum(1 for pred in valid_predictions if pred['prediction'] == 'malicious')
        total_votes = len(valid_predictions)
        
        # Average probabilities
        avg_malicious_prob = sum(pred['malicious_probability'] for pred in valid_predictions) / total_votes
        avg_benign_prob = sum(pred['benign_probability'] for pred in valid_predictions) / total_votes
        
        # Determine ensemble prediction based on strategy
        if ensemble_strategy == "majority_vote":
            # For majority vote: use majority rule, but handle single model case
            if total_votes == 1:
                # Single model: trust its prediction
                ensemble_prediction = valid_predictions[0]['prediction']
            else:
                # Multiple models: require majority (>= half)
                ensemble_prediction = "malicious" if malicious_votes >= (total_votes // 2 + 1) else "benign"
            voting_score = f"{malicious_votes}/{total_votes}"
        elif ensemble_strategy == "unanimous":
            # All models must agree on malicious
            ensemble_prediction = "malicious" if malicious_votes == total_votes else "benign"
            voting_score = f"{malicious_votes}/{total_votes}"
        else:  # average_probability
            # Use average malicious probability vs threshold
            ensemble_prediction = "malicious" if avg_malicious_prob > malicious_threshold else "benign"
            voting_score = f"avg_prob:{avg_malicious_prob:.4f}"
        
        ensemble_confidence = max(avg_malicious_prob, avg_benign_prob)
        
        # Create comprehensive result
        results = {
            'ensemble': {
                'prediction': ensemble_prediction,
                'confidence': ensemble_confidence,
                'malicious_probability': avg_malicious_prob,
                'benign_probability': avg_benign_prob,
                'voting_score': voting_score,
                'agreement': 'unanimous' if malicious_votes in [0, total_votes] else 'partial',
                'strategy': ensemble_strategy,
                'malicious_threshold': malicious_threshold
            },
            'individual_models': individual_predictions,
            'text_preview': text[:100] + "..." if len(text) > 100 else text,
            'models_used': [model_type for model_type, pred in individual_predictions.items() if pred is not None]
        }
        
        return results

    def load_local_model(self) -> Optional[MaliciousTextClassifier]:
        """
        Load the classification model from local directory.
        """
        try:
            local_model_path = self.config.getOption("input.settings.model.local_model_path")
            
            if not os.path.exists(local_model_path):
                self.logger.warning(f"Local model path not found: {local_model_path}")
                return None
                
            classifier = MaliciousTextClassifier(model_dir=local_model_path)
            classifier.load_model()
            
            self.logger.info(f"✅ Model loaded successfully from local path: {local_model_path}")
            return classifier
            
        except Exception as e:
            self.logger.error(f"Error loading local model: {str(e)}")
            self.logger.error(traceback.format_exc())
            return None
        """
        Load the classification model from local directory.
        """
        try:
            local_model_path = self.config.getOption("input.settings.model.local_model_path")
            
            if not os.path.exists(local_model_path):
                self.logger.warning(f"Local model path not found: {local_model_path}")
                return None
                
            classifier = MaliciousTextClassifier(model_dir=local_model_path)
            classifier.load_model()
            
            self.logger.info(f" Model loaded successfully from local path: {local_model_path}")
            return classifier
            
        except Exception as e:
            self.logger.error(f"Error loading local model: {str(e)}")
            self.logger.error(traceback.format_exc())
            return None

    def prepare(self):
        """
        Initialize the processor - load all models and set up MLflow.
        """
        try:
            super().prepare()
            
            self.logger.info(" Initializing Malicious Script Classifier with Ensemble Models...")
            
            # Initialize classifiers dictionary
            self.classifiers = {}
            
            # Set up MLflow
            self.setup_mlflow()
            
            # Load all models from MLflow
            self.logger.info("🔍 Loading all models from MLflow...")
            self.classifiers = self.load_all_models_from_mlflow()
            
            # Check if any models were loaded
            loaded_models = [model_type for model_type, classifier in self.classifiers.items() if classifier is not None]
            
            if not loaded_models:
                # Fallback to local model if available
                self.logger.warning(" No models loaded from MLflow. Trying local fallback...")
                local_classifier = self.load_local_model()
                if local_classifier:
                    self.classifiers['local_fallback'] = local_classifier
                    loaded_models = ['local_fallback']
                else:
                    self.logger.error(" No models could be loaded from either MLflow or local directory")
                    raise RuntimeError("No classification models available")
            
            self.logger.info(" Malicious Script Classifier initialized successfully")
            self.logger.info(f" Loaded models: {', '.join([m.upper() for m in loaded_models])}")
            self.logger.info(f" Monitoring field: {self.config.getOption('input.settings.text_field')}")
            self.logger.info(f" Kafka input topic: {self.config.getOption('input.default.kafka.topic')}")
            self.logger.info(f" Kafka output topic: {self.config.getOption('output.default.kafka.topic')}")
            self.logger.info(" Ready to process messages with ensemble prediction...")
            
        except Exception as e:
            self.logger.error("An error occurred during preparation.")
            self.logger.error(f"Error Type: {type(e).__name__}")
            self.logger.error(f"Error Message: {e}")
            self.logger.error("Traceback:", exc_info=True)
            raise

    def onDataProcess(self, message):
        """
        Process incoming Kafka messages and classify text.
        """
        try:
            doc = json.loads(message)
            
            # First check if this is a PowerShell script block event (event code 4104)
            event_code = extract_nested_field(doc, "event.code")
            #self.logger.info(f"🔍 Event code: '{event_code}' (type: {type(event_code).__name__})")
            """
            # Convert event_code to int for comparison (handle both string and int types)
           try:
                event_code_int = int(event_code) if event_code is not None else None
            except (ValueError, TypeError):
                event_code_int = None
            
            # Only process if event_code_int is one of the relevant PowerShell event IDs
            relevant_event_ids = [400, 403, 600, 800, 4103, 4104, 4105, 4106]
            if event_code_int not in relevant_event_ids:
                self.logger.info(f" Not a PowerShell script event (expected [400, 403, 600, 800, 4103, 4104, 4105, 4106], got {event_code_int}) - skipping")
                return  # Skip non-PowerShell script events silently
            """
 

            text_field = self.config.getOption("input.settings.text_field")
            text = extract_nested_field(doc, text_field)
            
            if not text:
                self.logger.info(f" Field '{text_field}' NOT FOUND - skipping message")
                return
            
            # Field found - show all details
            self.logger.info(f" FIELD FOUND: {text_field}")
            self.logger.info(f" Script content: {str(text)}")
            if len(str(text)) <= 50:
                self.logger.info(f" Content length: {len(str(text))} characters (too short, skipping further processing)")
                return
            self.logger.info(f" Content length: {len(str(text))} characters")
            
            # Classify the text with ensemble
            self.logger.info(" Running ensemble classification...")
            ensemble_result = self.predict_with_ensemble(text)
            
            # Extract ensemble information
            ensemble = ensemble_result["ensemble"]
            prediction = ensemble["prediction"]
            confidence = ensemble["confidence"]
            malicious_prob = ensemble["malicious_probability"]
            benign_prob = ensemble["benign_probability"]
            voting_score = ensemble["voting_score"]
            agreement = ensemble["agreement"]
            strategy = ensemble["strategy"]
            malicious_threshold = ensemble["malicious_threshold"]
            models_used = ensemble_result["models_used"]
            
            # Log detailed classification results
            self.logger.info("=" * 80)
            self.logger.info(" ENSEMBLE CLASSIFICATION RESULTS:")
            self.logger.info(f" Ensemble Prediction: {prediction.upper()}")
            self.logger.info(f" Ensemble Confidence: {confidence:.4f} ({confidence:.2%})")
            self.logger.info(f" Malicious probability: {malicious_prob:.4f} ({malicious_prob:.2%})")
            self.logger.info(f" Benign probability: {benign_prob:.4f} ({benign_prob:.2%})")
            self.logger.info(f" Voting score: {voting_score}")
            self.logger.info(f"Agreement: {agreement.upper()}")
            self.logger.info(f" Strategy: {strategy.upper()}")
            self.logger.info(f" Malicious threshold: {malicious_threshold:.2%}")
            self.logger.info(f" Models used: {', '.join([m.upper() for m in models_used])}")
            
            # Log individual model results
            self.logger.info(" Individual Model Results:")
            for model_type, result in ensemble_result["individual_models"].items():
                if result:
                    self.logger.info(f"  {model_type.upper()}: {result['prediction']} ({result['confidence']:.2%})")
                else:
                    self.logger.info(f"    {model_type.upper()}: Failed to predict")
            
            # Check confidence threshold
            confidence_threshold = self.config.getOption("input.settings.confidence_threshold")
            self.logger.info(f"⚖️ Confidence threshold: {confidence_threshold:.2%}")
            
            if confidence < confidence_threshold:
                self.logger.warning(f" LOW CONFIDENCE WARNING: {confidence:.2%} < {confidence_threshold:.2%}")
            else:
                self.logger.info(f" High confidence: {confidence:.2%} >= {confidence_threshold:.2%}")
            
            # Alert for malicious content
            if prediction == "malicious":
                self.logger.warning(" MALICIOUS SCRIPT DETECTED! ")
                self.logger.warning(f" ALERT: Confidence {confidence:.2%}")
            else:
                self.logger.info(" Script classified as BENIGN")
            
            self.logger.info("=" * 80)
            
            # Create output document with ensemble results
            output_doc = {}
            output_doc['source'] ="192.168.200.11"
            output_doc["malicious_classification"] = {
                "ensemble": {
                    "prediction": prediction,
                    "confidence": float(confidence),
                    "malicious_probability": float(malicious_prob),
                    "benign_probability": float(benign_prob),
                    "voting_score": voting_score,
                    "agreement": agreement,
                    "strategy": strategy,
                    "malicious_threshold": malicious_threshold,
                    "models_used": models_used
                },
                "individual_models": {
                    model_type: {
                        "prediction": result["prediction"],
                        "confidence": float(result["confidence"]),
                        "malicious_probability": float(result["malicious_probability"]),
                        "benign_probability": float(result["benign_probability"]),
                        "model_type": model_type,
                        "status": "success"
                    } if result else {
                        "error": "Model failed to predict",
                        "model_type": model_type,
                        "status": "failed"
                    }
                    for model_type, result in ensemble_result["individual_models"].items()
                },
                "text_preview": ensemble_result["text_preview"],
                "total_models_attempted": len(ensemble_result["individual_models"]),
                "successful_models": len(models_used)
            }
            output_doc["classified_field"] = text_field
            output_doc["processing_timestamp"] = datetime.now().isoformat()
            
            # Add detailed individual model summary for debugging
            individual_summary = []
            for model_type, result in ensemble_result["individual_models"].items():
                if result:
                    individual_summary.append({
                        "model": model_type,
                        "prediction": result["prediction"],
                        "malicious_prob": f"{result['malicious_probability']:.4f}",
                        "benign_prob": f"{result['benign_probability']:.4f}",
                        "confidence": f"{result['confidence']:.4f}"
                    })
            
            output_doc["individual_model_summary"] = individual_summary
            
            # Add parent_uuid from the source message's uuid field
            parent_uuid = extract_nested_field(doc, "uuid")
            if parent_uuid:
                output_doc["parent_uuid"] = parent_uuid
            
            if confidence < confidence_threshold:
                output_doc["malicious_classification"]["low_confidence_warning"] = True
            
            if prediction == "malicious":
                output_doc["malicious_classification"]["alert"] = True
            
            # Log individual model probabilities in Kafka output for verification
            self.logger.info(" INDIVIDUAL MODEL PROBABILITIES IN KAFKA OUTPUT:")
            for model_type, result in ensemble_result["individual_models"].items():
                if result:
                    self.logger.info(f"    {model_type.upper()}: Malicious={result['malicious_probability']:.4f}, Benign={result['benign_probability']:.4f}, Confidence={result['confidence']:.4f}")
                else:
                    self.logger.info(f"    {model_type.upper()}: Failed to predict")
            
            result = json.dumps(output_doc)
            self.logger.info(f" Sending result to topic 'anomaly-process' (size: {len(result)} chars)")
            self.logger.info(f" Output contains individual_model_summary: {len(output_doc.get('individual_model_summary', []))} models")
            return result

        except json.decoder.JSONDecodeError as e:
            self.logger.error(" Error decoding JSON from Kafka record")
            self.logger.error(f" Raw message: {message[:200]}...")
            self.logger.error(f" JSON Error: {e}")

        except Exception as e:
            self.logger.error(" Error occurred while processing message")
            self.logger.error(f" Error: {e}")
            self.logger.error(traceback.format_exc())

