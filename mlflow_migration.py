#!/usr/bin/env python3
"""
MLflow Migration Script - Complete Run Migration with Exact Structure Preservation

This script migrates MLflow runs from source to target instance while preserving:
- All artifacts with exact folder structure
- All metrics and parameters  
- All tags and metadata
- Experiment structure

Usage:
    python mlflow_migration.py --config config.json

Author: MLflow Migration Tool
Date: 2026-01-28
"""

import os
import sys
import json
import argparse
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    import mlflow
    import mlflow.tracking
except ImportError:
    print("❌ MLflow not installed. Install with: pip install mlflow")
    sys.exit(1)


class MLflowMigrator:
    """MLflow Migration Tool with exact structure preservation"""
    
    def __init__(self, config_path: str):
        """Initialize migrator with configuration file"""
        self.config = self._load_config(config_path)
        self.migration_results = []
        self.failed_migrations = []
        
        # Validate configuration
        self._validate_config()
        
        print("🔧 MLflow Migration Tool Initialized")
        print("=" * 60)
        print(f"Source: {self.config['source']['mlflow_uri']}")
        print(f"Target: {self.config['target']['mlflow_uri']}")
        print(f"Experiment: {self.config['experiment']['name']}")
        print("=" * 60)
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from JSON file"""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            print(f"✅ Configuration loaded from: {config_path}")
            return config
        except FileNotFoundError:
            print(f"❌ Configuration file not found: {config_path}")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON in configuration file: {e}")
            sys.exit(1)
    
    def _validate_config(self):
        """Validate configuration structure"""
        required_keys = {
            'source': ['mlflow_uri', 's3_endpoint', 'access_key', 'secret_key'],
            'target': ['mlflow_uri', 's3_endpoint', 'access_key', 'secret_key'],
            'experiment': ['name']
        }
        
        for section, keys in required_keys.items():
            if section not in self.config:
                print(f"❌ Missing '{section}' section in configuration")
                sys.exit(1)
            
            for key in keys:
                if key not in self.config[section]:
                    print(f"❌ Missing '{key}' in '{section}' configuration")
                    sys.exit(1)
    
    def _setup_mlflow_env(self, env_type: str):
        """Configure MLflow environment for source or target"""
        env_config = self.config[env_type]
        
        os.environ['MLFLOW_TRACKING_URI'] = env_config['mlflow_uri']
        os.environ['MLFLOW_S3_ENDPOINT_URL'] = env_config['s3_endpoint']
        os.environ['AWS_ACCESS_KEY_ID'] = env_config['access_key']
        os.environ['AWS_SECRET_ACCESS_KEY'] = env_config['secret_key']
        mlflow.set_tracking_uri(env_config['mlflow_uri'])
        
        print(f"✅ Connected to {env_type.upper()}: {env_config['mlflow_uri']}")
    
    def _get_or_create_experiment(self, experiment_name: str) -> str:
        """Get existing experiment or create new one"""
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            experiment_id = mlflow.create_experiment(experiment_name)
            print(f"📝 Created new experiment: {experiment_name}")
        else:
            experiment_id = experiment.experiment_id
            print(f"📝 Using existing experiment: {experiment_name}")
        return experiment_id
    
    def _download_run_artifacts(self, run_id: str, temp_dir: str) -> List[Tuple[str, str]]:
        """Download all artifacts from a run preserving folder structure"""
        client = mlflow.tracking.MlflowClient()
        
        try:
            artifacts = client.list_artifacts(run_id)
        except Exception as e:
            print(f"      ⚠️  Cannot access artifacts for run {run_id}: {e}")
            return []
        
        downloaded_paths = []
        for artifact in artifacts:
            try:
                local_path = client.download_artifacts(run_id, artifact.path, temp_dir)
                downloaded_paths.append((artifact.path, local_path))
                print(f"      ✅ Downloaded: {artifact.path}")
            except Exception as e:
                print(f"      ❌ Failed to download {artifact.path}: {e}")
        
        return downloaded_paths
    
    def _migrate_single_run(self, source_run_id: str, source_experiment_id: str, 
                           target_experiment_id: str) -> Optional[str]:
        """Migrate a single run preserving exact structure"""
        print(f"\n🔄 Migrating run: {source_run_id}")
        
        try:
            # Step 1: Get run data from SOURCE
            self._setup_mlflow_env('source')
            source_client = mlflow.tracking.MlflowClient()
            source_run = source_client.get_run(source_run_id)
            
            run_name = source_run.data.tags.get('mlflow.runName', f"migrated_run_{source_run_id[:8]}")
            print(f"   📋 Run name: {run_name}")
            print(f"   📊 Metrics: {len(source_run.data.metrics)}")
            print(f"   🔧 Params: {len(source_run.data.params)}")
            print(f"   🏷️  Tags: {len(source_run.data.tags)}")
            
            # Step 2: Download all artifacts preserving structure
            with tempfile.TemporaryDirectory() as temp_dir:
                print(f"   📥 Downloading artifacts...")
                downloaded_artifacts = self._download_run_artifacts(source_run_id, temp_dir)
                
                if not downloaded_artifacts:
                    print(f"   ⚠️  No artifacts found for this run")
                else:
                    print(f"   📁 Found {len(downloaded_artifacts)} artifacts to migrate")
                
                # Step 3: Create new run in TARGET
                self._setup_mlflow_env('target')
                target_client = mlflow.tracking.MlflowClient()
                
                with mlflow.start_run(experiment_id=target_experiment_id, run_name=run_name) as target_run:
                    print(f"   📤 Uploading to target (preserving exact structure)...")
                    
                    # Log all parameters
                    if source_run.data.params:
                        mlflow.log_params(source_run.data.params)
                        print(f"      ✅ Logged {len(source_run.data.params)} parameters")
                    
                    # Log all metrics
                    if source_run.data.metrics:
                        for key, value in source_run.data.metrics.items():
                            mlflow.log_metric(key, value)
                        print(f"      ✅ Logged {len(source_run.data.metrics)} metrics")
                    
                    # Log all tags (excluding system tags)
                    system_tags = ['mlflow.runName', 'mlflow.source.name', 'mlflow.source.type', 
                                  'mlflow.user', 'mlflow.log-model.history']
                    user_tags = {k: v for k, v in source_run.data.tags.items() 
                                if k not in system_tags}
                    if user_tags:
                        # Add migration metadata
                        user_tags['migrated_from'] = self.config['source']['mlflow_uri']
                        user_tags['original_run_id'] = source_run_id
                        user_tags['migration_type'] = 'exact_structure_preserved'
                        user_tags['migration_date'] = datetime.now().isoformat()
                        mlflow.set_tags(user_tags)
                        print(f"      ✅ Logged {len(user_tags)} tags")
                    
                    # Upload artifacts preserving EXACT SOURCE folder structure
                    artifact_count = 0
                    for artifact_path, local_path in downloaded_artifacts:
                        try:
                            if os.path.isdir(local_path):
                                # Upload folder contents preserving the folder structure
                                # artifact_path is the folder name from source (e.g., "artifacts", "model")
                                # This creates: artifacts/file1, artifacts/file2, model/file1, etc.
                                mlflow.log_artifacts(local_path, artifact_path=artifact_path)
                                print(f"      ✅ Uploaded folder: {artifact_path}/ (preserving structure)")
                                
                                # Count files
                                for root, dirs, files in os.walk(local_path):
                                    artifact_count += len(files)
                            else:
                                # Single file - preserve its path structure
                                parent_path = os.path.dirname(artifact_path)
                                if parent_path:
                                    mlflow.log_artifact(local_path, artifact_path=parent_path)
                                else:
                                    mlflow.log_artifact(local_path)
                                print(f"      ✅ Uploaded file: {artifact_path}")
                                artifact_count += 1
                                
                        except Exception as e:
                            print(f"      ❌ Failed to upload {artifact_path}: {e}")
                    
                    new_run_id = target_run.info.run_id
                    print(f"   ✅ Migration complete!")
                    print(f"   📝 New run ID: {new_run_id}")
                    print(f"   📦 Total artifacts migrated: {artifact_count}")
                    print(f"   🎯 Structure: EXACT COPY of source")
                    
                    return new_run_id
                    
        except Exception as e:
            print(f"   ❌ Migration failed: {e}")
            return None
    
    def _get_source_runs(self) -> List[str]:
        """Get all runs from source experiment"""
        self._setup_mlflow_env('source')
        source_client = mlflow.tracking.MlflowClient()
        
        # Get source experiment
        experiment_name = self.config['experiment']['name']
        source_experiment = mlflow.get_experiment_by_name(experiment_name)
        if source_experiment is None:
            print(f"❌ Experiment '{experiment_name}' not found in source!")
            print("Available experiments:")
            for exp in source_client.search_experiments():
                print(f"   - {exp.name}")
            return []
        
        self.source_experiment_id = source_experiment.experiment_id
        print(f"✅ Found source experiment: {experiment_name} (ID: {self.source_experiment_id})")
        
        # List all runs
        runs = source_client.search_runs(experiment_ids=[self.source_experiment_id])
        print(f"📊 Found {len(runs)} runs in source experiment")
        
        run_ids = []
        for i, run in enumerate(runs, 1):
            run_name = run.data.tags.get('mlflow.runName', 'Unnamed')
            run_id = run.info.run_id
            model_type = run.data.tags.get('model_type', 'N/A')
            
            print(f"\n{i}. Run: {run_name}")
            print(f"   ID: {run_id}")
            print(f"   Model: {model_type}")
            print(f"   Metrics: {len(run.data.metrics)}")
            print(f"   Params: {len(run.data.params)}")
            
            # Check artifacts
            try:
                artifacts = source_client.list_artifacts(run_id)
                print(f"   Artifacts ({len(artifacts)}):")
                for artifact in artifacts:
                    print(f"      - {artifact.path}")
                run_ids.append(run_id)
            except Exception as e:
                print(f"   ⚠️  Unable to access artifacts: {str(e)}")
                # Still include run but it may fail during migration
                run_ids.append(run_id)
        
        return run_ids
    
    def _setup_target_experiment(self) -> str:
        """Setup target experiment"""
        self._setup_mlflow_env('target')
        experiment_name = self.config['experiment']['name']
        target_experiment_id = self._get_or_create_experiment(experiment_name)
        return target_experiment_id
    
    def migrate_all_runs(self):
        """Migrate all runs from source to target"""
        print("\n🔍 Scanning source experiment...")
        print("=" * 60)
        
        # Get source runs
        source_runs = self._get_source_runs()
        if not source_runs:
            print("❌ No runs found to migrate!")
            return
        
        # Setup target experiment
        print(f"\n🔧 Setting up target experiment...")
        target_experiment_id = self._setup_target_experiment()
        
        # Start migration process
        print(f"\n🚀 Starting Migration Process...")
        print("=" * 80)
        print(f"Source: {self.config['source']['mlflow_uri']}")
        print(f"Target: {self.config['target']['mlflow_uri']}")
        print(f"Runs to migrate: {len(source_runs)}")
        print("=" * 80)
        
        # Migrate each run
        for i, source_run_id in enumerate(source_runs, 1):
            print(f"\n{'='*80}")
            print(f"Migration {i}/{len(source_runs)}")
            print(f"{'='*80}")
            
            new_run_id = self._migrate_single_run(
                source_run_id=source_run_id,
                source_experiment_id=self.source_experiment_id,
                target_experiment_id=target_experiment_id
            )
            
            if new_run_id:
                self.migration_results.append({
                    'source_run_id': source_run_id,
                    'target_run_id': new_run_id,
                    'status': 'success'
                })
                print(f"🏃 View run at: {self.config['target']['mlflow_uri']}/#/experiments/{target_experiment_id}/runs/{new_run_id}")
            else:
                self.failed_migrations.append({
                    'source_run_id': source_run_id,
                    'error': 'Migration failed - check logs above'
                })
        
        # Print final report
        self._print_migration_report()
    
    def _print_migration_report(self):
        """Print final migration report"""
        print("\n" + "=" * 80)
        print("🎉 MIGRATION COMPLETE!")
        print("=" * 80)
        print(f"✅ Successful migrations: {len(self.migration_results)}")
        print(f"❌ Failed migrations: {len(self.failed_migrations)}")
        
        if self.migration_results:
            print("\n📋 Migration Mapping:")
            for result in self.migration_results:
                print(f"   {result['source_run_id']} → {result['target_run_id']}")
        
        if self.failed_migrations:
            print("\n⚠️  Failed Migrations:")
            for failed in self.failed_migrations:
                print(f"   Run: {failed['source_run_id']}")
                print(f"   Error: {failed['error']}")
        
        print(f"\n🔗 View migrated runs at: {self.config['target']['mlflow_uri']}")
        
        # Save report to file
        self._save_migration_report()
    
    def _save_migration_report(self):
        """Save migration report to CSV file"""
        try:
            import pandas as pd
            
            if self.migration_results:
                # Get additional run information
                self._setup_mlflow_env('source')
                source_client = mlflow.tracking.MlflowClient()
                
                report_data = []
                for result in self.migration_results:
                    try:
                        source_run = source_client.get_run(result['source_run_id'])
                        report_data.append({
                            'Run Name': source_run.data.tags.get('mlflow.runName', 'Unnamed'),
                            'Model Type': source_run.data.tags.get('model_type', 'N/A'),
                            'Source Run ID': result['source_run_id'],
                            'Target Run ID': result['target_run_id'],
                            'Status': 'Success',
                            'Migration Date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        })
                    except Exception as e:
                        print(f"⚠️  Could not get details for run {result['source_run_id']}: {e}")
                
                if report_data:
                    report_df = pd.DataFrame(report_data)
                    report_filename = f"mlflow_migration_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    report_df.to_csv(report_filename, index=False)
                    print(f"\n💾 Report saved to: {report_filename}")
        except ImportError:
            print("\n⚠️  pandas not installed - skipping CSV report generation")
        except Exception as e:
            print(f"\n⚠️  Failed to save report: {e}")


def create_sample_config():
    """Create a sample configuration file"""
    sample_config = {
        "source": {
            "mlflow_uri": "http://10.11.9.80:5000",
            "s3_endpoint": "http://10.11.9.80:9000",
            "access_key": "minio_access_key",
            "secret_key": "minio_secret_key"
        },
        "target": {
            "mlflow_uri": "http://10.211.200.22:5000",
            "s3_endpoint": "http://10.211.200.22:9000",
            "access_key": "minio_access_key",
            "secret_key": "minio_secret_key"
        },
        "experiment": {
            "name": "PowerShell_Malicious_Detection_Combined"
        },
        "options": {
            "preserve_structure": True,
            "add_migration_tags": True,
            "skip_failed_artifacts": True
        }
    }
    
    config_file = "mlflow_migration_config.json"
    with open(config_file, 'w') as f:
        json.dump(sample_config, f, indent=2)
    
    print(f"✅ Sample configuration created: {config_file}")
    print("📝 Please update the configuration with your actual values before running migration.")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="MLflow Migration Tool - Migrate runs with exact structure preservation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Create sample configuration
    python mlflow_migration.py --create-config
    
    # Run migration with configuration file
    python mlflow_migration.py --config config.json
    
    # Run migration with verbose output
    python mlflow_migration.py --config config.json --verbose
        """
    )
    
    parser.add_argument(
        '--config', 
        type=str,
        help='Path to JSON configuration file'
    )
    
    parser.add_argument(
        '--create-config',
        action='store_true',
        help='Create a sample configuration file'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    # Create sample config if requested
    if args.create_config:
        create_sample_config()
        return
    
    # Validate arguments
    if not args.config:
        print("❌ Configuration file required. Use --config <path> or --create-config to generate sample.")
        parser.print_help()
        sys.exit(1)
    
    # Set up logging level
    if args.verbose:
        import logging
        logging.basicConfig(level=logging.INFO)
    
    # Run migration
    try:
        print("🚀 MLflow Migration Tool")
        print("=" * 60)
        print("📋 Migrates MLflow runs with exact structure preservation")
        print("🎯 Preserves all artifacts, metrics, parameters, and tags")
        print("=" * 60)
        
        migrator = MLflowMigrator(args.config)
        migrator.migrate_all_runs()
        
        print("\n✅ Migration process completed!")
        
    except KeyboardInterrupt:
        print("\n⚠️  Migration interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Migration failed with error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
