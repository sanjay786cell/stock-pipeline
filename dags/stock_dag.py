from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta
import sys

sys.path.insert(0, '/opt/airflow')

default_args = {
    'owner': 'sanjay',
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
    'email_on_failure': False,
}

with DAG(
    dag_id='stock_pipeline',
    description='Daily stock ingestion, transformation and ML prediction',
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule_interval='0 18 * * 1-5',
    catchup=False,
    tags=['stocks', 'ml', 'data-engineering'],
) as dag:

    def run_ingestion():
        from ingestion.ingest import run
        run()

    ingest_task = PythonOperator(
        task_id='ingest_stock_data',
        python_callable=run_ingestion,
    )

    spark_transform = BashOperator(
        task_id='spark_transform',
        bash_command='cd /opt/airflow && python spark/transform.py',
    )

    def run_training():
        from ml.train import run
        run()

    train_task = PythonOperator(
        task_id='train_ml_model',
        python_callable=run_training,
    )

    def run_verification():
        from sqlalchemy import create_engine
        import pandas as pd

        engine = create_engine("postgresql+psycopg2://airflow:airflow@postgres:5432/stocks")
        raw_count = pd.read_sql("SELECT COUNT(*) as c FROM raw.stock_prices", engine).iloc[0]['c']
        processed_count = pd.read_sql("SELECT COUNT(*) as c FROM processed.stock_features", engine).iloc[0]['c']
        pred_count = pd.read_sql("SELECT COUNT(*) as c FROM ml.predictions", engine).iloc[0]['c']
        metrics = pd.read_sql("SELECT * FROM ml.metrics", engine).iloc[0]

        print("=" * 50)
        print(f"  Raw rows        : {raw_count}")
        print(f"  Processed rows  : {processed_count}")
        print(f"  Predictions     : {pred_count}")
        print(f"  Accuracy        : {metrics['accuracy']:.4f}")
        print(f"  F1 Score        : {metrics['f1']:.4f}")
        print("=" * 50)
        print("✅ Pipeline verified successfully!")

    verify_task = PythonOperator(
        task_id='verify_results',
        python_callable=run_verification,
    )

    ingest_task >> spark_transform >> train_task >> verify_task
