import yfinance as yf
import pandas as pd
from sqlalchemy import create_engine, text
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DB_CONN = "postgresql+psycopg2://airflow:airflow@postgres:5432/stocks"

STOCKS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "NFLX", "JPM", "V"]

def get_engine():
    return create_engine(DB_CONN)

def setup_schema(engine):
    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS raw;"))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS raw.stock_prices (
                id          SERIAL PRIMARY KEY,
                ticker      VARCHAR(10) NOT NULL,
                date        DATE NOT NULL,
                open        FLOAT,
                high        FLOAT,
                low         FLOAT,
                close       FLOAT,
                volume      BIGINT,
                ingested_at TIMESTAMP DEFAULT NOW(),
                UNIQUE(ticker, date)
            );
        """))
    logger.info("Schema and table ready.")

def fetch_stock_data(ticker, days=365):
    end = datetime.today()
    start = end - timedelta(days=days)
    logger.info(f"Fetching {ticker} from {start.date()} to {end.date()}")

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if df.empty:
        logger.warning(f"No data returned for {ticker}")
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    df['ticker'] = ticker
    df['date'] = pd.to_datetime(df['date']).dt.date
    df = df[['ticker', 'date', 'open', 'high', 'low', 'close', 'volume']]
    df = df.dropna()
    return df

def save_to_postgres(df, engine):
    if df.empty:
        return
    with engine.begin() as conn:
        for _, row in df.iterrows():
            conn.execute(text("""
                INSERT INTO raw.stock_prices (ticker, date, open, high, low, close, volume)
                VALUES (:ticker, :date, :open, :high, :low, :close, :volume)
                ON CONFLICT (ticker, date) DO NOTHING;
            """), row.to_dict())
    logger.info(f"Saved {len(df)} rows for {df['ticker'].iloc[0]}")

def run():
    engine = get_engine()
    setup_schema(engine)
    for ticker in STOCKS:
        try:
            df = fetch_stock_data(ticker)
            save_to_postgres(df, engine)
        except Exception as e:
            logger.error(f"Failed for {ticker}: {e}")
    logger.info("Ingestion complete!")

if __name__ == "__main__":
    run()
