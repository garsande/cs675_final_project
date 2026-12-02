"""Run from the project root: python scripts/demo.py"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import run

if __name__ == '__main__':
    csv_path = Path('data/global_financial_markets_2000_Now.csv')
    if not csv_path.exists():
        raise SystemExit(f'Missing {csv_path}. Download Kaggle CSV and put it there.')
    run(str(csv_path))
