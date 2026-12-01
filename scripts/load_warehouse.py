"""Score the modelled loan window with the committed champion and load it into PostgreSQL.

The target table must exist (sql/schema.sql; docker-compose's postgres service applies
it on first start). Connection: settings.database_url, overridable with
CREDIT_RISK_DATABASE_URL.
"""

import argparse
import logging
import time

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from credit_risk.config import settings
from credit_risk.warehouse import build_scored_loans, load_scored_loans

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load scored loans into the warehouse.")
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(settings.raw_data_path),
        help="Path to raw loan.csv.",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=settings.database_url,
        help="SQLAlchemy URL of the warehouse (default: settings.database_url).",
    )
    return parser.parse_args(argv)


def run(data_path: str, database_url: str) -> int:
    """Build the scored-loan frame and load it into the warehouse.

    Args:
        data_path: Path to the raw loan.csv.
        database_url: SQLAlchemy URL of the warehouse.

    Returns:
        The number of rows loaded.
    """
    started = time.perf_counter()
    scored = build_scored_loans(data_path)
    logger.info("Built %d scored rows in %.0fs", len(scored), time.perf_counter() - started)

    engine = create_engine(database_url)
    logger.info("Loading into %s", make_url(database_url).render_as_string(hide_password=True))
    try:
        n_rows = load_scored_loans(scored, engine)
    finally:
        engine.dispose()
    logger.info("Rows by split: %s", scored["split"].value_counts().to_dict())
    logger.info("Done in %.0fs", time.perf_counter() - started)
    return n_rows


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(data_path=args.data_path, database_url=args.database_url)


if __name__ == "__main__":
    main()
