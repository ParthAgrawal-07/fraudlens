"""Synthetic IEEE-CIS-shaped data for tests and CI (no Kaggle download needed).

The fixture is *raw* CSV in the competition's own layout, so ``make data-fixture`` runs the
real pipeline (bronze, validation, silver, VERSION) end to end. It is synthetic: numbers
from it say nothing about real fraud. Patterns are planted on purpose so later stories have
something to find: fraud is more likely at night, on product ``C``, on mobile devices, for
larger amounts, and comes in short bursts on compromised cards.

Usage: ``python -m tests.fixtures.make_fixture [--rows 2000] [--seed 7] OUT_DIR``
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import polars.selectors as cs

DEFAULT_ROWS = 2_000
DAYS = 182
FIRST_ID = 2_987_000
PRODUCTS = ["W", "C", "R", "H", "S"]
PRODUCT_P = [0.70, 0.12, 0.07, 0.06, 0.05]
NETWORKS = ["visa", "mastercard", "american express", "discover"]
EMAILS = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "outlook.com"]
DEVICES = ["Windows", "iOS Device", "MacOS", "SM-G960U", "Trident/7.0"]


def build_raw_ieee(rows: int = DEFAULT_ROWS, seed: int = 7) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return ``(train_transaction, train_identity)`` frames with the raw column names."""
    rng = np.random.default_rng(seed)
    n_users = max(rows // 8, 10)
    user = rng.integers(0, n_users, rows)
    user_card1 = rng.integers(1_000, 18_400, n_users)
    user_addr1 = rng.choice(np.arange(100.0, 540.0), n_users)
    user_addr1[rng.random(n_users) < 0.1] = np.nan
    user_start_day = rng.integers(-400, 0, n_users)
    user_network = rng.choice(len(NETWORKS), n_users, p=[0.65, 0.3, 0.03, 0.02])
    user_debit = rng.random(n_users) < 0.75
    user_email = rng.choice(len(EMAILS), n_users)
    user_device = rng.choice(len(DEVICES), n_users)
    user_mobile = np.isin(user_device, [1, 3])
    compromised = rng.random(n_users) < 0.12

    seconds = np.sort(rng.integers(86_400, 86_400 * (DAYS + 1), rows))
    day = seconds // 86_400
    hour = (seconds % 86_400) // 3_600
    product = rng.choice(len(PRODUCTS), rows, p=PRODUCT_P)
    amount = np.round(rng.lognormal(3.9, 0.9, rows), 3)

    # fraud: a logistic score over the planted patterns, bursts on compromised cards
    night = (hour < 6).astype(float)
    logit = (
        -4.85
        + 1.1 * night
        + 1.0 * (product == 1)
        + 0.8 * user_mobile[user]
        + 0.6 * (amount > 150)
        + 2.2 * compromised[user]
    )
    is_fraud = (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    amount = np.where(is_fraud == 1, np.round(amount * rng.uniform(1.0, 2.5, rows), 3), amount)

    d1 = (day - user_start_day[user]).astype(float)
    d1[rng.random(rows) < 0.02] = np.nan
    card1 = user_card1[user]
    transactions = pl.DataFrame(
        {
            "TransactionID": np.arange(FIRST_ID, FIRST_ID + rows, dtype=np.int64),
            "isFraud": is_fraud,
            "TransactionDT": seconds.astype(np.int64),
            "TransactionAmt": amount,
            "ProductCD": [PRODUCTS[i] for i in product],
            "card1": card1.astype(np.int64),
            "card2": (card1 % 500 + 100).astype(float),
            "card3": np.full(rows, 150.0),
            "card4": [NETWORKS[user_network[u]] for u in user],
            "card5": (card1 % 120 + 100).astype(float),
            "card6": ["debit" if user_debit[u] else "credit" for u in user],
            "addr1": user_addr1[user],
            "addr2": np.where(np.isnan(user_addr1[user]), np.nan, 87.0),
            "dist1": np.where(rng.random(rows) < 0.6, np.nan, rng.exponential(30, rows).round()),
            "P_emaildomain": [EMAILS[user_email[u]] for u in user],
            "R_emaildomain": [None if rng.random() < 0.8 else EMAILS[user_email[u]] for u in user],
            "C1": rng.poisson(1.5, rows).astype(float),
            "C2": rng.poisson(1.5, rows).astype(float),
            "D1": d1,
            "D15": np.where(rng.random(rows) < 0.2, np.nan, d1),
            "M4": rng.choice(["M0", "M1", "M2"], rows).tolist(),
            "V1": np.where(rng.random(rows) < 0.5, np.nan, 1.0),
            "V258": rng.integers(0, 3, rows).astype(float),
        }
    )
    has_identity = (rng.random(rows) < 0.25) | user_mobile[user]
    idx = np.flatnonzero(has_identity)
    identity = pl.DataFrame(
        {
            "TransactionID": transactions["TransactionID"].to_numpy()[idx],
            "id_01": rng.choice([-5.0, 0.0, -10.0], idx.size),
            "id_02": rng.integers(1_000, 900_000, idx.size).astype(float),
            "id_12": rng.choice(["Found", "NotFound"], idx.size).tolist(),
            "id_31": rng.choice(
                ["chrome 63.0", "mobile safari 11.0", "edge 16.0"], idx.size
            ).tolist(),
            "DeviceType": ["mobile" if user_mobile[user[i]] else "desktop" for i in idx],
            "DeviceInfo": [
                None if rng.random() < 0.15 else DEVICES[user_device[user[i]]] for i in idx
            ],
        }
    )
    return transactions, identity


def build_raw_paysim(rows: int = 500, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    kinds = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    kind = rng.choice(len(kinds), rows)
    old = rng.uniform(0, 50_000, rows).round(2)
    amount = rng.uniform(1, 20_000, rows).round(2)
    fraud = ((kind == 4) | (kind == 1)) & (rng.random(rows) < 0.05)
    return pl.DataFrame(
        {
            "step": np.sort(rng.integers(1, 744, rows)).astype(np.int64),
            "type": [kinds[k] for k in kind],
            "amount": amount,
            "nameOrig": [f"C{n}" for n in rng.integers(1e8, 2e9, rows)],
            "oldbalanceOrg": old,
            "newbalanceOrig": np.maximum(old - amount, 0),
            "nameDest": [f"M{n}" for n in rng.integers(1e8, 2e9, rows)],
            "oldbalanceDest": np.zeros(rows),
            "newbalanceDest": np.zeros(rows),
            "isFraud": fraud.astype(np.int64),
            "isFlaggedFraud": np.zeros(rows, dtype=np.int64),
        }
    )


def build_silver_fixture(rows: int = DEFAULT_ROWS, seed: int = 7) -> pl.DataFrame:
    """The synthetic sample in the silver schema, built by the real IEEE-CIS transform."""
    from fraudlens.core.datasets.ieee_cis import IDENTITY, TRANSACTION, IeeeCisSpec  # noqa: PLC0415

    transactions, identity = build_raw_ieee(rows, seed)
    tables = {
        TRANSACTION: transactions.lazy().with_columns(cs.float().fill_nan(None)),
        IDENTITY: identity.lazy(),
    }
    return IeeeCisSpec().to_silver(tables).collect()


def write_raw_ieee(directory: Path, rows: int = DEFAULT_ROWS, seed: int = 7) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    transactions, identity = build_raw_ieee(rows, seed)
    for frame, name in ((transactions, "train_transaction.csv"), (identity, "train_identity.csv")):
        # missing values are empty cells, as in the Kaggle files
        frame.with_columns(cs.float().fill_nan(None)).write_csv(directory / name)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    write_raw_ieee(args.out_dir, args.rows, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
