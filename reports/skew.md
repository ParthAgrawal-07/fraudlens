# Training-serving skew: PASS

5,000 rows replayed through the online engine and compared with the
offline engine on the same rows. Counts and new-entity flags must match exactly;
other features within 1e-06 (absolute, or relative for large values).

| Feature | Check | Mismatches | Max abs difference |
|---|---|---:|---:|
| user_txn_count_1h | exact | 0 | 0 |
| user_txn_count_24h | exact | 0 | 0 |
| user_txn_count_7d | exact | 0 | 0 |
| user_amount_sum_1h | within 1e-06 | 0 | 5.68e-14 |
| user_amount_sum_24h | within 1e-06 | 0 | 6.82e-13 |
| user_amount_sum_7d | within 1e-06 | 0 | 6.82e-13 |
| user_amount_zscore | within 1e-06 | 0 | 0 |
| user_seconds_since_last | within 1e-06 | 0 | 0 |
| device_fraud_rate | within 1e-06 | 0 | 0 |
| product_fraud_rate | within 1e-06 | 0 | 0 |
| new_device | exact | 0 | 0 |
| new_address | exact | 0 | 0 |

Replay took 33.9 s (6.79 ms per event for read, write and label, one client, no pipelining across events).
