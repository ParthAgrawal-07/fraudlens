"""Demo customers for a freshly started API (FL-22).

A free Render Key Value instance keeps its data in memory and can lose it on a restart, so
the API can seed a few customers with a short past on startup. Their keys are shown on the
landing page and in the README, so a first ``/v1/score`` call reads a real history rather
than an empty one.

The transactions are invented: amounts and gaps chosen to look like three kinds of
customer. Their ids sit far above the dataset's (about 3.0 to 4.2 million) so they never
collide with a replayed or user-sent id.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Final

#: First transaction id used by the demo customers.
DEMO_ID_BASE: Final = 9_000_000_000


@dataclass(frozen=True)
class DemoCustomer:
    user_key: str
    description: str
    #: (hours before now, amount in US dollars), oldest first.
    past: tuple[tuple[float, float], ...]
    product_key: str = "W"
    merchant_key: str = "gmail.com"


DEMO_CUSTOMERS: Final = (
    DemoCustomer(
        user_key="demo-regular",
        description="pays small amounts every few days",
        past=((240, 32.0), (190, 45.5), (140, 28.0), (95, 51.0), (48, 39.9), (20, 30.0)),
    ),
    DemoCustomer(
        user_key="demo-big-spender",
        description="few, large purchases",
        past=((300, 820.0), (150, 1150.0), (30, 960.0)),
        product_key="R",
    ),
    DemoCustomer(
        user_key="demo-burst",
        description="many small payments in the last hour",
        past=tuple((1 - i / 10, 9.99 + i) for i in range(8)),
        product_key="C",
        merchant_key="anonymous.com",
    ),
)


def demo_transactions(now: datetime) -> list[dict[str, Any]]:
    """The demo customers' past transactions before ``now``, oldest first per customer."""
    rows: list[dict[str, Any]] = []
    for c, customer in enumerate(DEMO_CUSTOMERS):
        for i, (hours, amount) in enumerate(customer.past):
            rows.append(
                {
                    "transaction_id": DEMO_ID_BASE + 1000 * c + i,
                    "amount": amount,
                    "event_time": now - timedelta(hours=hours),
                    "user_key": customer.user_key,
                    "product_key": customer.product_key,
                    "product_cd": customer.product_key,
                    "p_email_domain": customer.merchant_key,
                    "merchant_key": customer.merchant_key,
                }
            )
    return rows
