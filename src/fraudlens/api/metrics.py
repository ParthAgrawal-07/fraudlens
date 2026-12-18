"""Prometheus metrics of the scoring API, on a registry of its own (one per app).

The names are the ones the Grafana dashboard in ``monitoring/grafana`` reads (FL-20):
``fraudlens_requests_total``, ``fraudlens_latency_seconds``, ``fraudlens_decisions_total``
and ``fraudlens_score``.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5)
SCORE_BUCKETS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
STAGE_BUCKETS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25)


class ApiMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "fraudlens_requests",
            "HTTP requests by route and status.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "fraudlens_latency_seconds",
            "Time to answer an HTTP request.",
            ["method", "route"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.decisions = Counter(
            "fraudlens_decisions",
            "Scored transactions by decision.",
            ["decision"],
            registry=self.registry,
        )
        self.score = Histogram(
            "fraudlens_score",
            "Fraud probabilities returned (watch for drift).",
            buckets=SCORE_BUCKETS,
            registry=self.registry,
        )
        self.stage = Histogram(
            "fraudlens_score_stage_seconds",
            "Time in each scoring stage.",
            ["stage"],
            buckets=STAGE_BUCKETS,
            registry=self.registry,
        )
        self.labels = Counter(
            "fraudlens_labels",
            "Labels received by outcome.",
            ["outcome"],
            registry=self.registry,
        )
        self.model_info = Gauge(
            "fraudlens_model_info",
            "The model being served (value is always 1).",
            ["model_version", "data_version"],
            registry=self.registry,
        )
