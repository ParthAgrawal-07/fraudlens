"""Prometheus metrics of the scoring API, on a registry of its own (one per app).

The names are the ones the Grafana dashboard in ``monitoring/grafana`` reads (FL-20):
``fraudlens_requests_total``, ``fraudlens_latency_seconds``, ``fraudlens_decisions_total``
and ``fraudlens_score``. FL-21 adds ``fraudlens_arm_decisions_total`` (decisions per A/B
arm) and ``fraudlens_shadow_score`` (the candidate's scores while it runs in shadow mode).
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5)
SCORE_BUCKETS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
STAGE_BUCKETS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25)


class ApiMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.dropped = Counter(
            "fraudlens_score_log_dropped", "Lost monitoring entries.", registry=self.registry
        )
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
        self.fallbacks = Counter(
            "fraudlens_candidate_fallbacks",
            "Scores using champion while candidate unavailable",
            registry=self.registry,
        )
        self.arm_decisions = Counter(
            "fraudlens_arm_decisions",
            "Scored transactions by A/B arm and decision (only with a candidate loaded).",
            ["arm", "decision"],
            registry=self.registry,
        )
        self.shadow_score = Histogram(
            "fraudlens_shadow_score",
            "Probabilities of the model that did not decide (only with a candidate loaded).",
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
        # FL-72/73: refused requests, audit entries that could not be stored, and
        # feature store resets (an in-memory Redis lost its data).
        self.denied = Counter(
            "fraudlens_access_denied",
            "Requests refused by the access policy, by problem type.",
            ["reason"],
            registry=self.registry,
        )
        self.audit_failures = Counter(
            "fraudlens_audit_failures",
            "Audit entries that could not be stored at the first try.",
            registry=self.registry,
        )
        self.errors = Counter(
            "fraudlens_errors",
            "Unexpected errors, in the API (server) or on its pages (browser) (FL-96).",
            ["kind"],
            registry=self.registry,
        )
        for kind in ("server", "browser"):
            self.errors.labels(kind)  # shown as 0, so the first error is an increase
        self.audit_lost = Counter(
            "fraudlens_audit_lost",
            "Audit entries given up: not stored, not with the dead letters (FL-101).",
            registry=self.registry,
        )
        self.dead_letters = Counter(
            "fraudlens_dead_letters",
            "Records set aside because their store refused them (FL-101).",
            ["kind"],
            registry=self.registry,
        )
        for kind in ("score", "audit"):
            self.dead_letters.labels(kind)
        self.overloaded = Counter(
            "fraudlens_overloaded",
            "Requests refused because too many were being worked on (FL-100).",
            registry=self.registry,
        )
        self.idempotency = Counter(
            "fraudlens_idempotency",
            "Requests with a reused Idempotency-Key, by outcome (FL-83).",
            ["outcome"],
            registry=self.registry,
        )
        self.store_resets = Gauge(
            "fraudlens_feature_store_resets",
            "Times the feature store was found wiped since this process started.",
            multiprocess_mode="max",
            registry=self.registry,
        )
        self.model_info = Gauge(
            "fraudlens_model_info",
            "The model being served (value is always 1).",
            ["model_version", "data_version"],
            multiprocess_mode="max",
            registry=self.registry,
        )
