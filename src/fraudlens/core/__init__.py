"""The hexagon's inside: domain logic with no web, cache, tracking or runtime frameworks.

Modules here may use numpy, polars and pandera. They must not import FastAPI, Redis,
MLflow, ONNX Runtime or anything in ``fraudlens.adapters``; ``make arch`` enforces this.
"""
