# Scoring hotspots: v1 (no optimizations)

Written by `make profile` on 2026-12-19 06:14 UTC: py-spy at 200 samples/s on the API worker while Locust sent 100 req/s for 30 s. Flamegraph: [v1.svg](v1.svg).

Functions with the most samples of their own (idle threads left out). Samples count every thread, so a call made by many request threads at once, or one that waits on native code or the network, weighs more than its CPU time:

| # | Function | Samples | Share of busy samples |
|---:|---|---:|---:|
| 1 | `Session.run (onnxruntime/capi/onnxruntime_inference_collection.py:406)` | 210 | 17.9% |
| 2 | `AbstractConnection.send_packed_command (redis/connection.py:1695)` | 152 | 12.9% |
| 3 | `SocketBuffer._read_from_socket (redis/_parsers/socket.py:98)` | 135 | 11.5% |
