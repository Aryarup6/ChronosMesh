# ChronosMesh Phase 3 Infrastructure

Build and start ChronosMesh with Prometheus using:

```powershell
docker compose up --build
```

The API is available at `http://localhost:8000`, and Prometheus is available
at `http://localhost:9090`. Prometheus scrapes the ChronosMesh `/metrics`
endpoint every five seconds.

Grafana is optional and is enabled with the `visualization` profile:

```powershell
docker compose --profile visualization up --build
```

Configure Grafana's Prometheus data source with
`http://prometheus:9090` from inside the Compose network.

This deployment makes production resilience and latency metrics inspectable,
supporting the Zero-Downtime Reliability and TTFT / P99 Latency North-Star
metrics.
