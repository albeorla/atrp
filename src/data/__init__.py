"""Point-in-time market data: ingestion, validation, content-hashed snapshots.

Metrics are NEVER compared across data sources. Switching sources requires full
re-validation on the new source. See docs/module_interfaces.md."""
