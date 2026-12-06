"""OpenTelemetry spans. Without an OTLP endpoint the spans are cheap no-ops."""

from contextlib import contextmanager
from time import perf_counter

from opentelemetry import trace

from nexus_ai.observability.metrics import STAGE_LATENCY

_tracer = trace.get_tracer("nexus_ai")
_configured = False


def configure_tracing(endpoint: str, service_name: str) -> None:
    global _configured
    if not endpoint or _configured:
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    exporter = OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _configured = True


@contextmanager
def span(stage: str, **attributes):
    started = perf_counter()
    with _tracer.start_as_current_span(stage) as current:
        for key, value in attributes.items():
            current.set_attribute(key, value)
        try:
            yield current
        finally:
            STAGE_LATENCY.labels(stage).observe(perf_counter() - started)
