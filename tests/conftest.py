"""Shared pytest configuration and Hypothesis profiles for acpterm."""

from __future__ import annotations

from hypothesis import HealthCheck, settings


settings.register_profile(
    "default",
    max_examples=50,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
settings.register_profile(
    "ci",
    max_examples=500,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
settings.load_profile("default")
