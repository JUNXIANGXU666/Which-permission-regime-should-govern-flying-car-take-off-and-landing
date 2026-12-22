"""Cumulative arrivals and departures under specified road closures."""

from __future__ import annotations

import numpy as np


def closure_intervals(hours, duration=30, occupation=360, arrangement="even"):
    count = int(round(occupation / duration))
    if abs(count * duration - occupation) > 1e-9:
        raise ValueError("Occupation must be an integer number of movements")
    if arrangement == "none":
        return []
    groups = {"even": count, "three_groups": 3, "one_group": 1}[arrangement]
    if count % groups:
        raise ValueError("Movements must divide equally into groups")
    group_duration = count // groups * duration
    return [
        (3600 * h + 3600 * g / groups, 3600 * h + 3600 * g / groups + group_duration)
        for h in range(hours)
        for g in range(groups)
    ]


def queue_profile(hourly, capacity, intervals, pulse_factor=1.0, pulse_start=0.0):
    hourly = np.asarray(hourly, float)
    if hourly.ndim == 1:
        hourly = hourly[None, :]
    capacity = np.broadcast_to(np.asarray(capacity, float), hourly.shape[:-1])
    if np.any(hourly < 0) or np.any(capacity <= 0):
        raise ValueError("Invalid traffic or capacity")
    hours = hourly.shape[-1]
    horizon = 3600.0 * hours
    pulses = (
        [(h * 3600 + pulse_start, h * 3600 + pulse_start + 900) for h in range(hours)]
        if pulse_factor != 1
        else []
    )
    events = {0.0, horizon, *[3600.0 * h for h in range(hours + 1)]}
    for a, b in intervals + pulses:
        events.update([a, b])
    times = np.array(sorted(events))
    q = np.zeros(hourly.shape[:-1])
    area = np.zeros_like(q)
    peak = np.zeros_like(q)
    arrivals = np.zeros_like(q)
    served = np.zeros_like(q)
    for left, right in zip(times[:-1], times[1:]):
        middle = (left + right) / 2
        dt = right - left
        h = min(int(middle // 3600), hours - 1)
        if pulse_factor == 1:
            factor = 1.0
        else:
            within = middle - h * 3600
            factor = (
                pulse_factor
                if pulse_start <= within < pulse_start + 900
                else (4 - pulse_factor) / 3
            )
        rate = hourly[..., h] * factor / 3600
        closed = any(a <= middle < b for a, b in intervals)
        service = capacity / 3600 * (not closed)
        slope = rate - service
        active = np.full_like(q, dt)
        np.divide(q, -slope, out=active, where=slope < 0)
        active = np.minimum(active, dt)
        area += q * active + 0.5 * slope * active**2
        new = np.maximum(q + slope * dt, 0)
        arrivals += rate * dt
        served += rate * dt + q - new
        peak = np.maximum(peak, np.maximum(q, new))
        q = new
    end_queue = q.copy()
    drain = q / (capacity / 3600)
    area += 0.5 * q * drain
    return {
        "delay_vehicle_seconds": area,
        "mean_delay_seconds": np.divide(
            area, arrivals, out=np.zeros_like(area), where=arrivals > 0
        ),
        "maximum_queue_vehicles": peak,
        "end_queue_vehicles": end_queue,
        "clearance_after_horizon_seconds": drain,
        "arrivals": arrivals,
        "served_during_window": served,
        "conservation_error": np.abs(arrivals - served - end_queue),
    }


def isolated_event(q, capacity, duration):
    q = np.asarray(q, float)
    capacity = np.asarray(capacity, float)
    if np.any(q >= capacity):
        raise ValueError("Isolated-event formula requires q < capacity")
    peak = q * duration / 3600
    recovery = q * duration / (capacity - q)
    area = 0.5 * peak * (duration + recovery)
    return peak, recovery, area
