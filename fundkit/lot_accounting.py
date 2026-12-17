"""FIFO reduction for contribution lots used by the timing simulators."""

import math


def fifo_redeem(lots, quantity, *, tolerance=1e-12):
    """Redeem quantity units from the oldest lots first.

    Each lot is (quantity, total_cost). The residual cost of a partially
    redeemed lot is reduced in proportion to its remaining units. Tuple-based
    batch simulators retain tuples; list-based online state retains lists.
    """
    quantity = float(quantity)
    if not math.isfinite(quantity):
        raise ValueError("redemption quantity must be finite")
    if quantity < -tolerance:
        raise ValueError("redemption quantity must be non-negative")
    if quantity <= tolerance:
        return [list(x) if isinstance(x, list) else tuple(x) for x in lots]

    list_style = bool(lots) and isinstance(lots[0], list)
    remaining = quantity
    out = []
    for lot in lots:
        q, cost = float(lot[0]), float(lot[1])
        if not math.isfinite(q) or not math.isfinite(cost):
            raise ValueError("lot quantity and cost must be finite")
        if q < -tolerance or cost < -tolerance:
            raise ValueError("lot quantity and cost must be non-negative")
        if q <= tolerance:
            continue
        if remaining <= tolerance:
            out.append([q, cost] if list_style else (q, cost))
            continue
        take = min(q, remaining)
        q_left = q - take
        if q_left > tolerance:
            cost_left = cost * (q_left / q)
            out.append([q_left, cost_left] if list_style else (q_left, cost_left))
        remaining -= take

    if remaining > max(tolerance, quantity * 1e-10):
        raise ValueError("redemption quantity exceeds held quantity")
    return out
