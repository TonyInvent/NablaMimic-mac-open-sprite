"""Simulation-only standing verdict for the zero-command rise handoff."""

WAIT_TICKS = 100
EXTRA_TICKS = 50
REQUIRED_TICKS = 20
# Latest V2 handoff can reach tick 1100. Include the final deadline tick.
V2_TICKS = 1100 + WAIT_TICKS + EXTRA_TICKS + 1


def observe(samples, elapsed, upright, stationary, command):
    """Observe the original two-second endpoint and at most 50 further ticks."""
    if elapsed != WAIT_TICKS + len(samples) or elapsed > WAIT_TICKS + EXTRA_TICKS:
        raise ValueError("Discontinuous standing observation")
    if not upright:
        raise ValueError("Lost upright support during settling")
    if any(command):
        raise ValueError("Motion requested during settling")
    samples.append(bool(stationary))
    if settled(samples):
        return True
    if elapsed == WAIT_TICKS + EXTRA_TICKS:
        raise ValueError("No sustained stationary support in settling window")
    return False


def settled(samples):
    """Only consecutive samples within this window count toward acceptance."""
    return (isinstance(samples, list) and REQUIRED_TICKS <= len(samples) <= EXTRA_TICKS + 1
            and all(type(v) is bool for v in samples) and all(samples[-REQUIRED_TICKS:]))
