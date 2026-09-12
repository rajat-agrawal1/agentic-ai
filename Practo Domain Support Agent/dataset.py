"""Task 1 - Seeded, deterministic appointment dataset generator.

Running this module regenerates the exact same APPOINTMENTS list (SEED in
config.py) and prints a validation report: per-category counts, per-status
counts, and the follow_up_required percentage.
"""
import random

from pydantic import BaseModel, Field

import config


# One appointment record. Pydantic validates types/ranges on construction so a
# malformed record fails fast instead of silently entering the dataset.
class Appointment(BaseModel):
    record_id: str                                # Stable ID, e.g. "PRACTO-0001".
    category: str                                 # One of config.CATEGORIES.
    status: str                                   # One of config.STATUSES.
    consultation_fee_inr: int = Field(gt=0)       # Fee in INR, must be positive.
    days_since_created: int = Field(ge=0, le=30)  # Record age in days (0-30).
    follow_up_required: bool                      # Whether a follow-up is needed.


def _weighted_pool(rng: random.Random, weights: dict[str, float], n: int) -> list[str]:
    """Draw `n` values, each picked in proportion to its weight."""
    keys = list(weights.keys())
    probs = [weights[k] for k in keys]
    # random.choices does weighted sampling WITH replacement.
    return rng.choices(keys, weights=probs, k=n)


def generate_appointments(
    seed: int = config.SEED, n: int = config.NUM_RECORDS
) -> list[Appointment]:
    """Return a deterministic list of >=40 appointment records."""
    # Local RNG seeded once -> same output every run, independent of global state.
    rng = random.Random(seed)

    # Step 1: draw a category and status for each record using the weights.
    categories = _weighted_pool(rng, config.CATEGORY_WEIGHTS, n)
    statuses = _weighted_pool(rng, config.STATUS_WEIGHTS, n)

    # Step 2: patch the draws so coverage holds: every category >=3, every status >=1.
    _enforce_minimum(rng, categories, config.CATEGORIES, minimum=3)
    _enforce_minimum(rng, statuses, config.STATUSES, minimum=1)

    # Step 3: assemble each record, filling numeric fields from the RNG.
    records: list[Appointment] = []
    for i in range(n):
        category = categories[i]
        low, high = config.FEE_RANGES_INR[category]  # Fee band for this specialty.
        records.append(
            Appointment(
                record_id=f"PRACTO-{i + 1:04d}",              # Zero-padded sequential ID.
                category=category,
                status=statuses[i],
                consultation_fee_inr=rng.randint(low, high),  # Fee within the band.
                days_since_created=rng.randint(*config.DAYS_SINCE_CREATED_RANGE),
                # Bernoulli draw: True with probability FOLLOW_UP_PROBABILITY.
                follow_up_required=rng.random() < config.FOLLOW_UP_PROBABILITY,
            )
        )
    return records


def _enforce_minimum(
    rng: random.Random, pool: list[str], values: list[str], minimum: int
) -> None:
    """Ensure each value appears at least `minimum` times by reassigning
    positions drawn from currently over-represented values."""
    # Current frequency of each value in the pool.
    counts = {v: pool.count(v) for v in values}
    for value in values:
        # Top up any under-represented value until it hits the minimum.
        while counts[value] < minimum:
            donor = max(counts, key=lambda k: counts[k])   # Most frequent value.
            # Reassign one randomly chosen donor slot to the needy value.
            idx = rng.choice([i for i, x in enumerate(pool) if x == donor])
            pool[idx] = value
            counts[donor] -= 1
            counts[value] += 1


# Module-level dataset built once on import; the rest of the app imports this.
APPOINTMENTS: list[Appointment] = generate_appointments()


def report(records: list[Appointment] = APPOINTMENTS) -> None:
    """Print the validation report the brief asks for (Task 1)."""
    total = len(records)
    print(f"Total records: {total} (seed={config.SEED})\n")

    print("Count per category:")
    for cat in config.CATEGORIES:
        print(f"  {cat:<18} {sum(r.category == cat for r in records)}")

    print("\nCount per status:")
    for status in config.STATUSES:
        print(f"  {status:<12} {sum(r.status == status for r in records)}")

    # Share of records needing a follow-up must land in the 10%-30% band.
    follow_ups = sum(r.follow_up_required for r in records)
    pct = 100.0 * follow_ups / total
    band = f"{config.FOLLOW_UP_MIN_PCT:.0f}%-{config.FOLLOW_UP_MAX_PCT:.0f}%"
    in_band = config.FOLLOW_UP_MIN_PCT <= pct <= config.FOLLOW_UP_MAX_PCT
    print(
        f"\nfollow_up_required=True: {follow_ups}/{total} = {pct:.1f}% "
        f"(band {band}: {'OK' if in_band else 'OUT OF BAND'})"
    )


if __name__ == "__main__":
    report()
