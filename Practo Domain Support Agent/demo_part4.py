"""Part 4 end-to-end demo: Tasks 14-16.

Run: python demo_part4.py

Framework-dependent pieces (the Autogen review team, the least-autonomy check
that builds the CrewAI crew, and the model-backed cache) are guarded so the
governance and verdict logic still demonstrate where those are unavailable; the
full run is validated on the Python 3.13 target.
"""
import governance


def _banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# A grounded context + two drafts: one fully supported, one with an injected claim.
CONTEXT = (
    "Appointments can be cancelled or rescheduled up to 4 hours before the "
    "scheduled time without any penalty. Cancellations made later than that may "
    "incur a fee of up to fifty percent of the consultation charge."
)
DRAFT_GROUNDED = (
    "You can cancel or reschedule your appointment up to 4 hours before the "
    "scheduled time without any penalty. Later cancellations may incur a fee."
)
DRAFT_WITH_UNGROUNDED_CLAIM = (
    "You can cancel your appointment up to 4 hours before without penalty. "
    "You will also receive a complimentary luxury spa voucher with every booking."
)


def demo_task14_review() -> None:
    _banner("TASK 14: Autogen review stage (approve unchanged + revise)")
    try:
        from review.review_team import review
        runner, note = review, "Autogen RoundRobinGroupChat"
    except Exception as exc:
        from review.verdict import compute_verdict
        runner, note = compute_verdict, f"verdict-logic fallback ({exc!r})"
    print(f"[review via: {note}]")

    print("\n-- Case A: fully grounded draft -> expect approved unchanged --")
    v = runner(DRAFT_GROUNDED, CONTEXT)
    print(v.model_dump())

    print("\n-- Case B: draft with an injected ungrounded claim -> expect revised --")
    v = runner(DRAFT_WITH_UNGROUNDED_CLAIM, CONTEXT)
    print(v.model_dump())


def demo_task15_governance() -> None:
    _banner("TASK 15: four-layer governance (Application + Runtime)")

    print("\n-- Application layer: least autonomy (only Lookup has the appt tool) --")
    try:
        report = governance.check_least_autonomy()
        print("tool ownership:", report["ownership"])
        print("least_autonomy_ok:", report["least_autonomy_ok"])
    except Exception as exc:
        print(f"[skipped here] needs CrewAI: {exc!r}")

    print("\n-- Application layer: risk classification --")
    risk = governance.risk_classification()
    print(f"level = {risk['level']}")
    print(risk["justification"])

    print("\n-- Runtime layer: token/cost budget cap --")
    small = "How do I cancel my appointment?"
    print(f"normal request -> {governance.check_budget(small)}")
    oversized = "please summarize this: " + ("appointment " * 800)
    try:
        governance.enforce_budget(oversized)
        print("ERROR: oversized request was NOT rejected")
    except ValueError as exc:
        print(f"oversized request rejected -> {exc}")


def demo_task16_cache() -> None:
    _banner("TASK 16: response caching (before/after cache-hit evidence)")
    try:
        import cache
        cache.reset()
        q = "How do I get a prescription refill?"

        cache.cached_generate(q)
        print("after 1st call :", cache.stats())      # miss -> 1 underlying call
        cache.cached_generate(q)                        # identical query
        print("after 2nd call :", cache.stats())      # hit  -> underlying_calls unchanged
        cache.cached_generate("  HOW do I   get a prescription refill?  ")  # normalized same
        print("after 3rd call :", cache.stats())      # hit  -> still 1 underlying call
    except Exception as exc:
        print(f"[skipped here] needs model: {exc!r}")


def main() -> None:
    demo_task14_review()
    demo_task15_governance()
    demo_task16_cache()


if __name__ == "__main__":
    main()
