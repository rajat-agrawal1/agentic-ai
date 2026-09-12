"""Task 6 - Appointment lookup tool with a designed escalation score.

`check_appointment_status(record_id)` looks up one record from the Part 1
dataset and returns its status, fee, and a designed escalation_score in [0, 1]
(a weighted blend of follow-up need and normalized recency) plus a boolean
escalate recommendation. See config for the weights/threshold and README for the
threshold justification against the dataset's own distribution.
"""
import config
from dataset import APPOINTMENTS

# Index records by id once for O(1) lookup instead of scanning the list per call.
_BY_ID = {r.record_id: r for r in APPOINTMENTS}

# Max value of days_since_created, used to normalize recency into [0, 1].
_DAYS_MAX = config.DAYS_SINCE_CREATED_RANGE[1]


def compute_escalation_score(follow_up_required: bool, days_since_created: int) -> float:
    """Blend follow-up need with a normalized recency signal into [0, 1]."""
    recency = days_since_created / _DAYS_MAX  # 0 (new) .. 1 (oldest)
    score = (
        config.ESCALATION_W_FOLLOWUP * (1.0 if follow_up_required else 0.0)
        + config.ESCALATION_W_RECENCY * recency
    )
    # Weights sum to 1 and both terms are in [0, 1], so score is already in [0, 1];
    # clamp defensively in case weights are ever retuned.
    return round(min(1.0, max(0.0, score)), 3)


def check_appointment_status(record_id: str) -> dict:
    """Return status, fee, and a designed escalation score for one appointment."""
    record = _BY_ID.get(record_id)
    if record is None:
        return {"found": False, "record_id": record_id, "error": "No such appointment."}

    score = compute_escalation_score(record.follow_up_required, record.days_since_created)
    return {
        "found": True,
        "record_id": record.record_id,
        "status": record.status,
        "consultation_fee_inr": record.consultation_fee_inr,
        "follow_up_required": record.follow_up_required,
        "days_since_created": record.days_since_created,
        "escalation_score": score,
        "escalate": score >= config.ESCALATION_THRESHOLD,
    }
