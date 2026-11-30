from __future__ import annotations

from typing import Any

import textstat

FEATURE_PLAIN_LABELS: dict[str, str] = {
    "tenure": "short time as a customer",
    "tenure_neg": "long time as a customer",
    "MonthlyCharges": "monthly bill amount",
    "TotalCharges": "total paid so far",
    "Contract": "plan type",
    "InternetService": "internet service type",
    "OnlineSecurity": "online safety add-on",
    "TechSupport": "tech help add-on",
    "OnlineBackup": "online backup add-on",
    "DeviceProtection": "device care add-on",
    "StreamingTV": "TV streaming",
    "StreamingMovies": "movie streaming",
    "PaperlessBilling": "paperless bills",
    "PaymentMethod": "how they pay",
    "SeniorCitizen": "senior status",
    "Partner": "partner status",
    "Dependents": "family size",
    "PhoneService": "phone service",
    "MultipleLines": "extra phone lines",
    "add_on_count": "number of extra add-ons",
    "charge_per_tenure_month": "monthly spend rate",
    "auto_pay_flag": "auto-pay setup",
    "MonthsInService": "time as a customer",
    "MonthlyRevenue": "monthly bill amount",
    "MonthlyMinutes": "monthly call minutes",
    "TotalRecurringCharge": "fixed monthly fee",
    "DirectorAssistedCalls": "directory help calls",
    "OverageMinutes": "extra minutes used",
    "RoamingCalls": "roaming calls",
    "PercChangeMinutes": "recent shift in call minutes",
    "PercChangeRevenues": "recent shift in monthly spend",
    "DroppedCalls": "dropped calls",
    "BlockedCalls": "blocked calls",
    "UnansweredCalls": "unanswered calls",
    "CustomerCareCalls": "support calls made",
    "ThreewayCalls": "three-way calls",
    "ReceivedCalls": "calls received",
    "OutboundCalls": "calls made",
    "InboundCalls": "calls coming in",
    "PeakCallsInOut": "peak-hour calls",
    "OffPeakCallsInOut": "off-peak calls",
    "DroppedBlockedCalls": "dropped or blocked calls",
    "CallForwardingCalls": "call forwarding use",
    "CallWaitingCalls": "call waiting use",
    "ActiveSubs": "active lines on account",
    "UniqueSubs": "users on account",
    "ServiceArea": "service area",
    "Handsets": "number of phones owned",
    "HandsetModels": "phone models used",
    "CurrentEquipmentDays": "age of current phone",
    "AgeHH1": "primary account age",
    "AgeHH2": "second holder age",
    "ChildrenInHH": "children in home",
    "HandsetRefurbished": "refurbished phone",
    "HandsetWebCapable": "web-ready phone",
    "TruckOwner": "truck owner flag",
    "RVOwner": "RV owner flag",
    "Homeownership": "home owner status",
    "BuysViaMailOrder": "mail-order flag",
    "RespondsToMailOffers": "offer response history",
    "OptOutMailings": "mail opt-out choice",
    "NonUSTravel": "foreign travel flag",
    "OwnsComputer": "computer owner flag",
    "HasCreditCard": "credit card on file",
    "RetentionCalls": "past save-team calls",
    "RetentionOffersAccepted": "past offers taken",
    "NewCellphoneUser": "new mobile user",
    "NotNewCellphoneUser": "long-time mobile user",
    "ReferralsMadeBySubscriber": "friend referrals",
    "IncomeGroup": "income band",
    "OwnsMotorcycle": "motorcycle flag",
    "AdjustmentsToCreditRating": "credit score changes",
    "HandsetPrice": "phone price tier",
    "MadeCallToRetentionTeam": "save-team call flag",
    "CreditRating": "credit tier",
    "PrizmCode": "local area type",
    "Occupation": "job group",
    "MaritalStatus": "marital status",
    "revenue_per_minute": "cost per call minute",
    "drop_block_rate": "rate of failed calls",
    "tenure_months": "time as a customer",
    "monthly_bill": "monthly bill amount",
    "total_spend": "total spend so far",
    "spend_to_tenure_ratio": "monthly spend rate",
}


VALUE_PLAIN_MAP: dict[str, str] = {
    "Bank transfer (automatic)": "bank auto pay",
    "Credit card (automatic)": "card auto pay",
    "Electronic check": "e-check",
    "Mailed check": "mail check",
    "Fiber optic": "fiber",
    "No internet service": "no web plan",
    "No phone service": "no phone line",
}


def _format_value(raw_val: Any) -> str:
    if raw_val is None:
        return "missing"
    if isinstance(raw_val, (int, float)):
        if float(raw_val).is_integer():
            return str(int(raw_val))
        return f"{float(raw_val):.1f}"
    text = str(raw_val).strip()
    if not text or text.lower() in {"nan", "none", "missing"}:
        return "not set"
    if text in VALUE_PLAIN_MAP:
        return VALUE_PLAIN_MAP[text]
    return text.replace("_", " ")


def _plain_feature_phrase(reason: dict[str, Any]) -> str:
    feat = str(reason["feature"])
    val = reason.get("raw_value")
    val_str = _format_value(val)

    if feat in {"tenure", "MonthsInService", "tenure_months"}:
        unit = "month" if val_str == "1" else "months"
        return f"time with us ({val_str} {unit})"
    if feat in {"MonthlyCharges", "MonthlyRevenue", "monthly_bill"}:
        return f"monthly bill ({val_str})"
    if feat == "TotalCharges" or feat == "total_spend":
        return f"total spend ({val_str})"
    if feat == "Contract":
        return f"plan ({val_str})"
    if feat == "InternetService":
        return f"internet type ({val_str})"
    if feat == "PaymentMethod":
        return f"pay method ({val_str})"
    if feat == "CurrentEquipmentDays":
        return f"phone age ({val_str} days)"
    if feat == "MonthlyMinutes":
        return f"monthly talk time ({val_str} mins)"
    if feat == "PercChangeMinutes":
        return f"call use change ({val_str})"
    if feat == "PercChangeRevenues":
        return f"bill change ({val_str})"
    if feat == "CustomerCareCalls":
        return f"support calls ({val_str})"
    if feat == "DroppedCalls":
        return f"dropped calls ({val_str})"
    if feat == "CreditRating":
        return f"credit band ({val_str})"

    label = FEATURE_PLAIN_LABELS.get(feat, feat.replace("_", " ").lower())
    if val_str in {"not set", "missing"}:
        return label
    return f"{label} ({val_str})"


def generate_plain_explanation(
    top_reasons: list[dict[str, Any]],
    churn_probability: float,
    max_items: int = 3,
) -> str:
    if not top_reasons:
        return "No clear patterns stood out in the data for this customer."

    ranked = sorted(top_reasons, key=lambda r: abs(float(r["contribution"])), reverse=True)[:max_items]
    push_up = [r for r in ranked if float(r["contribution"]) > 0]
    pull_down = [r for r in ranked if float(r["contribution"]) < 0]

    sentences: list[str] = []
    if churn_probability >= 0.5:
        lead = "This account shows high risk of leaving."
    elif churn_probability >= 0.25:
        lead = "This account shows mid-level risk of leaving."
    else:
        lead = "This account shows low risk of leaving."
    sentences.append(lead)

    if push_up:
        up_phrases = [_plain_feature_phrase(r) for r in push_up]
        if len(up_phrases) == 1:
            joined = up_phrases[0]
        elif len(up_phrases) == 2:
            joined = f"{up_phrases[0]} and {up_phrases[1]}"
        else:
            joined = f"{up_phrases[0]}, {up_phrases[1]}, and {up_phrases[2]}"
        sentences.append(f"Factors tied to higher risk are {joined}.")

    if pull_down:
        down_phrases = [_plain_feature_phrase(r) for r in pull_down]
        if len(down_phrases) == 1:
            joined = down_phrases[0]
        elif len(down_phrases) == 2:
            joined = f"{down_phrases[0]} and {down_phrases[1]}"
        else:
            joined = f"{down_phrases[0]}, {down_phrases[1]}, and {down_phrases[2]}"
        sentences.append(f"Factors tied to staying are {joined}.")

    return " ".join(sentences)


def check_sentence_faithfulness(
    text: str,
    top_reasons: list[dict[str, Any]],
    max_items: int = 3,
) -> bool:
    ranked = sorted(top_reasons, key=lambda r: abs(float(r["contribution"])), reverse=True)[:max_items]
    has_up = any(float(r["contribution"]) > 0 for r in ranked)
    has_down = any(float(r["contribution"]) < 0 for r in ranked)

    mentions_up = "Factors tied to higher risk are" in text
    mentions_down = "Factors tied to staying are" in text

    if mentions_up != has_up:
        return False
    if mentions_down != has_down:
        return False
    return True


def score_flesch_reading_ease(text: str) -> float:
    return float(textstat.flesch_reading_ease(text))
