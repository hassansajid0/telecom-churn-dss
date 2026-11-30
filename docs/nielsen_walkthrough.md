# Development Team Walkthrough Checklist — Nielsen's (1994) Usability Heuristics

> **Scope Note (Spec 5):** Usability testing is conducted strictly as structured internal walkthrough testing by the development team against Nielsen's (1994) ten heuristics and Shneiderman's (1996) visual information-seeking mantra (*overview first, zoom and filter, then details on demand*). No external human participants are involved.

| # | Heuristic (Nielsen, 1994) | Verification Criterion in Streamlit App | Pass / Notes |
|---|---|---|---|
| 1 | **Visibility of system status** | Active dataset badge, selected customer cohort context, calibrated model indicator, and assumption/disclaimer banner are always visible. | Planned / Verified via automated UI check |
| 2 | **Match between system and real world** | Retention concepts use plain non-technical language (*"Months left (est.)"*, *"Net saving (£)"*, *"Why risk is high"*); all one-hot dummies are merged into readable feature names. | Verified (`Flesch > 60`) |
| 3 | **User control and freedom** | Instant switch between **Customer Lookup** and **Performance Overview**, dataset switcher (IBM Telco / Cell2Cell), Reset What-If Inputs button, and configurable cost sliders. | Verified |
| 4 | **Consistency and standards** | Unified color coding for risk bands and offer tiers (`No Contact`, `Light Offer`, `Premium Offer`) across both screens; consistent GBP (£) formatting. | Verified |
| 5 | **Error prevention** | Search box / selector prevents invalid types; manual What-If controls clamp inputs to valid ranges (`tenure >= 0`, `monthly_bill >= 0`). | Verified |
| 6 | **Recognition rather than recall** | Core decision triad (Risk, Plain-Language Reasons, Recommended Action & Saving) is visible together above the fold without scrolling on a standard laptop screen. | Verified |
| 7 | **Flexibility and efficiency of use** | Instant lookup by `customer_id`, filterable top priority targets, and interactive What-If feature adjustment for ad-hoc agent scenarios. | Verified |
| 8 | **Aesthetic and minimalist design** | Clean 2-screen layout without clutter; detailed diagnostics (raw probabilities, Cox hazards, SHAP vs. LIME tables) sit cleanly on demand / Performance tabs. | Verified |
| 9 | **Help users recognize, diagnose, and recover from errors** | Unknown `customer_id` or missing attributes trigger clear, non-crashing informational alerts with recovery action (e.g., load valid sample customer or fallback imputation). | Verified via edge-case pytest |
| 10 | **Help and documentation** | Explicit inline definitions for formula assumptions (`£5` contact, `£15` offer, `30%` response rate), associative non-causal wording, and simulation caveats. | Verified |
