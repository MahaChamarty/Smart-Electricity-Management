# Anomaly & Waste Labelling Guide (1-Page Reference)

Used by human reviewers scoring blind 15-minute intervals and alert episodes in `scripts/make_review_sheets.py`. Assign **exactly one** label per row in the `human_label` column: `clean`, `unusual_but_plausible`, or `waste`.

---

## Label Definitions

### 1. `clean`
Normal expected electricity consumption consistent with the zone's schedule, time of day, weekday/weekend status, and ambient weather.
- **Examples**: Normal weekday AC/lighting ramp-up between 07:30–09:00; daytime cooling cycling with warm outdoor temperature; near-zero after-hours AC and lighting on nights/weekends; normal 24/7 `always_on` riser/security circuits.
- **Note**: A whole-building power outage (all loads 0) or single-meter dropout (`missing`) is a data/supply event, not waste (`clean` or exclude from energy scoring).

### 2. `unusual_but_plausible` (Anomaly — NOT Avoidable Waste)
Consumption is statistically outside the typical baseline (`anomaly`), **but has a plausible operational or environmental explanation** and should generate a `"check this"` notice rather than an automatic shutoff.
- **Examples**:
  - **Heatwave / weather spike**: Daytime AC power rises above typical weeks on an unusually hot afternoon (> 36 °C).
  - **Scheduled event / exam week / overtime**: Evening or Saturday load across an entire floor with matching lighting + plug + AC activity suggesting active occupancy or an exam/conference.
  - **Maintenance / testing / creeping draw**: Gradual steady drift in AC draw over weeks (`creeping draw (possible maintenance issue)` — fouled filters/coils) or brief maintenance test runs.
  - **New equipment / plug surge**: Daytime plug load jump where people may be using equipment.

### 3. `waste` (Anomaly — Unusual AND Avoidable)
Consumption is outside expected patterns **and indicates avoidable energy waste** where control or operational action can reduce kWh without harming comfort or critical operations. Only `waste` alerts are eligible for automated/approved control actions and savings attribution.
- **Examples**:
  - **Unscheduled after-hours / weekend AC or lighting**: AC units or zone lighting left running overnight (e.g., 21:00–05:00) or on public holidays/weekends with no scheduled use.
  - **AC + lighting on together unscheduled**: Both cooling and lighting active in an empty/unscheduled zone outside working hours.
  - **Elevated overnight standby floor**: A whole zone or floor idling at high standby power overnight instead of dropping to normal base load.
  - **Stuck-on load**: Equipment running flat at high power past normal shutoff into unoccupied hours.

---

## Quick Decision Tree

1. Is power within normal expected range for that hour, day type, and weather? -> **`clean`**
2. Is power clearly abnormal, AND is it during unoccupied/unscheduled hours or clearly stuck/avoidable without plausible operational need? -> **`waste`**
3. Is power abnormal, BUT plausible (hot daytime peak, gradual maintenance creep, daytime plug/event spike, or ambiguous)? -> **`unusual_but_plausible`**
