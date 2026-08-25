# Chapter 4 results evidence pack

This pack reports frozen results only. It does not add a detector, threshold, event, rule, tuning parameter or diagnosis claim.

## 4.1 Data and analysis integrity

- Chronology: TRAIN 2022-01-01 to 2022-10-01; VALIDATION to 2023-01-01; MONITORING to 2025-01-01.
- Healthy-state filtering, leakage barriers, event registry, model, detector, FMEA-v1 and Fuzzy-FMEA-v2 are frozen and hash-verified.
- Event registry content hash: `ac6089535884e48a53fd7991fc0e00412d13390d75e5552849e7f87e841bb375`.

## 4.2 RQ1 normal-behaviour modelling

| model | target | n | rmse | mae | r2 | mean_residual | median_residual |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLS | gearbox_bearing_temperature | 39924 | 2.44416 | 1.77925 | 0.464778 | 0.16177 | 0.275953 |
| OLS | gearbox_oil_temperature | 39924 | 2.89802 | 2.04555 | 0.409386 | 0.174779 | 0.44121 |
| XGBoost | gearbox_bearing_temperature | 39924 | 2.07909 | 1.49922 | 0.612721 | 0.0912312 | 0.254616 |
| XGBoost | gearbox_oil_temperature | 39924 | 2.56918 | 1.80245 | 0.535819 | 0.0253563 | 0.26869 |

These validation errors establish predictive residual credibility; they do not establish fault detection or diagnosis.

## 4.3 RQ2 independent versus coordinated monitoring

| Strategy | PersistentEpisodeCount | ObservedTurbineYears | EpisodesPerTurbineYear | TotalAlarmHours | AlarmHoursPerTurbineYear | ValidObservedHours | AlarmOccupancyPct | MedianEpisodeDurationHours | P90EpisodeDurationHours | MaximumEpisodeDurationHours | AlarmHourBasis | EpisodeBasis | EpisodeRateChangeVsIndependentPct | AlarmHoursChangeVsIndependentPct | OccupancyChangeVsIndependentPct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| independent_union | 25 | 0.759069 | 32.9351 | 46.8333 | 61.6984 | 6654 | 0.703837 | 1.83333 | 3.26667 | 3.5 | CANONICAL_TIMESTAMP_LEVEL_PERSISTENT_ALARM_MASK | FROZEN_FINAL_PERSISTENCE_QUALIFIED_EPISODES | 0 | 0 | 0 |
| coordinated_same_direction | 24 | 0.759069 | 31.6177 | 45.6667 | 60.1614 | 6654 | 0.686304 | 1.58333 | 3.35 | 4.33333 | CANONICAL_TIMESTAMP_LEVEL_PERSISTENT_ALARM_MASK | FROZEN_FINAL_PERSISTENCE_QUALIFIED_EPISODES | -4 | -2.4911 | -2.4911 |

Frozen validation oil/bearing residual redundancy: Pearson=0.919422, Spearman=0.882792, verdict=VERY_HIGH (n=39924).
Frozen prespecified sensitivity verdict: SENSITIVE. Parameter changes altered persistence-qualified outcomes; this sensitivity is not hidden.
Direct RQ2 answer: Coordinated monitoring did not materially reduce either alarm frequency or cumulative alarm burden under the matched false-alarm comparison.

## 4.4 RQ3 retrospective event association

| Case | Turbine | RegisteredMilestoneId | OilLeadTimeToRegisteredEventMaintenanceMilestoneDays | BearingLeadTimeToRegisteredEventMaintenanceMilestoneDays | IndependentLeadTimeToRegisteredEventMaintenanceMilestoneDays | CoordinatedLeadTimeToRegisteredEventMaintenanceMilestoneDays | Coordinated30dEpisodeRate | Coordinated30dBackgroundRate | Coordinated30dRateRatio | Coordinated30dRawExposure | Corroboration30d14d7d | FirstCoordinatedEpisodeFuzzyState | FirstCoordinatedEpisodeInterpretation | FirstCoordinatedEpisodeLeadingCandidate | Detection | TemporalAssociation | EventSpecificity | PhysicalInterpretation | UniqueMechanismIsolation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K4-2023-GEARBOX | Kelmarsh 4 | K4-2023-GEARBOX-M001 | 8.24779 | 8.56029 | NO_DETECTION | NO_DETECTION | 0 | 0.31935 | 0 | 0 / 9.51389 d versus 155 / 485.361 d | NO/NO/NO | NOT_EVALUATED | NOT_EVALUATED | NOT_APPLICABLE | PARTIAL / LIMITED | NOT SUPPORTED | NOT SUPPORTED | NOT EVALUATED | NOT EVALUATED |
| K5-2023-COOLING | Kelmarsh 5 | K5-2023-COOLING-M001 | 28.4724 | 28.5141 | 28.4793 | 28.4168 | 0.266976 | 0.329232 | 0.810904 | 8 / 29.9653 d versus 223 / 677.333 d | YES/YES/NO | OUTSIDE_FMEA_RULE_COVERAGE | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | SUPPORTED | PARTIAL / LIMITED | NOT SUPPORTED | PARTIAL / LIMITED | NOT SUPPORTED |
| K4-2024-LOW-PRESSURE | Kelmarsh 4 | K4-2024-LOW-PRESSURE-M001 | 29.7711 | NO_DETECTION | 29.5489 | 25.285 | 0.3 | 0.31935 | 0.939409 | 9 / 30 d versus 155 / 485.361 d | YES/YES/YES | OUTSIDE_FMEA_RULE_COVERAGE | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | SUPPORTED | SUPPORTED | PARTIAL / LIMITED | PARTIAL / LIMITED | NOT SUPPORTED |
| K6-2024-GEAR-SPEED | Kelmarsh 6 | K6-2024-GEAR-SPEED-M001 | 29.4347 | 29.9277 | 29.3027 | 29.1986 | 0.133333 | 0.241221 | 0.552744 | 4 / 30 d versus 165 / 684.021 d | YES/YES/NO | OUTSIDE_FMEA_RULE_COVERAGE | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | SUPPORTED | PARTIAL / LIMITED | NOT SUPPORTED | PARTIAL / LIMITED | NOT SUPPORTED |

All reported timing is lead time to registered event/maintenance milestone. DataCoveragePct and AlarmOccupancyPct are separate, and every rate ratio retains raw episode counts and observed turbine-days.

### K4-2023 truncated-window disclosure

| RequestedWindowDays | RequestedWindowHours | ActualValidHours | ActualValidDays | DataCoveragePct | LeftTruncated | AlarmOccupancyPct |
| --- | --- | --- | --- | --- | --- | --- |
| 30 | 720 | 228.333 | 9.51389 | 31.713 | YES | 0 |
| 14 | 336 | 228.333 | 9.51389 | 67.9563 | YES | 0 |
| 7 | 168 | 168 | 7 | 100 | NO | 0 |

K4-2023 nominal 30-day and 14-day landmark states use the nearest available observation after the start of MONITORING and are therefore left-truncated; they must not be interpreted as observations at the exact requested boundaries.

## 4.5 Fuzzy-FMEA interpretation

| Case | Landmark | RequestedTimestampUTC | SelectedTimestampUTC | AbsoluteTemporalOffsetMinutes | DataAvailability | FuzzyState | LeadingCandidate | MaxSupport | CandidateMargin | ExactTie | FMEA005 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K4-2023-GEARBOX | 30_DAY_PRE_EVENT_BOUNDARY | 2022-12-11T12:16:49+00:00 | 2023-01-01T00:00:00+00:00 | 29503.2 | LEFT_TRUNCATED_NEAREST_VALID_OBSERVATION | LEADING_RULE_SUPPORT_PATTERN | FMEA-002:hss_bearing_failure | 0.0205374 | 0.0205374 | NO | NOT_EVALUABLE |
| K4-2023-GEARBOX | 14_DAY_PRE_EVENT_BOUNDARY | 2022-12-27T12:16:49+00:00 | 2023-01-01T00:00:00+00:00 | 6463.18 | LEFT_TRUNCATED_NEAREST_VALID_OBSERVATION | LEADING_RULE_SUPPORT_PATTERN | FMEA-002:hss_bearing_failure | 0.0205374 | 0.0205374 | NO | NOT_EVALUABLE |
| K4-2023-GEARBOX | 7_DAY_PRE_EVENT_BOUNDARY | 2023-01-03T12:16:49+00:00 | 2023-01-03T12:20:00+00:00 | 3.18333 | AVAILABLE_NEAREST_VALID_OBSERVATION | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |
| K4-2023-GEARBOX | FIRST_PERSISTENCE_QUALIFIED_COORDINATED_EPISODE |  |  |  | NO_QUALIFYING_COORDINATED_EPISODE | NOT_EVALUATED | NOT_APPLICABLE |  |  |  | NOT_EVALUABLE |
| K4-2023-GEARBOX | REGISTERED_EVENT_MAINTENANCE_MILESTONE | 2023-01-10T12:16:49+00:00 | 2023-01-10T12:20:00+00:00 | 3.18333 | AVAILABLE_NEAREST_VALID_OBSERVATION | LEADING_RULE_SUPPORT_PATTERN | FMEA-002:hss_bearing_failure | 0.172465 | 0.172465 | NO | NOT_EVALUABLE |
| K5-2023-COOLING | 30_DAY_PRE_EVENT_BOUNDARY | 2023-06-06T23:50:15+00:00 | 2023-06-06T23:50:00+00:00 | 0.25 | AVAILABLE_NEAREST_VALID_OBSERVATION | OVERLAPPING_CANDIDATE_SUPPORT | FMEA-001:gear_teeth_wear\|FMEA-003:lss_planetary_bearing_failure | 0.410013 | 0 | YES | NOT_EVALUABLE |
| K5-2023-COOLING | 14_DAY_PRE_EVENT_BOUNDARY | 2023-06-22T23:50:15+00:00 | 2023-06-22T23:50:00+00:00 | 0.25 | AVAILABLE_NEAREST_VALID_OBSERVATION | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |
| K5-2023-COOLING | 7_DAY_PRE_EVENT_BOUNDARY | 2023-06-29T23:50:15+00:00 | 2023-06-29T23:50:00+00:00 | 0.25 | AVAILABLE_NEAREST_VALID_OBSERVATION | LEADING_RULE_SUPPORT_PATTERN | FMEA-001:gear_teeth_wear | 0.429826 | 0.429826 | NO | NOT_EVALUABLE |
| K5-2023-COOLING | FIRST_PERSISTENCE_QUALIFIED_COORDINATED_EPISODE | 2023-06-08T13:50:00+00:00 | 2023-06-08T13:50:00+00:00 | 0 | AVAILABLE_EXACT | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |
| K5-2023-COOLING | REGISTERED_EVENT_MAINTENANCE_MILESTONE | 2023-07-06T23:50:15+00:00 | 2023-07-06T23:50:00+00:00 | 0.25 | AVAILABLE_NEAREST_VALID_OBSERVATION | OVERLAPPING_CANDIDATE_SUPPORT | FMEA-001:gear_teeth_wear\|FMEA-003:lss_planetary_bearing_failure | 0.000720528 | 0 | YES | NOT_EVALUABLE |
| K4-2024-LOW-PRESSURE | 30_DAY_PRE_EVENT_BOUNDARY | 2024-06-07T06:20:23+00:00 | 2024-06-07T06:20:00+00:00 | 0.383333 | AVAILABLE_NEAREST_VALID_OBSERVATION | LEADING_RULE_SUPPORT_PATTERN | FMEA-001:gear_teeth_wear | 0.835924 | 0.835924 | NO | NOT_EVALUABLE |
| K4-2024-LOW-PRESSURE | 14_DAY_PRE_EVENT_BOUNDARY | 2024-06-23T06:20:23+00:00 | 2024-06-23T06:20:00+00:00 | 0.383333 | AVAILABLE_NEAREST_VALID_OBSERVATION | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |
| K4-2024-LOW-PRESSURE | 7_DAY_PRE_EVENT_BOUNDARY | 2024-06-30T06:20:23+00:00 | 2024-06-30T06:20:00+00:00 | 0.383333 | AVAILABLE_NEAREST_VALID_OBSERVATION | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |
| K4-2024-LOW-PRESSURE | FIRST_PERSISTENCE_QUALIFIED_COORDINATED_EPISODE | 2024-06-11T23:30:00+00:00 | 2024-06-11T23:30:00+00:00 | 0 | AVAILABLE_EXACT | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |
| K4-2024-LOW-PRESSURE | REGISTERED_EVENT_MAINTENANCE_MILESTONE | 2024-07-07T06:20:23+00:00 | 2024-07-07T06:20:00+00:00 | 0.383333 | AVAILABLE_NEAREST_VALID_OBSERVATION | LEADING_RULE_SUPPORT_PATTERN | FMEA-001:gear_teeth_wear | 0.178983 | 0.178983 | NO | NOT_EVALUABLE |
| K6-2024-GEAR-SPEED | 30_DAY_PRE_EVENT_BOUNDARY | 2024-07-31T15:45:55+00:00 | 2024-07-31T15:50:00+00:00 | 4.08333 | AVAILABLE_NEAREST_VALID_OBSERVATION | OVERLAPPING_CANDIDATE_SUPPORT | FMEA-001:gear_teeth_wear\|FMEA-002:hss_bearing_failure\|FMEA-004:lubrication_system_degradation | 1 | 0 | YES | NOT_EVALUABLE |
| K6-2024-GEAR-SPEED | 14_DAY_PRE_EVENT_BOUNDARY | 2024-08-16T15:45:55+00:00 | 2024-08-16T15:50:00+00:00 | 4.08333 | AVAILABLE_NEAREST_VALID_OBSERVATION | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |
| K6-2024-GEAR-SPEED | 7_DAY_PRE_EVENT_BOUNDARY | 2024-08-23T15:45:55+00:00 | 2024-08-23T15:50:00+00:00 | 4.08333 | AVAILABLE_NEAREST_VALID_OBSERVATION | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |
| K6-2024-GEAR-SPEED | FIRST_PERSISTENCE_QUALIFIED_COORDINATED_EPISODE | 2024-08-01T11:00:00+00:00 | 2024-08-01T11:00:00+00:00 | 0 | AVAILABLE_EXACT | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |
| K6-2024-GEAR-SPEED | REGISTERED_EVENT_MAINTENANCE_MILESTONE | 2024-08-30T15:45:55+00:00 | 2024-08-30T15:50:00+00:00 | 4.08333 | AVAILABLE_NEAREST_VALID_OBSERVATION | OUTSIDE_FMEA_RULE_COVERAGE | NO_POSITIVE_RULE_SUPPORT | 0 | 0 | YES | NOT_EVALUABLE |

S001(t)-S004(t) are rule-support intensities, not probabilities. All-zero vectors are outside predefined rule coverage; positive ties preserve overlap; unique leaders remain candidate patterns. FMEA-005 is NOT_EVALUABLE.

## 4.6 Cross-case synthesis

| Case | Detection | TemporalAssociation | EventSpecificity | PhysicalInterpretation | UniqueMechanismIsolation |
| --- | --- | --- | --- | --- | --- |
| K4-2023-GEARBOX | PARTIAL / LIMITED | NOT SUPPORTED | NOT SUPPORTED | NOT EVALUATED | NOT EVALUATED |
| K5-2023-COOLING | SUPPORTED | PARTIAL / LIMITED | NOT SUPPORTED | PARTIAL / LIMITED | NOT SUPPORTED |
| K4-2024-LOW-PRESSURE | SUPPORTED | SUPPORTED | PARTIAL / LIMITED | PARTIAL / LIMITED | NOT SUPPORTED |
| K6-2024-GEAR-SPEED | SUPPORTED | PARTIAL / LIMITED | NOT SUPPORTED | PARTIAL / LIMITED | NOT SUPPORTED |

Reporting-level verdict: **EVENT_ASSOCIATION_PRESENT_BUT_SPECIFICITY_LIMITED**. This does not imply mechanism-level validation.
