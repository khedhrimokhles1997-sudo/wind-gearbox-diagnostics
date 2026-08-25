# Final figure audit

The audit is presentation-only. All plotted values come from frozen outputs; no model, metric, threshold, rule, event or landmark was added.

| Filename | RQ | MainMessage | DirectRelevance | Duplication | AxisLegendLabelAudit | LimitationDisclosure | QualityStatus | RecommendedPlacement | SHA256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| outputs/kelmarsh_2022_2024/final_results_v1/plots/rq1_xgb_turbine_performance.png | RQ1 | Frozen healthy-validation R2 and RMSE by turbine and target establish the NBM residual baseline. | HIGH | Selected instead of generating a new RQ1 plot. | Zero-based metric axes; readable labels and legend. | Prediction accuracy is not presented as fault-detection evidence. | PASS_REUSED_FROZEN | MAIN_CHAPTER | f95970ac095d5892196d532562f78547404f4aa10eccd3c31ac566bcdc579221 |
| figure_a_rq2_alarm_burden.png / .pdf | RQ2 | Coordination changes episode rate, alarm-hour rate and occupancy only marginally. | HIGH | Complements the duration table; does not duplicate it. | Three compatible zero-based panels; direct labels; no truncated axes. | Small absolute differences remain visually proportionate. | PASS | MAIN_CHAPTER | RECORDED_IN_FINAL_FREEZE |
| figure_b_k4_2023_gearbox_temporal_residual_fuzzy.png / .pdf | RQ3 | Long K4 trajectory shows residual evolution, registered milestones and graded support. | HIGH | Denser and partly duplicated by the clearer K4 longitudinal Figure C. | Linked axes and fixed [0,1] support scale are honest; long chronology is dense. | Persistent episodes are shaded; supports are labelled as intensity, not probability. | PASS_DENSE_VARIANT | APPENDIX | RECORDED_IN_FINAL_FREEZE |
| figure_b_k5_2023_cooling_temporal_residual_fuzzy.png / .pdf | RQ3 | K5 pre-event residual and rule-support evolution at frozen scales. | HIGH | Adds case-specific temporal evidence not available in summary tables. | Readable linked panels, frozen limits, episode shading and [0,1] support axis. | No probability or diagnosis implication. | PASS | MAIN_CHAPTER | RECORDED_IN_FINAL_FREEZE |
| figure_b_k4_2024_low_pressure_temporal_residual_fuzzy.png / .pdf | RQ3 | K4-2024 temporal corroboration and changing fuzzy compatibility. | HIGH | Provides the trajectory behind the 14-day enrichment exception. | Readable linked panels, frozen limits, episode shading and [0,1] support axis. | Support overlap and outside-rule states remain visible. | PASS | MAIN_CHAPTER | RECORDED_IN_FINAL_FREEZE |
| figure_c_k4_2023_longitudinal.png / .pdf | RQ3 | One longitudinal K4 case shown as full chronology plus objective 30-day intervention zoom. | HIGH | Replaces the need to use the dense K4 Figure B in the main chapter. | Objective fixed zoom, readable legends and unstacked [0,1] support. | Telemetry gaps are not bridged or invented. | PASS | MAIN_CHAPTER | RECORDED_IN_FINAL_FREEZE |
| figure_d_pre_event_vs_background.png / .pdf | RQ3 | Long retrospective lead does not imply elevated event-specific episode frequency. | CRITICAL | Turns the detailed rate table into a direct cross-case comparison. | Raw rates remain primary; n and observed days accompany every bar; RR is secondary. | Same-turbine background and exposure are explicit. | PASS_AFTER_MINOR_LAYOUT_CORRECTION | MAIN_CHAPTER | RECORDED_IN_FINAL_FREEZE |
| figure_e_30_14_7_window_summary.png / .pdf | RQ3 | Separates requested-window data availability from alarm occupancy. | MEDIUM | Visually reinforces, but substantially repeats, the event-window table. | Hatching marks left truncation; actual/requested days are labelled; concepts use separate panels. | Partial windows cannot be mistaken for complete windows. | PASS_AFTER_MINOR_DISCLOSURE_CORRECTION | APPENDIX | RECORDED_IN_FINAL_FREEZE |
| figure_f_candidate_separation_state.png / .pdf | RQ3_FUZZY | All-zero support, positive exact ties and unique leaders are distinct reporting states. | HIGH | Adds categorical clarity beyond the landmark table. | Fixed support scale; categorical bands; no probability language. | A zero margin is visually separated into zero-support versus positive-tie states. | PASS | MAIN_CHAPTER | RECORDED_IN_FINAL_FREEZE |
| figure_g_evidence_ladder_matrix.png / .pdf | CROSS_RQ | Detection, temporal association, interpretation and mechanism isolation are not equivalent. | CRITICAL | Provides the only compact cross-RQ synthesis. | Descriptive states only; readable matrix; no numerical score. | Whole-case physical interpretation uses the complete objective trajectory. | PASS_AFTER_EVIDENCE_STATE_MICROFIX | MAIN_CHAPTER | RECORDED_IN_FINAL_FREEZE |

## RQ1 decision

Existing frozen figure reused: `outputs/kelmarsh_2022_2024/final_results_v1/plots/rq1_xgb_turbine_performance.png`. It is generated from frozen healthy-VALIDATION result rows and is already listed in the frozen results figure inventory as a main-text RQ1 figure. No `figure_rq1_nbm_validation` replacement was generated.

## Optional thermal residual-state trajectory

**NOT GENERATED - REDUNDANT.** The temporal residual panels, time-varying fuzzy-support panels, candidate-state figure and evidence ladder already communicate the observability limitation. A residual-state trajectory would add no frozen evidence and no permitted statistic.

## Selective main-chapter set

Use the reused RQ1 validation figure, Figure A, selected K5/K4-2024 Figure B panels, Figure C, Figure D, Figure F and Figure G. Keep dense K4 Figure B and Figure E in the appendix.
