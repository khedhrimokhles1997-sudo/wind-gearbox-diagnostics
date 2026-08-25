# Final reporting V2 alarm burden

Alarm hours use the canonical timestamp-level persistent alarm mask; episode count and duration use the frozen final episode representation.

| Strategy | PersistentEpisodeCount | ObservedTurbineYears | EpisodesPerTurbineYear | TotalAlarmHours | AlarmHoursPerTurbineYear | ValidObservedHours | AlarmOccupancyPct | MedianEpisodeDurationHours | P90EpisodeDurationHours | MaximumEpisodeDurationHours | AlarmHourBasis | EpisodeBasis | EpisodeRateChangeVsIndependentPct | AlarmHoursChangeVsIndependentPct | OccupancyChangeVsIndependentPct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| independent_union | 25 | 0.759069 | 32.9351 | 46.8333 | 61.6984 | 6654 | 0.703837 | 1.83333 | 3.26667 | 3.5 | CANONICAL_TIMESTAMP_LEVEL_PERSISTENT_ALARM_MASK | FROZEN_FINAL_PERSISTENCE_QUALIFIED_EPISODES | 0 | 0 | 0 |
| coordinated_same_direction | 24 | 0.759069 | 31.6177 | 45.6667 | 60.1614 | 6654 | 0.686304 | 1.58333 | 3.35 | 4.33333 | CANONICAL_TIMESTAMP_LEVEL_PERSISTENT_ALARM_MASK | FROZEN_FINAL_PERSISTENCE_QUALIFIED_EPISODES | -4 | -2.4911 | -2.4911 |
