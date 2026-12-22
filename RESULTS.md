# Guide to the results

## Read a journey time comparison

A row in [reference.csv](results/network/reference.csv) describes one permission option at one demand level. Match the network and demand scale before comparing options. In [protection.csv](results/network/protection.csv), also match the sampled context and the number of itineraries of each type. The scenarios use the same context identifiers for four and eight itineraries.

| Column | Interpretation |
| --- | --- |
| `occupation_seconds` | Equivalent seconds of approach capacity used by a take-off or landing. Ten seconds across half the capacity of an approach equal five approach-seconds. |
| `road_budget` | Upper limit on the share of road service available to site operations. A value of 0.6 means 60%. Actual use can be lower. In the protection table, zero identifies the road-only option. |
| `system_min`, `road_only_min` | Mean journey time in minutes for all travellers under the option and its road-only reference. |
| `system_change_pct` | Percentage change from the road-only mean. A negative value is a saving. |
| `conventional_change_pct` | Percentage change for conventional road users. |
| `largest_zone_change_pct` | Largest change in mean journey time for conventional drivers from any one origin zone. A positive value means that at least one zone loses time. |
| `largest_od_change_pct` | Largest percentage change for conventional drivers on any origin–destination pair. |
| `flight_share_pct` | Percentage of trips that include a flight. |
| `maximum_vc` | Highest ratio of road volume to capacity across links. |

## Check three findings

**Off-street access.** Select the rows labelled `Off-street` in [reference](results/network/reference.csv), [spare capacity](results/network/spare_capacity.csv), [waiting on the road](results/network/waiting_on_road.csv), [hourly delay](results/network/hourly_delay.csv) and [spatial distribution of flight capability](results/network/capability.csv). These tables contribute 6, 2, 12, 6 and 12 comparisons respectively. The system mean falls in 34 of the 38 comparisons.

**Time saved and time lost.** In [protection](results/network/protection.csv), select four itineraries. At a budget of 0.6, 51 contexts have a negative system change. In 41 of these, the largest origin-zone change exceeds 0.000001%. To check the selected budgets, take the lowest system mean in each context, including road travel alone. Where two means differ from the minimum by at most 0.00000001 minutes, choose the smaller budget. Of the 52 contexts that retain kerbside access, 42 have an increase in at least one origin zone. To apply a protection rule, first exclude options that exceed the tolerance for the protected journeys.

**Timing of an interruption.** In [point queue](results/network/point_queue.csv), set `volume_capacity` to 1.67. Each schedule closes the approach for a total of 360 seconds per hour. The incremental delay under the static Bureau of Public Roads function is 0.306 to 0.414 times the increment from the dynamic point queue. This comparison follows a single approach. [Hourly delay](results/network/hourly_delay.csv) compares network assignments under alternative link delay functions.

## Find the evidence for a table

| Question | Tables | Results |
| --- | --- | --- |
| What changes the mean journey time and the use of capacity? | C.1–C.4 | [Components](results/network/case_diagnostics.csv), [nominal comparisons](results/network/reference.csv), [spare capacity](results/network/spare_capacity.csv), [hourly delay](results/network/hourly_delay.csv) |
| How do site numbers, routes and budgets interact? | C.5–C.8 | [Retained routes](results/network/nested_itinerary_sensitivity.csv), [reselected routes](results/network/assignments.csv), [time per flight](results/network/journey_components.csv), [budget allocation](results/network/budget_allocation.csv) |
| When do time savings disappear? | C.9 | [Break-even values](results/network/crossings.csv), [points along each curve](results/network/occupation_scan.csv) |
| Which journeys become longer? | C.10, C.12–C.13 | [Burden by zone](results/network/burden_magnitude_summary.csv), [zone and OD comparisons](results/network/protection.csv), [choices by tolerance](results/network/policy_selection.csv) |
| What if flight capability is concentrated in certain origins or on long trips? | C.11 | [Spatial distribution](results/network/capability.csv) |
| Do the objective and route set affect decisions? | C.14–C.16 | [Inclusive cost](results/network/inclusive_decision_summary.csv), [route sets by context](results/network/k8_decisions_by_context.csv), [decision summary](results/network/k8_decision_summary.csv) |
| How sensitive are the results to traffic, distance and interruptions? | C.17–C.22 | [Road delay parameters](results/network/assignments.csv), [distance bands](results/network/nominal_flight_od_distance.csv), [distance and duration](results/network/targeted_sensitivity.csv), [waiting](results/network/waiting_on_road.csv), [busiest approach](results/network/busiest_approach.csv) |
| Which traffic observations enter the analysis? | E.1 | [Profile preparation](src/profiles.py) produces the local summary in `work/city/analysis/data_summary.csv` |
| How much approach capacity is required? | E.2 | [Hours, sites and capacity](results/cities/capacity_envelopes.csv) |
| How does closure timing affect delay? | E.3–E.4 | [Single approach](results/network/point_queue.csv), [grouped movements](results/network/closure_groups.csv), [city delays](results/cities/queue_summary.csv), [clustering](results/cities/clustering_summary.csv) |
| How much of the sample can be matched across years? | E.5 | [The matching analysis](src/timing.py) produces `work/city/analysis/paired_sample_coverage.csv` locally |
| How often does a rule based on 2024 traffic hold in 2025? | E.6 | [Matched hours](results/cities/temporal_transfer.csv), [hours close to the threshold](results/cities/paired_near_threshold.csv) |

## Count cases without counting a comparison twice

Table B.2 counts **7,294 network cases**. Several tables describe different outcomes of the same assignments. Their row counts overlap.

| Cases counted in the design | Number |
| --- | ---: |
| [Assignments](results/network/assignments.csv) from the five design files | 5,536 |
| Spare capacity | 54 |
| Break-even searches | 16 |
| Waiting on the road | 60 |
| Hourly queueing delay | 36 |
| Closure groups | 32 |
| City budget allocation | 16 |
| Spatial distribution of flight capability | 264 |
| Interruption on the busiest approach | 1,280 |

The 979 points in the occupation scan trace 16 curves. Each curve counts once. The protection comparisons reuse the original sampled assignments.

The five JSON Lines files in [design](design) specify one assignment per line. Match `id` and the design file name to [assignments.csv](results/network/assignments.csv). The main file has 3,212 cases. The other files cover eight itineraries (2,048), city budgets (72), retained itineraries (150) and distance or duration changes (54). The [field names](design/field_names.json) relate the internal comparison variables to the CSV headings.

The **396,000 city scenarios** form a separate analysis. The [closure design](design/closures.json) combines 330 directional profiles with eight capacities, three arrival multipliers and 50 schedules and arrival patterns. The city tables summarise groups of profiles. The `scope` column identifies the population used in each summary.
