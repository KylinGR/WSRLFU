# A three-storey Go2 patrol that answers a priority question

The same simulated Go2 visits either floors 1→2→3 or floors 3→2→1. On each route it may pay for two optical readings at the origin. It then travels through the other two landings and reads their instruments. At the final landing an independently issued order requests the lowest floor with an alert, or the highest; both allow the answer “none”. When the robot passed the origin and a report remains unresolved, it can travel back, take a real reading, and return to its endpoint. The two instructions change which observations suffice to name a floor. They leave the six binary facts, prices of physical actions, route, request probability (one quarter) and service endpoint unchanged.

## Prespecified test

The study generated 320 new layouts, in five balanced blocks covering all 64 six-bit worlds, with six paired physical branches per layout. Of 1,920 simulated shifts, 1,670 finished. Every failure remained in the analysis. Mission loss is elapsed seconds plus 120 seconds when physical delivery or the requested report fails. The primary contrast is the mean cost of inspecting early minus the cost of passing and conditionally returning. A positive margin favors passing.

| Travel | Requested floor | Early minus pass, seconds | Simultaneous 95% interval | Return after passing, conditional on an order |
|---|---|---:|---:|---:|
| Up | Lowest alert | −4.668 | [−12.469, 3.132] | 75.94% |
| Up | Highest alert | 4.742 | [−3.450, 12.933] | 3.75% |
| Down | Lowest alert | 0.044 | [−1.403, 1.491] | 6.25% |
| Down | Highest alert | −11.991 | [−13.270, −10.711] | 98.75% |

All four point estimates had their predicted sign. Only the downhill, highest-alert interval excluded zero. **The prespecified four-direction test failed.** A 0.044-second difference offered little practical separation between the two first actions in the downhill, lowest-alert condition. Motor failures widened the uphill intervals. The saved per-path records, physical failures, and sensitivity curves allow the costs of motion and reporting to be examined separately.

Changing priority did alter the value of an origin reading. A post hoc paired comparison of the lowest- versus highest-priority margins was −9.410 seconds going up and +12.035 seconds going down, with joint intervals [−10.087, −8.734] and [11.773, 12.297]. For the uphill route, the 5.237-second early inspection and service surcharge was common to both questions. Avoiding the costly conditional return recovered 9.906 seconds when the order named the lowest floor and 0.496 seconds when it named the highest. These paired comparisons motivated a separately registered confirmation on fresh layouts.

At 2.7 m floor spacing, the rendered shift from held-out layout 0 reached dispatch after 45.82 simulated seconds. On its paid readings the robot could name floor 3 for the highest-alert job. For the lowest-alert job it returned to the origin, found floor 1 alerted, and reached its service endpoint at 99.46 seconds. The direct route ended at 46.74 seconds. The figure traces both physical paths.

## What was checked

An independent implementation derived the response exclusively from the fields that had been bought and checked all 320 layouts, the invariance of the two rank distributions, and the dependence of the return on the actual dispatch evidence. A separate integration drove the decision at dispatch on the first sixteen layouts, both route directions and each of two orders or no order. All 96 paths exactly matched the recorded motor states and sensor events, including the fifteen unserved runs; 81 callbacks were reached, 27 elected to return, and 58,071 samples were checked. A separate transport audit checked all 4,948 started and completed lift legs and 296,653 paired telemetry prefix samples. At least one foot contacted the lift on 234,402 of 234,404 in-transport samples. The greatest gate displacement from closed during transport was 0.00501 m, and the lowest mean foot normal load over any ride was 133.87 N. The simulator uses a free-base quadruped and a load-bearing actuated car. The selected tasks are controlled instrument inspections in this building model.

The exact certificate enumeration, the external online PO-UCT comparison and the independently registered confirmation have distinct endpoints. Their documents and outputs are shipped with the paper. The external comparison explicitly reports when generic search matched the proposed rule.
