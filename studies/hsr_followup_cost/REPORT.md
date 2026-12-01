# The next patrol can answer a standing work order

A Toyota HSR had seen a named object before. At a later due visit, the archived patrol did not localize it. We gave an operator-facing work order a second instruction: “Also notify me the next time you observe its location.” Its receiver either closes the subscription on a report of room-wide absence or keeps the subscription open on an unresolved report. Both receivers consume the same previously purchased observations. This is an intervention on the receiving software applied to real observations. The robot had already driven its route, and the location reader in this experiment uses publisher annotations. The operator contract and its preferences were specified for the experiment. [ObChange source data](https://doi.org/10.48436/y3ggy-hxp10)

Of 31 dated work orders where the previous replay writers had disagreed, 25 had at least one further recorded patrol. Eight subscriptions obtained a current location on that next patrol. A ninth got one on the second patrol. The job never triggered its own surface purchase before or at the first notification. Six work orders were already at the end of the room's recording. Eight of the nine notifications concern orders whose physical status on the original due visit remained unadjudicated. The new observations supplied a later location. They do not resolve the historical gap.

| Observation horizon after the due date | Orders with complete follow-up | First locations delivered among all 31 | Delivered among those with complete follow-up | Pending order × attended patrols, all 31 |
|---|---:|---:|---:|---:|
| Next patrol | 25 | 8 | 8 / 25 | 25 |
| Next two patrols | 13 | 9 | 5 / 13 | 34 |
| Through the last recorded patrol of each room | 31 finite records | 9 | 9 / 31 | 37 |

The numbers of orders with 0, 1, 2 or 3 available subsequent patrols were 6, 12, 8 and 5. The two-patrol numerator includes four notifications before the recording ended for jobs that had less than two patrols of follow-up. No completion-time distribution beyond the observed horizons is identified. Six additional jobs without a notification had a qualifying location on an unpurchased surface during later patrols; ten had some later room-wide witness including floor-marked points. When restricting to the first changed order per room/name, eight of 19 obtained a later notification. Overlapping work orders share dates and observations.

The baseline team spent 38 shared surface purchases in the common prefix, 89 in the original two follow-ups and 30 when continued until the final recorded patrol. Both subscriber policies consume that identical 157-purchase schedule; keeping the subscription open generated zero additional reads. These counts describe replay windows, some from the same room and date. The receiver that permanently closed the subscription received zero callbacks. When the client automatically reissued every closed order at subsequent patrols, both report writers produced the same nine callbacks with identical dates, support identities and positions. The difference in service therefore depends on what the recipient actually does with the report.

## What the experiment can price

Let Y_i be the actual presence of name i on its own due date and P the orders positively witnessed in that room then. There are ten such orders. The other 21 have free binary states under the evidence assumptions. Let A_i be the indicator of a later delivered current-location notification and K_i the number of subsequent patrols actually attended by that open subscription through its first receipt or the finite horizon. W_i prices a falsely reported absence; M_i prices an unresolved due report. B_i values a later notification under this particular standing order, and h_i(j) charges for keeping it pending through attended patrol j. A correct absence costs zero. A signed later location can be useful even when earlier truth stays unknown. The experiment measures A_i and K_i. The four tariffs are inputs from the requester.

Under this loss, define F = sum over i of [B_i A_i − M_i − sum over j ≤ K_i of h_i(j)]. The identified savings from open versus terminal are

    [ F + sum over i in P of W_i,    F + sum over all i of W_i ].

To prove sharpness, the only remaining term is sum_i W_i Y_i. A positive witness fixes Y_i=1. Each unknown due entry has a distinct room/name/date, and no across-date occupancy or object-conservation constraints have been asserted. All unknown Y_i can therefore be set to zero or to one without changing any measured observation; nonnegative W_i makes those completions attain the two endpoints. The interval is the sharp envelope; the set of possible outcomes inside it may be discrete. The proof is unchanged by order-dependent cash values or time-varying holding prices.

For uniform tariffs over the recorded histories this yields [10W − 31M + 9B − 37h, 31W − 31M + 9B − 37h]. If only the next patrol matters, the corresponding coefficients are 8B − 25h. Above both horizons the due-date component stays unchanged. For a client that automatically reissues every order both versions deliver the same notifications, so the callback difference vanishes. When modeling that client, its own waiting costs must also be specified for both queues. The data do not establish an operator's W, M, B or h.

## Reproduction

Use the frozen HSR support observations and H2/H3 trace reconstructed from the source archive with the public v8 HSR recipe. The scripts use NumPy. The separate numerical check uses SciPy.

    python3 studies/hsr_followup_cost/followup.py ObChange.zip studies/obchange_reopened_positions/observations.json studies/hsr_semantic_memory/traces.json.gz recomputed.json
    python3 studies/hsr_followup_cost/verify.py ObChange.zip studies/obchange_reopened_positions/observations.json studies/hsr_semantic_memory/traces.json.gz recomputed.json reverified.json
    cmp recomputed.json studies/hsr_followup_cost/results.json
    cmp reverified.json studies/hsr_followup_cost/verification.json

The source check rebuilds support names and locations from the 104 native mask files and associated PCD XYZ rows, including positive floor evidence for the due-date scope check. All 11 H2 and six available H3 whole-cohort prefixes matched the prior frozen trace. The verifier independently reconstructs the support rankings, shared access rounds and memory transitions of all 11 cohorts, matching all 40 date windows and 157 purchases. Six nonuniform linear programs and six direct endpoint completions validate the reported bound for three horizons.

For user-supplied prices, append `--ticket-manifest local-keys.json` to the first command to produce the 31 locally keyed records. Prepare a JSON object with the same keys. Assign a nonnegative W, M and B and either a constant h or a list of h values for the successive recorded visits to each key. Run the first command with `--tariffs prices.json` and a separate output path. By default the release provides only aggregate counts and fingerprints.
