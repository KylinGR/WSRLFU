# What happens after a justifiable first action?

A Go2 patrol can have two first actions that are justified for every admissible pair of camera reliabilities, yet no complete controller taking either can attain the reliability-aware optimum throughout the mission. At the dock, reading either historical bit costs no time and no explicit fee. After a side look it takes 12 simulated seconds. As lower/upper mismatch probabilities vary independently over [0,0.5]², the continuous fitted model permits either dock read in every case. Both root-constrained complete games still have positive minimax regret, 3.4243 seconds-equivalent. Histories report past shutter checks. A robot that reads one or both need not know how predictive those checks are of today’s two cameras. At a 0.5 mismatch an old bit gives no information about its camera’s current availability.

## Two source reliabilities and paid archive access

The root-only number allows the continuation to vary with the actual hidden reliability pair. The complete-policy number requires one deployable mixture of causal plans whose lookups, reads, side actions and terminal endorsements depend only on disclosed observations. Every active component is stored as a sealed dispatch table. A pre-mission coin chooses one table and stays with it for the mission. Its certified worst-case loss is measured against a controller that knows the two drift rates when it plans, while still having to buy archive facts and obtain a current physical view. Omission costs 90 and a wrong report 180, both in seconds-equivalent. Camera mismatches, prices and service latencies are simulated interventions. The fee adds to loss; elapsed native motion already includes every physical lookup delay.

| Dock / after-side latency | Explicit fee | Uniform first actions | Lowest first-action regret | Full deployable minimax | Roots and probabilities in one optimal mixture |
| --- | ---: | --- | ---: | ---: | --- |
| 0 / 12 | 0 | read lower, read upper | 0.0000 | 3.4243 | read lower (0.248), read lower (0.752) |
| 0 / 12 | 8 | none | 8.0000 | 6.7651 | read upper (0.085), read lower (0.374), side look (0.541) |
| 0 / 0 | 8 | none | 0.0600 | 6.3878 | side look (0.463), side look (0.313), side look (0.224) |
| 4 / offline | 8 | none | 9.2883 | 5.4540 | read lower (0.413), side look (0.587) |


For (0,0) with fee 8, the first-action worst-case regret of the side look is only 0.060 seconds-equivalent. Committing to that first action and then executing an unknown-δ policy still incurs minimax regret 6.3878. The three mixed components in this condition start by side-looking but make different later decisions. For (0,12)/8 the choice of the first action itself varies meaningfully; the minimax mixture can start with either archive read or with the side look. In (0,12)/0 lower-first and upper-first tie for a specific operational reason: both free records can be obtained before departure. This result alone does not establish universal optimality for a nontrivial physical movement.

## Full held-out physical branches

All 1,152 native trajectory branches from the 12 registered evaluation layouts, each with both wings, remain in the analysis. The evaluator separately varies both shutter flip probabilities, holding complete controllers frozen. Physical trajectories are from simulation; conditional shutters and cargo renders on a given pose do not multiply the independent layout count. The first table gives the largest held-out cost excess over the information-privileged controller fit on the six training layouts over the seven registered shift points. This held-out comparison can be negative at individual shifts: an oracle fit on training need not be optimal on evaluation. It is distinct from the fitted minimax guarantee over the entire rectangle.

| Dock / after-side | Fee | Minimax | Center-only plan | Zero-drift plan | Always pass | Known-δ fitted reference |
|---|---:|---:|---:|---:|---:|---:|
| 0 / 12 | 0 | 3.4274 | 4.2742 | 4.2742 | 27.7271 | 0.0000 |
| 0 / 12 | 8 | 6.9090 | 11.4835 | 16.6415 | 13.7977 | 0.0000 |
| 0 / 0 | 8 | 6.4040 | 7.7121 | 14.0483 | 16.3908 | 0.0000 |
| 4 / offline | 8 | 5.6262 | 9.5817 | 12.9183 | 11.8958 | 0.0000 |

Every registered shift below uses dock/after-side (0,12) with fee 8. Signed and omitted columns are exact expectations under the initial mixture and specified shutter probabilities, using the original branch observations. Full absolute losses, elapsed seconds, fees, reads, identity outcomes, layout-level paired differences and estimates for every forced root are in `heldout.json`.

| Lower δ | Upper δ | Minimax loss | Known-δ fitted loss | Held-out hindsight loss | Minimax excess | Center excess | Zero-drift excess | Expected reads | Correct / omitted / wrong |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0000 | 0.0000 | 86.4680 | 79.5590 | 79.5590 | 6.9090 | 11.4835 | 0.0000 | 0.5016 | 0.412 / 0.588 / 0.000 |
| 0.0000 | 0.5000 | 87.4259 | 80.6054 | 80.6054 | 6.8205 | 10.4371 | 4.5785 | 0.5016 | 0.401 / 0.599 / 0.000 |
| 0.5000 | 0.0000 | 95.8392 | 88.9496 | 88.9496 | 6.8897 | 2.0929 | 13.1094 | 0.5016 | 0.307 / 0.693 / 0.000 |
| 0.5000 | 0.5000 | 96.7972 | 91.0425 | 91.0425 | 5.7547 | 0.0000 | 16.6415 | 0.5016 | 0.297 / 0.703 / 0.000 |
| 0.2500 | 0.2500 | 91.6326 | 91.0425 | 91.0425 | 0.5901 | 0.0000 | 2.5790 | 0.5016 | 0.354 / 0.646 / 0.000 |
| 0.1000 | 0.4000 | 89.1086 | 85.1054 | 85.1054 | 4.0032 | 5.9371 | 3.4535 | 0.5016 | 0.382 / 0.618 / 0.000 |
| 0.4000 | 0.1000 | 94.1566 | 91.0425 | 91.0425 | 3.1141 | 0.0000 | 7.6415 | 0.5016 | 0.326 / 0.674 / 0.000 |

The seven-shift maximum for a deterministic baseline or frozen mixture versus the seven δ-aware **training** policies is descriptive. The exact worst-case held-out excess relative to the oracle fitted on all test branches also occurs at a vertex, given the held-out affine policy model and concave value. The JSON supplies that privileged ceiling separately. Lookup usage and motion time measure different quantities. The minimax rule seeks smaller worst-case excess, not success at every single shift or accuracy superior to the information-privileged oracle.

## Actual deployment of the frozen mixture and numerical checks

A fresh MuJoCo run used (0,12)/8 with lower/upper mismatch .10/.40 on all three reserved live layouts, both wings, and all four old bit pairs. Each of 24 missions drew one sealed controller independently of its hidden shutters. Across them the Go2 actually started with 13 side looks, nine lower reads and two upper reads. It performed 12 paid historical lookups, issued eight correct named receipts and left 16 unsigned; there were zero wrong signatures. Mean loss was 91.81. The 13 transmitted terminal-frame digests matched native pixel reconstructions. Nine action-identical missions in independently integrated native runs matched complete trajectory digests, carriage dynamics and elapsed times. These small, seeded physical simulations demonstrate executability, not population-level ordering of the approaches.

Across the four services and root constraints, an independent raw latent-world implementation verified 28 lower/upper bound pairs and 196 full action values. The largest disagreement was 1.49e-12; the greatest gap in the independently recomputed lower/upper bounds was 1.56e-12. A separate three-plan example has an exactly optimal common first move and full-game regret 0.5, requiring a mixture of three whole plans. Ninety further constrained/unconstrained small contingent-game values matched complete enumeration within 2.3e−16. In the Go2 models all 28 games needed at most three plans. The three-plan case is an upper bound in two dimensions and a sharp worst-case statement; minimum support was not established for every native model.

`THEORY.md` proves the minimax dual, affineness and support bound, including where they fail. `PROTOCOL.md`, `dispatch.sha256` and `live.sha256` specify what was frozen at each stage. No physical hardware mission was rerun.
