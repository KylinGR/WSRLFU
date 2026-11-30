# When one station is enough

## What counts as a certificate

The latent pair of finite symbols has a specified joint distribution. After an accepted observation the site returns its full value. A certificate is a partial assignment on which the requested answer is constant over positive-probability completions, and which contains every receipt mandated by the question. Prior support restrictions used this way must be known structural constraints. An unobserved value in a finite training sample is insufficient to remove that value from support. The question is initially unresolved. Full raw reporting requires genuine receipts from both sites even if one logically predicts the other. In the ordinary four-bit OR example, the observed positive, or four verified zeros, supplies the certificate.

Let h_i be the probability that observing i alone gives a certificate. Either station may have a different symbol prior, price and certificate mass. Symbols need not be independent. An early attempt at i costs a_i, succeeds with probability α_i, and returns the same uninformative erasure otherwise. Acceptance is independent of the world, the order, the future request and all other early acceptance outcomes. Each available station allows one early attempt; late visits are exact and a previously erased station can be measured again. All prices are positive. The independent task is issued upstairs with probability p. A neutral journey from downstairs to this dispatch/terminal location is mandatory in both treatments; its common cost is subtracted. A return trip downstairs costs K; a visit to both sites downstairs shares it. Split places only B upstairs, so only A is available on the first pass.

## Exact first action values

Write j=1−i and distinguish colocated (C) and split (S). A pass pays P_g=pL_g, with

    L_C = min_i [K + b_i + (1−h_i)b_j]
    L_S = min[K + b_A + (1−h_A)b_B, b_B + (1−h_B)(K+b_A)].

Here b_i is the price of a verified late read. A late site directly settles the task with probability h_i. Any unresolved case needs exactly the one remaining site. If A is read first when split, the return to the upstairs terminal is already owed. If B is read first when split, the lower-floor round trip is paid only in cases B leaves unresolved.

Forced early inspection in the split costs

    E_S = a_A + p[α_A(1−h_A)b_B + (1−α_A)L_S].

An accepted early A may leave B owed upstairs. An uninformative erasure leaves the original late problem. Colocated forced early inspection has value

    U_j = min[p(K+b_j), a_j+(1−α_j)p(K+b_j)]
    W_j = min[p L_C, a_j+p(α_j(1−h_j)(K+b_i)+(1−α_j)L_C)]
    E_C = min_i [a_i + α_i(1−h_i)U_j + (1−α_i)W_j].

After an accepted but insufficient i, a successful early j completes the task. Otherwise a request requires a downstairs trip for j. After an erased i, either leave or pay for j. If j succeeds but is insufficient, only i is owed. If j also erases, both are owed. These alternatives exhaust the admissible first and second choices. Their minimum proves the equations. The coarsening retains all first-action values because the remaining required acquisitions have the same price for *every* symbol in the unresolved branch. If a travel or sensing price depends on which symbol was seen, this sufficiency need not hold.

Let D=E−P. The requested strict crossover is equivalent to the four inequalities D_C(raw)>0, D_C(question)<0, D_S(raw)<0, D_S(question)>0. This is an easily evaluated exact test for commissioned receipt policies in the stated model. It neither promises a window for every query nor identifies value under informative erasures or state-dependent access. At fixed support, distributions that give the same h_A,h_B have the same two initial values, even with different correlations. Changing support can change the certificate itself. Soft correlations alone never authorize a fact.

## A calibration certificate for the reliable equal-price case

For α_A=α_B=1, a_i=b_i=c and d=(1−p)c, a strictly favorable raw early inspection when split requires pK>d. In this region the margins, in (colocated raw, colocated requested predicate, split raw, split requested predicate) order, equal

    2d−pK,
    (2−max(h_A,h_B))d−pK,
    d−pK,
    d−pK+p max(0,h_B(K+c)−h_A c).

The second expression follows because another early receipt is cheaper than a requested later return (p(K+c)>c). The last retains the better of both late orders, including the case when first visiting A is cheaper. Solving the signs gives an exact open rate interval, or the empty set if its ends meet or reverse:

    lower = (2−max(h_A,h_B))c / [K+(2−max(h_A,h_B))c],
    upper = min{2c/(K+2c), c/[c(1+h_A−h_B)+(1−h_B)K]}.

If the second denominator vanishes (h_A=0,h_B=1), interpret its upper bound as positive infinity. In particular, with independent calibration worlds and exact labels let I_A,I_B be simultaneous two-sided binomial coverage intervals for h_A,h_B. The upper bound on lower follows by using max(inf I_A,inf I_B); the lower bound on upper uses sup I_A,inf I_B. A strict interval between the resulting bounds certifies all four directions simultaneously at every p on the same event, including data-selected p. The costs here are parameters, not a confidence interval for actual motor work.

The analogous c/K sensitivity at fixed p and equal h follows by the dimensionless change x=p/[(1−p)(c/K)]. If h=.75, the strict interval is (p/[2(1−p)],p/[1.25(1−p)]). More generally when h_A and h_B differ the exact test is the four displayed margins. The perfect-receipt example with a genuine ternary answer q=min(2,max(A,B)) under independent uniform four-level severities has h_A=h_B=.5. Its permissible x range is (1.5,2). For q=1[A+B≥3], h_A=h_B=.25 and no strictly favorable interval exists with these symmetric costs. With priority reporting A's exact observed severity, B alone can never settle the request. More generally, whenever h_B=0, subtracting the split costs gives exactly D_S=a_A−p α_A(K+b_A), independent of h_A. Therefore raw and this question have identical split margins for every p, permitted positive tariff and response probability. A strict opposite recommendation in the split is impossible.

## Soundness, missing receipts and confidence miscalibration

A bit guessed with 95% confidence is insufficient for the hard rule. A verified null is a measured symbol; an erasure discloses no symbol. To estimate h in advance, draw independent labelled terrains from the intended population, acquire each full verified block and score the predeclared singleton/mandatory-receipt predicate on that block. This requires known support or an externally validated certificate rule. Use entire terrains as the units. Per-site probabilities of early acceptance can be estimated on the same terrains using the predeclared attempt; for a joint confidence set for h_A,h_B,α_A,α_B, allocate total failure probability .05 over four two-sided binomial bounds (tail .05/8). Arbitrary within-terrain dependence is allowed for marginal coverage; these intervals do not test whether acceptance is independent of the world or the underlying bits.

For uncontrolled misreports, define an independently audited potential-outcome event that *any* potentially used accepted receipt in a terrain is wrong relative to gold. If this event has probability e and an ideal trace without corruptions can be coupled to the actual trace until the first wrong receipt (the same actual accept/erase pattern), the probability of a wrong reported factual answer is at most e. An adaptive read selected for its observed outcomes can defeat a guarantee derived from a marginal, nonrandom subset of observed receipts. Audit all candidate reads on each sampled terrain, or use valid selection-conditional bounds on a prespecified finite number of attempts. Zero failures on n independent iid terrains gives a one-sided 95% upper bound 1−.05^(1/n). If sampling equal numbers by three heights with unconstrained group risks, simultaneous 95% zero-failure bounds use 1−(.05/3)^(1/n_g) within each height; their equal-weight average bounds population risk for the uniform height mixture. These formulas explain what a fresh gold study would establish. They do not promote the synthetic acceptance assumptions to calibrated real-world facts.

If all constrained policies have costs within an interval of width B even under failure, this coupling bounds the absolute expected-cost change for each fixed policy by B e. The same uniform bound passes through the infimum over an unchanged policy menu. Thus a strict priced margin exceeding 2B e in magnitude is stable to such contamination, with the same sign. This sensitivity bound compares policies allowed to terminate with a possibly wrong verified-looking receipt and a bounded consequence. A positive corruption probability does not satisfy an absolute soundness requirement; an independent verification channel is needed for zero unsafe factual commitments.
