# How one visit changes the next learned search

Using real Toyota HSR room surveys, we replay 11 windows of three visits to five rooms. The acquisition consists of opening the original point-cloud file of a requested surface. The recorded physical survey path is fixed. Once the learned reader signs a proposal, it writes that proposal's frozen DINOv2 feature, support and handcrafted appearance. It asks for the remembered support first next time. The outside-room features and cutoffs are fixed before seeing the held-out room.

|Primary cutoff, 176 follow-up target jobs|Verified exact|Other name|Unconfirmed|Scans purchased|Historical bytes|
|---|---:|---:|---:|---:|---:|
|Full updated reader|36|7|5|118|2,983,463|
|Full with historical restart|31|5|4|119|2,891,869|
|Full with one acquisition round|31|5|4|76|2,891,869|
|Four-bit reversible|36|7|5|118|2,000,973|
|Eight-bit reversible|36|7|5|118|1,403,881|
|Eight-bit permanent|35|6|5|114|1,163,232|
|Eight-bit direct approximation|37|7|5|118|906,531|

The full actor registers 83 distinct new records across windows, 62 of which are consulted later over 126 subsequent comparisons. Withholding one accepted update while preserving its observation and already issued report changes the next first request on 17 of 63 interventions, the next union of purchased scans on seven and the next target report on six. Separate interventions can overlap.

Four- and eight-bit reversible reads preserve every request, report and write at both cutoffs. Two newly written descriptors are among 162 full records reopened at eight bits and the primary cutoff. Direct eight-bit substitution changes one later first request and one report, with a net gain of one verified hit. Permanent eight-bit abstention changes three first requests and four reports. At nominal 90% full fusion records 12/0/0 on 125 scans and uses 2,925,814 B. Selective eight-bit uses 1,273,480 B. A separate scorer checked 1,997 rankings on each policy's own inputs. All 55 traces tested agreed. Another 22 runs removed every unneeded full file. Native point-cloud bytes and learned-history bytes are reported independently in results.json.

[Original ObChange scans, TU Wien](https://doi.org/10.48436/y3ggy-hxp10) · [DINOv2](https://github.com/facebookresearch/dinov2)
