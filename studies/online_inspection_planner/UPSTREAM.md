# Solver provenance

We use Kaiyu Zheng and colleagues' released PO-UCT implementation in the pomdp_py package. The upstream Cython search, rollout expansion, UCB decisions and final action selection run unchanged. The original PyPI sdist and official Linux CPython 3.10 x86-64 wheel are retained under vendor with their original MIT copyright and permission notice. The root sampling and the inspection simulator are supplied through the published black-box model API. The experiment uses exact public belief updates. Silver and Veness introduced Monte-Carlo planning in large POMDPs; this binary is the independently maintained H2R implementation of PO-UCT.

* [Upstream solver documentation](https://h2r.github.io/pomdp-py/html/existing_solvers.html)
* [Source and MIT license](https://github.com/h2r/pomdp-py)
* [Official release 1.3.5.1](https://pypi.org/project/pomdp-py/1.3.5.1/)
* [Silver and Veness, 2010](https://proceedings.neurips.cc/paper/2010/hash/edfbe1afcf9246bb0d40eb4d8027d90f-Abstract.html)

The Laouar–Ho–Sunberg VOIMCP manuscript gives an algorithm and empirical results. The authors' public lab repository at revision b367b889abc302f2a6234481de7d2958de30d109 contained LICENSE, README.md and supplementary.pdf on the only advertised branch on 2026-11-30. It provided no executable solver at that revision. The reported solver here is PO-UCT. [VOIMCP paper](https://arxiv.org/abs/2604.01434) · [Authors' pinned repository](https://github.com/CU-ADCL/ICAPS2026-VOIMCP/tree/b367b889abc302f2a6234481de7d2958de30d109)
