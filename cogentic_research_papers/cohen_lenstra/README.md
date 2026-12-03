# Cohen–Lenstra Heuristics

This directory points to results in arithmetic statistics obtained by Google
DeepMind's Superhuman Reasoning team in collaboration with the Cogentic team,
hosted at
[google-deepmind/superhuman/cohen_lenstra](https://github.com/google-deepmind/superhuman/tree/main/cohen_lenstra).

*   A [proof](https://github.com/google-deepmind/superhuman/blob/main/cohen_lenstra/average_5_torsion.pdf)
    (*The average 5-torsion in class groups of imaginary quadratic fields*) that
    the average size of the $5$-torsion subgroup in class groups of imaginary
    quadratic fields equals $2$, as predicted by the Cohen–Lenstra heuristics.
*   A [proof](https://github.com/google-deepmind/superhuman/blob/main/cohen_lenstra/second_moment_3_torsion.pdf)
    (*The second moment of the 3-torsion in class groups of quadratic fields is
    bounded*) that the second moment of the $3$-torsion in class groups of
    quadratic fields is bounded, showing in particular that $3$ divides the
    class number of a positive proportion of both real and imaginary quadratic
    fields.

## Human–AI Collaboration

These papers were obtained by the Cogentic harness
([arXiv:2609.40324](https://arxiv.org/abs/2609.40324)) in collaboration with
Carlo Pagano (Google DeepMind and Concordia University). Both the initial
breakthrough and the subsequent advances were achieved by Cogentic, steered by
Pagano, who (also with the help of Aletheia 2, a sequel to
[arXiv:2602.10177](https://arxiv.org/abs/2602.10177)) found a flexible
generalization of Cogentic's concepts to guide it to these results. All work
used an internal version of Gemini 4 and was carried out as part of the
Discovery Strike effort, led by Thang Luong.

The Cogentic harness was built by Yang Cai, Vineet Gupta, Yanchen Jiang,
Christopher Liaw, Aranyak Mehta, Grigoris Velegkas, and Di Wang (Google Research
and Google DeepMind; Yang Cai is also affiliated with Yale University).

## Lean 4 Formalization

The Lean 4 formalizations of the main theorems of both papers (verified with no
custom axioms beyond Lean 4's standard axioms) were obtained entirely by the
Cogentic harness. The Lean 4 code will be added to
[google-deepmind/superhuman/cohen_lenstra](https://github.com/google-deepmind/superhuman/tree/main/cohen_lenstra)
shortly.

## License and disclaimer

Copyright 2026 Google LLC

The contents of this directory are released under the
[Apache 2.0 license](https://github.com/google-research/google-research/blob/master/LICENSE).
See the top-level
[google-research repository](https://github.com/google-research/google-research)
for details, and see
[google-deepmind/superhuman/cohen_lenstra](https://github.com/google-deepmind/superhuman/tree/main/cohen_lenstra)
for the Apache 2.0 and CC-BY 4.0 license terms of the hosted materials.

This is not an official Google product.
