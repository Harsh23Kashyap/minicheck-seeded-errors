# IDEAS

## Candidates

1. Seeded-versus-natural recall gap (chosen). Seed number, date, same-document entity and negation edits into supported claims MiniCheck-FT5 accepts, and compare its recall on them with its recall on the human-labelled unsupported claims of the same datasets. Then test whether the seeded catch rate, used as an error-seeding estimator, recovers the true number of natural misses.
2. Threshold transfer. Tune the threshold on validation splits and test whether the 0.4-point gain of Table 7 holds on each of the three public datasets separately, with intervals. Small expected effect; Table 7 already reports it.
3. Document-format sensitivity. Score WiCE with evidence sentences joined by newlines against spaces, and AggreFact-CNN summaries as one claim against per sentence. This tests an undocumented preprocessing choice, not a scientific question.
4. Calibration audit. Measure whether MiniCheck's support probability is calibrated (reliability curve, expected calibration error) on the three datasets. Useful for question 1 (when to act on a score) but does not test whether seeded errors stand in for natural ones.
5. Chunk-boundary stress test. Move the evidence sentence across a 500-word chunk boundary and measure the drop in support probability. Tests the max-over-chunks rule; the paper names multi-document reasoning as a limitation.
6. Label-free miss estimate from the checker's own probabilities. Sum (1 minus support probability) over accepted claims as an estimate of the natural misses. Kept as the control for candidate 1, not as a separate study.

## Novelty check

About 10 minutes of search on 2026-12-09 (Exa web search, ACL Anthology abstract pages). Queries: seeded or injected errors against natural hallucinations for factual consistency checkers; perturbation robustness of factuality metrics with entity swap, negation and number change. Closest work found:

- Chen, Liu, Qiu, "Are Factuality Checkers Reliable? Adversarial Meta-evaluation of Factuality in Summarization", Findings of EMNLP 2021, https://doi.org/10.18653/v1/2021.findings-emnlp.179. Adversarial entity and number replacements from the source document; reports checker accuracy on transformed claims only.
- Ma et al., "BUMP: A Benchmark of Unfaithful Minimal Pairs", ACL 2023, https://arxiv.org/abs/2212.09955. Human-written minimal edits; notes model-generated errors differ from human ones. No comparison with natural errors on the same documents and no miss estimate.
- Ramprasad and Wallace, "Do Automatic Factuality Metrics Measure Factuality? A Critical Evaluation", NeurIPS 2025, https://arxiv.org/abs/2411.16638. Benign and corrective edits; MiniCheck reacts to meaning-preserving negation. Looks at false alarms and gaming.
- Godbole and Jia, "Verify with Caution: The Pitfalls of Relying on Imperfect Factuality Metrics", Findings of ACL 2025, https://aclanthology.org/2025.findings-acl.1175/. Metrics misestimate system-level factual accuracy; error seeding is not tested.
- Luo et al., "On the Intractability to Synthesize Factual Inconsistencies in Summarization", Findings of EACL 2024, https://aclanthology.org/2024.findings-eacl.69/. Synthetic methods miss coreference and discourse errors; no recall gap on shared documents.
- "Can We Trust the Judges? Validation of Factuality Evaluation Methods via Answer Perturbation", arXiv 2609.15561v1 (Sep 2026; first listed author Sarra Gharsallah, full author list not checked), https://arxiv.org/abs/2609.15561. Graded LLM perturbations of QA answers, validated against expert-written perturbations; correlation with perturbation level, not recall against natural errors.

Second pass, same day (stages 4 to 8 restart), about 10 more minutes. Queries: synthetic perturbed errors against naturally occurring summary errors for one checker; error seeding or fault injection to estimate undetected errors of a hallucination detector. Five more papers:

- Goyal and Durrett, "Annotating and Modeling Fine-grained Factuality in Summarization", NAACL 2021, https://aclanthology.org/2021.naacl-main.114/. The closest prior evidence, from this lab: checkers trained on entity-centric or generation-centric synthetic errors score "consistently over 90%" on held-out synthetic data but about 75% balanced accuracy on human-annotated CNN/DM errors, and near the majority baseline on XSum. That is a train-test distribution gap for checkers trained on the synthetic data. It does not seed errors into claims an off-the-shelf checker accepts, and it does not test the seeded catch rate as an estimator of missed natural errors.
- Tang et al., "Understanding Factual Errors in Summarization: Errors, Summarizers, Datasets, Error Detectors", ACL 2023, https://doi.org/10.18653/v1/2023.acl-long.650 (Durrett is a co-author). The AggreFact benchmark this study uses; reports per error-type detector performance on natural errors only.
- Kamoi et al., "Evaluating LLMs at Detecting Errors in LLM Responses" (ReaLMistake), https://arxiv.org/abs/2404.03602. Natural LLM errors with expert labels; low detector recall. No seeded comparison.
- Just et al., "Are Mutants a Valid Substitute for Real Faults in Software Testing?", FSE 2014, https://doi.org/10.1145/2635868.2635929. The software-testing version of this question: on 357 real faults in 5 programs, mutant detection correlates with real-fault detection, 73% of real faults are coupled to mutants and 17% to none. A correlation across test suites, not a per-checker recall gap, and not about text.
- "trajectory-judge: What Outcome-Only LLM Judges Miss on Agent Trajectories", arXiv 2609.00038v2 (Oct 2026; authors not checked), https://arxiv.org/abs/2609.00038. Injected faults into agent runs; argues recall on injected faults should be paired with the clean parent's flag rate. In this study every seeded claim comes from a parent the checker accepted, so seeded recall is already a paired quantity (the parent's flag rate is 0 by construction).

Software error seeding itself (Mills, IBM 1972, as summarised at https://sqrbok.github.io/content/verif/inspection/defect-seeding.html) states the assumption tested here: planted defects must be as hard to find as real ones, and "Artificial defects tend to be simpler and more visible; then F P / P is too high and N too low". That page also says it holds no empirical study of seeding accuracy.

Over the 11 papers, none measures one checker's recall on seeded and on natural errors over the same documents, and none tests the error-seeding estimate of missed errors against a known count. Goyal and Durrett (2021) is the nearest and must be cited as the prior result this study extends. Both searches were short and English-only, so a closer paper may exist.

## Chosen hypothesis

Mechanism. MiniCheck-FT5 decides support by cross-encoding the claim with each document chunk. A local edit (a changed number, a shifted year, a swapped name, an inserted "not") leaves the rest of the claim matched word for word to the document while one token contradicts a token the document contains. Natural LLM errors on these datasets are mostly unsupported additions, merged facts or inferences across sentences (the paper's Figure 2 example), with no single contradicting token. So the checker should catch seeded edits more often than natural errors.

Prediction. Pooled seeded recall exceeds natural recall by at least 10 points, with the 95% document-cluster interval above zero, and the error-seeding estimator (natural caught divided by seeded catch rate) undercounts the true natural errors, so it underestimates misses. Negation may differ from the other three types: Ramprasad and Wallace report MiniCheck reacts strongly to negation words, which would raise its seeded recall further.

Outcomes that can be told apart:

- Gap at least 10 points with the interval above zero: seeded errors overstate the catch rate; the paper's concern holds and is now quantified.
- Gap inside plus or minus 5 points with the whole interval inside the margin: seeded errors are a usable stand-in for this checker on these datasets.
- Gap at most minus 10 points with the interval below zero: seeded errors are harder than natural ones, and seeding would overstate misses.
- Anything else is inconclusive and is reported as such.
