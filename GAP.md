# GAP: MiniCheck (Tang, Laban, Durrett, EMNLP 2024)

## Demonstrated

- A 770M Flan-T5 checker (MiniCheck-FT5), trained on 21K ANLI examples plus 14K synthetic C2D and D2C examples, reaches an average balanced accuracy (BAcc) of 74.7 over the 10 human-labelled datasets of LLM-AggreFact at a fixed threshold of 0.5 (Table 2). GPT-4 reaches 75.3 on the same table at about 400 times the cost (Tables 3 and 4).
- Per dataset (Table 2, threshold 0.5): AggreFact-CNN 69.9 (558 test claims), AggreFact-XSum 74.3 (558), WiCE 72.2 (358), and 7 more datasets.
- Assumptions stated in Section 2: each supported claim can be checked against one document, and each sentence can be checked without its preceding context.
- The benchmark contains natural errors only. Appendix C.3 excludes SummEdits and HaluEval because their injected errors "are unnatural and do not fit with our goal of detecting true LLM generation errors". Appendix D argues that error-type edits such as entity swapping and negation "may not generalize well to unseen datasets with potentially novel errors".

## Reproducible here

- Released checkpoint: lytang/MiniCheck-Flan-T5-Large (MIT), revision 96eafd01, converted once to safetensors.
- Released inference code: github.com/Liyan06/MiniCheck (Apache-2.0), commit b58b9fa. The flan-t5 scoring path is reimplemented in `src/scorer.py` with the same chunking, prompt and token ids.
- Data: LLM-AggreFact itself is gated behind a Hugging Face click-through and is not used. Three of its ten test sets have public originals that the paper says it uses on their original splits: AggreFact-CNN and AggreFact-XSum (SOTA subset, github.com/Liyan06/AggreFact) and WiCE claim level (github.com/ryokamoi/wice). Their test sizes here are 559, 558 and 358 claims against 558, 558 and 358 in the paper's Table 11.
- Not reproducible in this stage's time box: TofuEval MediaS and MeetB (documents must be rebuilt from MediaSum and MeetingBank), ClaimVerify (must be rebuilt from verifiability judgments), and the four datasets the authors re-split (REVEAL, FactCheck-GPT, ExpertQA, LFQA), which exist only inside the gated release.
- Compute: inference only, Apple M4 Pro with MPS. Timing is measured on the development slice in BASELINE_FIDELITY.md.

## Weakness

The paper reports one number per dataset (balanced accuracy on natural errors). It does not say how the checker's catch rate on errors someone inserts compares with its catch rate on natural errors in the same datasets (summaries from fine-tuned summarizers for AggreFact and human-written Wikipedia claims for WiCE, Appendix C.1; neither is LLM output). That comparison bears on whether error seeding, one way to estimate what a checker misses when nobody has labelled the outputs, can be trusted with this checker. The authors argue that seeded errors are unrepresentative (C.3, Appendix D), but they do not measure the size or direction of the difference.

## Prior work

- Kryscinski et al. 2020 (FactCC), Gabriel et al. 2021 (GO FIGURE) and Chen et al. 2021 (AdvFact, Findings of EMNLP, doi 10.18653/v1/2021.findings-emnlp.179) build entity, number, pronoun and negation edits and report how often checkers catch them. They do not compare with natural-error recall on the same datasets.
- Laban et al. 2023 (SummEdits) and Ma et al. 2023 (BUMP, arXiv:2212.09955) measure detection on edited summaries; BUMP reports that model-generated errors differ from human-written minimal edits, but does not turn that into an estimate of missed natural errors.
- Ramprasad and Wallace, NeurIPS 2025 ("Do Automatic Factuality Metrics Measure Factuality?", arXiv:2411.16638) test MiniCheck on benign edits and on human corrections; they find MiniCheck sensitive to meaning-preserving negation. Their focus is false alarms and gaming, not recall on seeded against natural errors.
- Godbole and Jia, Findings of ACL 2025 (2025.findings-acl.1175) show factuality metrics misestimate the factual accuracy of NLG systems. They do not test error seeding as the estimator.
- Goyal and Durrett, NAACL 2021 (2021.naacl-main.114), from this lab, show that checkers trained on synthetic errors score over 90% on held-out synthetic errors but about 75% balanced accuracy on human-labelled CNN/DM errors. That is a gap for checkers trained on the synthetic distribution; it does not test seeding as an estimator of misses for an off-the-shelf checker.
- Luo et al., Findings of EACL 2024 (2024.findings-eacl.69) argue that synthetic inconsistencies miss some natural error types (coreference, discourse). No recall gap on shared documents is reported.

The seeded-versus-natural recall gap for one checker on the same datasets, and whether the seeded catch rate recovers the known count of natural misses, was not found in these papers (search details in IDEAS.md).

## Outcomes

Superseded by PROTOCOL.md (Analysis plan), which is what the results are read against. This list was written before the protocol and is kept as it was. The protocol dropped the Tie outcome before the seal, because the projected half-width of the interval was 5.8 points, and replaced the hand-audit rule with an 80% validity floor per edit type. No person audited the edits; two AI models marked them (FINDINGS.md, Audit validity). The within-document comparison was added later by AMENDMENT-3; too few documents in the SOTA subset hold both arms to read it there. AMENDMENT-5 ran it on the full public AggreFact release, where AggreFact-CNN reaches a verdict and AggreFact-XSum does not (FINDINGS.md, Same documents).

- Useful: the gap (seeded recall minus natural recall) is estimated with a 95% document-cluster interval narrow enough to say whether it is above, below or within 5 points of zero, and the error-seeding estimate of natural misses is compared with the true count.
- Tie: the interval lies inside plus or minus 5 points. Then seeded errors are a usable stand-in for this checker on these datasets, which contradicts the paper's concern for this purpose.
- Failure: the interval is wider than the 5-point margin on both sides of zero, or the hand audit finds more than 20% of seeded edits still supported by the document, so the seeded set does not hold known errors.
