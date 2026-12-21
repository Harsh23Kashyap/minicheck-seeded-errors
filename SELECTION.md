# Paper selection: Greg Durrett (NYU)

Checked 2026-12-09. Candidates come from the TAUR Lab publication list (https://courant.nyu.edu/taur/publications.shtml), limited to 2023 or later and to factuality, grounding and verification, which is the study's question. Authorship and affiliation were read from page 1 of each arXiv PDF; author lists were also checked against the arXiv API record. Licenses were read from the LICENSE file in each repository (shallow clone or raw file), or from the Hugging Face card metadata where the artifact is a model or dataset. No paper was named or offered by the professor, so none gets priority on that ground.

Feasibility gate columns: authorship, access, artifact, data, compute fit (Apple M4 Pro laptop, 48 GB, MPS, no CUDA, free tools only, no paid API, no Docker), scale (does the effect still show at a size this laptop can run). Substance scores: scientific value /30, centrality /25, headroom /20, scale invariance /15, application and fit /10. The scores are authored judgments, not measurements.

## Chosen paper: MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents

- Venue and year: EMNLP 2024 (main). DOI 10.18653/v1/2024.emnlp-main.499. arXiv:2404.10774v2 (1 Oct 2024).
- Authors: Liyan Tang (UT Austin), Philippe Laban (Salesforce AI Research), Greg Durrett (UT Austin). Durrett is last author (senior author); page 1 of the PDF lists the two affiliations.
- Open access: https://arxiv.org/abs/2404.10774 and https://aclanthology.org/2024.emnlp-main.499/
- Code: https://github.com/Liyan06/MiniCheck, Apache License 2.0 (LICENSE file read; commit b58b9fa, 27 Aug 2025).
- Models: lytang/MiniCheck-Flan-T5-Large, MiniCheck-RoBERTa-Large and MiniCheck-DeBERTa-v3-Large, MIT (Hugging Face card tags; ungated). Flan-T5 weights are released only as pytorch_model.bin. bespokelabs/Bespoke-MiniCheck-7B is CC BY-NC 4.0 (License.md read) and is out of scope for the reproduction.
- Data: LLM-AggreFact (lytang/LLM-AggreFact), CC BY-ND 4.0, gated behind a Hugging Face click-through (API field `gated: auto`; even the dataset card returns HTTP 401 without a login). The current release has 11 datasets (RAGTruth was added in Aug 2024); the paper uses 10. The official leaderboard (llm-aggrefact.github.io) lists MiniCheck-Flan-T5-L with the same 10 per-dataset numbers as the paper's Table 2, plus RAGTruth 78.0. Neither the leaderboard nor its site repository has an ungated copy of the claims. The paper says four of its source datasets keep their original test splits (Section 4.1: AggreFact CNN and XSum, TofuEval MediaS and MeetB, WiCE, ClaimVerify), and those originals are public: AggreFact (github.com/Liyan06/AggreFact, no license file), TofuEval (github.com/amazon-science/tofueval, MIT-0), WiCE (github.com/ryokamoi/wice, annotations ODC-BY, text CC BY-SA), ClaimVerify (github.com/nelson-liu/evaluating-verifiability-in-generative-search-engines, MIT). Whether those public copies give the same test instances as LLM-AggreFact has not been checked.
- Feasibility gate:
  - authorship: pass.
  - access: pass.
  - artifact: pass. Inference code is about 660 lines of pip-installable Python. The pickled Flan-T5 checkpoint must be converted once to safetensors with `weights_only=True`, as the package standard requires.
  - data: partial. The full 10-dataset test set needs the gate accepted by a person; the 6 datasets with original public splits (4,060 test claims by the paper's Table 11) are reachable now.
  - compute fit: pass. Flan-T5-Large has 770M parameters and runs inference only, on MPS or CPU, through pip packages. The time for the full 12,949-claim test set on this laptop is not measured yet; the paper reports more than 500 documents per minute on one A6000.
  - scale: pass. The paper's own scale is inference-only, so no scaling down is needed.
- Scores: scientific value 26, centrality 24, headroom 16, scale invariance 13, application and fit 9. Total 88/100.

## Candidate: WiCE: Real-World Entailment for Claims in Wikipedia

- EMNLP 2023. arXiv:2303.01432v2. Ryo Kamoi, Tanya Goyal, Juan Diego Rodriguez, Greg Durrett (all UT Austin; Rodriguez also Applied Research Laboratories). Durrett last author.
- Code and data: github.com/ryokamoi/wice. Code and model outputs MIT, annotations ODC-BY, Wikipedia text CC BY-SA, Common Crawl terms for cited pages (LICENSE.md read). Data ungated on GitHub; the claim-level test split has 3,457 labels (141 supported, 791 partially supported, 2,525 not supported, from test_stats.json).
- Gate: authorship pass; access pass; artifact pass; data pass. Compute fit is partial: the paper's strongest fine-tuned models are T5-3B and its prompting baselines are GPT-3.5, so fine-tuning cannot run here at paper scale; scoring off-the-shelf checkers can. Scale partial.
- Scores: 22, 18, 12, 9, 6. Total 67.

## Candidate: Understanding Factual Errors in Summarization: Errors, Summarizers, Datasets, Error Detectors

- ACL 2023. arXiv:2205.12854v2. Liyan Tang, Tanya Goyal, Alexander R. Fabbri, Philippe Laban, Jiacheng Xu, Semih Yavuz, Wojciech Kryściński, Justin F. Rousseau, Greg Durrett (UT Austin and Salesforce AI Research). Durrett last author.
- Code and data: github.com/Liyan06/AggreFact (commit f0654b2). No license file, so any use stays private and nothing is copied into public files.
- Gate: authorship pass; access pass; artifact partial (no license); data pass (CSV files in the repository). Compute fit is partial: the detectors (DAE, QAFactEval, SummaC and others) each need their own older model stacks. Scale pass.
- Scores: 21, 17, 11, 10, 6. Total 65.

## Candidate: CodeUpdateArena: Benchmarking Knowledge Editing on API Updates

- arXiv:2407.06249v3 (record comment "Under Review"). Zeyu Leo Liu, Shrey Pandit, Xi Ye, Eunsol Choi, Greg Durrett (UT Austin). Durrett last author.
- Code: github.com/leo-liuzy/CodeUpdateArena, MIT (LICENSE read).
- Gate: authorship pass; access pass; artifact pass; data pass. Compute fit fails at paper fidelity: the method fine-tunes 7B code models (DeepSeek-Coder, CodeLlama) on GPU. Scale fail: no tested evidence that the editing effect shows on a model small enough for this laptop.
- Scores: 22, 14, 13, 4, 7. Total 60.

## Candidate: Quantifying Claim Smoothing by LLM Research Agents

- arXiv:2610.35793v1 (26 Oct 2026), preprint under review. Tiasa Singha Roy, Manya Wadhwa, Greg Durrett (all NYU). Durrett last author.
- Code: github.com/tiasa2/SmoothScore holds one file (README.md), no code, no data and no license as of 2026-12-09.
- Gate: authorship pass; access pass; artifact fail (nothing released); data fail. Compute and scale not assessable.
- Scores: 22, 20, 12, 0, 7. Total 61. Fails the gate on artifacts.

## Candidate: Molecular Facts: Desiderata for Decontextualization in LLM Fact Verification

- Findings of EMNLP 2024. arXiv:2406.20079v1, DOI 10.18653/v1/2024.findings-emnlp.215. Anisha Gunjal, Greg Durrett (UT Austin).
- Code: github.com/anisha2102/molecular_facts (9 files, no license file).
- Gate: authorship pass; access pass; artifact partial (no license); data partial. Compute fit fails at paper fidelity: decontextualization and verification are run with GPT-class API models; a local substitute would change the method. Scale partial.
- Scores: 18, 18, 12, 5, 6. Total 59.

## Candidate: Shortcomings of Question Answering Based Factuality Frameworks for Error Localization

- EACL 2023. arXiv:2210.06748v2. Ryo Kamoi, Tanya Goyal, Greg Durrett (UT Austin). Durrett last author.
- Data: github.com/ryokamoi/QA-metrics-human-annotation (no license file).
- Gate: authorship pass; access pass; artifact partial (no license); data pass. Compute fit pass (QA metrics run on CPU). Scale pass.
- Scores: 16, 14, 9, 11, 5. Total 55. Narrower and older than the chosen paper.

## Candidate: Complex Claim Verification with Evidence Retrieved in the Wild

- NAACL 2024. arXiv:2305.11859v2. Jifan Chen, Grace Kim, Aniruddh Sriram, Greg Durrett, Eunsol Choi (UT Austin).
- Code: github.com/jifan-chen/Fact-checking-via-Raw-Evidence (no license file).
- Gate: authorship pass; access pass; artifact partial (no license); data partial. Compute fit fails: the pipeline retrieves evidence from the live web through a commercial search API, which is paid and not reproducible offline. Scale fail.
- Scores: 20, 15, 10, 3, 5. Total 53.

## Why the chosen paper won

The study's question was fixed before selection: whether checkers that compare a model's statements with grounding documents catch artificially inserted errors at the same rate as the errors models make on their own, so that a seeded-error catch rate could estimate how many real errors a checker misses. MiniCheck is the lab's main checker for exactly that comparison, Durrett is senior author, the checker is small enough to run here at the paper's full scale, and the code and weights carry permissive licenses. The paper also gives the study its sharpest test: its benchmark leaves out datasets with injected errors on purpose (Appendix C.3, "These errors are unnatural and do not fit with our goal of detecting true LLM generation errors"), and it reports no comparison of catch rates on seeded and natural errors over the same documents. The one real limit is data access. The full 10-dataset reproduction waits on a person accepting the LLM-AggreFact terms, while 6 of the 10 datasets can be rebuilt now from their public originals. WiCE and the AggreFact error study scored next. Each is weaker on centrality or compute: WiCE's main models need fine-tuning at 3B parameters, and the AggreFact error study releases its data with no license. No candidate failed authorship. The backup if MiniCheck later fails the gate is WiCE.
