# Sources

All sources were accessed on 2026-12-09 without any account or login.

## Paper under study

| Source | URL | Version | License | Used for |
|---|---|---|---|---|
| MiniCheck, arXiv | https://arxiv.org/abs/2404.10774 | v2, 1 Oct 2024; PDF sha256 87387f9c831f8fd8a685c6efb443004702b343801d0cb34be7b0d2bdccc84d66; LaTeX source bundle from https://arxiv.org/e-print/2404.10774v2 | arXiv non-exclusive distribution license 1.0 (abs page) | Full reading (30 of 30 pages), reported numbers, method details |
| MiniCheck, ACL Anthology | https://aclanthology.org/2024.emnlp-main.499/ | EMNLP 2024, DOI 10.18653/v1/2024.emnlp-main.499; PDF sha256 f63a76e127c1bceaae4bf0f8985bc15c44596b34d746424b37f91e34f0dacc14 | CC BY 4.0 (ACL Anthology) | Check that the published Table 2 matches the arXiv version |

## Code, models and data for the chosen paper

| Source | URL | Version | License | Used for |
|---|---|---|---|---|
| MiniCheck code | https://github.com/Liyan06/MiniCheck | commit b58b9fa69acbd1015ec970fa65dd752413a053d2 (27 Aug 2025) | Apache-2.0 (LICENSE read) | Inference code read: minicheck/minicheck.py, minicheck/inference.py, evaluation notebook |
| MiniCheck-Flan-T5-Large | https://huggingface.co/lytang/MiniCheck-Flan-T5-Large | revision 96eafd01cee2d16cf81aaa2fb226b14f422a37b3; pytorch_model.bin, 3,132,786,242 bytes, sha256 41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0 (from the Hub LFS record, not yet downloaded) | MIT (model card tag) | Checkpoint to reproduce (later stage) |
| MiniCheck-RoBERTa-Large | https://huggingface.co/lytang/MiniCheck-RoBERTa-Large | revision 74c8919647e61ed0f71bc177d94f10930f090068 | MIT (model card tag) | Candidate second checker |
| MiniCheck-DeBERTa-v3-Large | https://huggingface.co/lytang/MiniCheck-DeBERTa-v3-Large | revision 2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb | MIT (model card tag) | Candidate second checker |
| Bespoke-MiniCheck-7B | https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B | revision 1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8 | CC BY-NC 4.0 (License.md read) | Not used for the reproduction; noted only |
| LLM-AggreFact | https://huggingface.co/datasets/lytang/LLM-AggreFact | revision 981dfd0bd8e58e7238a9ab92b2e6ea44bce918e4 (metadata only) | CC BY-ND 4.0 (card tag) | Gated behind a click-through (`gated: auto`); not downloaded |
| LLM-AggreFact leaderboard | https://llm-aggrefact.github.io/ ; repository https://github.com/llm-aggrefact/llm-aggrefact.github.io | site repository commit cc29b69d3480425be3755fa319d0e94351d5879d | not stated | Per-dataset scores for MiniCheck-Flan-T5-L (same 10 values as the paper, plus RAGTruth 78.0); checked for an ungated data copy (none) |
| AggreFact (CNN, XSum SOTA sets) | https://github.com/Liyan06/AggreFact | commit f0654b2 | no license file | Public original of 2 benchmark datasets (file list only so far) |
| TofuEval (MediaS, MeetB) | https://github.com/amazon-science/tofueval | commit 17555c5 | MIT No Attribution (LICENSE read) | Public original of 2 benchmark datasets (file list only so far) |
| WiCE | https://github.com/ryokamoi/wice | commit ddeb6c1 | annotations ODC-BY; code MIT; Wikipedia text CC BY-SA; Common Crawl terms (LICENSE.md read) | Public original of 1 benchmark dataset; also a selection candidate |
| ClaimVerify (Liu et al. 2023) | https://github.com/nelson-liu/evaluating-verifiability-in-generative-search-engines | commit 2c6b485 | MIT (LICENSE read) | Public original of 1 benchmark dataset (file list only so far) |

## Professor and selection sources

| Source | URL | Version | License | Used for |
|---|---|---|---|---|
| Personal page | https://gregdurrett.github.io/ | checked 2026-12-09 | n/a | Current title and affiliation |
| Courant faculty directory | https://cs.nyu.edu/dynamic/people/faculty/ | checked 2026-12-09 | n/a | Title cross-check |
| TAUR Lab publications | https://courant.nyu.edu/taur/publications.shtml | checked 2026-12-09 | n/a | Candidate paper list and code links |
| arXiv API | http://export.arxiv.org/api/query | queried 2026-12-09 | n/a | Author lists, versions, DOIs for 8 candidates |
| WiCE paper | https://arxiv.org/abs/2303.01432 | v2 | arXiv license not checked | Selection candidate (page 1 affiliations) |
| Understanding Factual Errors in Summarization | https://arxiv.org/abs/2205.12854 | v2 | arXiv license not checked | Selection candidate |
| CodeUpdateArena | https://arxiv.org/abs/2407.06249 ; https://github.com/leo-liuzy/CodeUpdateArena | v3; code MIT (LICENSE read) | arXiv license not checked; MIT | Selection candidate |
| Quantifying Claim Smoothing by LLM Research Agents | https://arxiv.org/abs/2610.35793 ; https://github.com/tiasa2/SmoothScore | v1; repository commit c77a61e (README only) | arXiv license not checked; none | Selection candidate |
| Molecular Facts | https://arxiv.org/abs/2406.20079 ; https://github.com/anisha2102/molecular_facts | v1; commit 45d77a8 | arXiv license not checked; no license file | Selection candidate |
| Shortcomings of QA-Based Factuality Frameworks | https://arxiv.org/abs/2210.06748 ; https://github.com/ryokamoi/QA-metrics-human-annotation | v2; commit c03695a | arXiv license not checked; no license file | Selection candidate |
| Complex Claim Verification with Evidence Retrieved in the Wild | https://arxiv.org/abs/2305.11859 ; https://github.com/jifan-chen/Fact-checking-via-Raw-Evidence | v2; commit f419b1e | arXiv license not checked; no license file | Selection candidate |
