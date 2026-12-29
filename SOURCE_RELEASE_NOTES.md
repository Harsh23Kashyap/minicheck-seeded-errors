# Source release scope

The release includes saved scores, labels, row identifiers and the website source. It excludes claim/document text and the private audit sheets, in accordance with DATA_AND_LICENSES.md. Compressed execution receipts containing workstation paths are also withheld. Published result metadata contains relative paths; historical seals remain historical records and are not resealed for these copies.

PUBLICATION_EXCLUSIONS.json names the one private audit input read by historical validators and records its original hash. The website projector still requires every historical validation to report success and verifies its projected score/summary inputs. It explicitly reports that the private audit validation is not independently rerun from this source release. Missing projected inputs, unlisted private omissions and changed projected results are rejected. The original producer's audit used model judgments, not a person's marks; the scientific limitation remains unchanged.

The website build reads saved score files only and needs no model or private audit input. No new model scoring or confidence-interval reproduction was run to prepare this release. The public source rebuild and case exports are checked separately from scientific reproduction.

The proposed address in website/.env.production is a predeployment setting, not evidence of a live site. Set it to the assigned address before publication. No outreach or contact records are included.

## Website wording

The opening question, section headings, case instructions and loading message use clearer wording. The edit-audit paragraph continues to identify automated review in place of the planned human reviewer, and states that no person checked either set. An unnecessary runtime redaction assurance was removed. Scientific values, limitations and saved evidence are unchanged.
