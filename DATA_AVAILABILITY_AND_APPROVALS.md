# Data Availability Statement Draft, Co-Author Approvals, and Journal Comparison

Prepared for co-author review on 2026-12-30, adapted for **Annals of Neurology** (replacing the earlier *Brain Communications* draft). Placeholders in square brackets must be confirmed before submission or public repository release.

## Draft Data Availability Statement (Annals of Neurology)

*Annals of Neurology* requires the following exact section order after the main body and before References:
`Acknowledgements` -> `Author Contributions` -> `Potential Conflicts of Interest` -> `Data Availability` -> `References`.

Place this text under the heading `Data Availability`:

> Individual-level clinical, demographic, and neuroimaging data analyzed in this study are governed by an institutional data-sharing agreement between Thomas Jefferson University and Drexel University and are not publicly available due to privacy, ethical, and legal restrictions protecting patient information. In accordance with journal policy for verifying and replicating published results, de-identified derived data supporting the findings may be requested from the corresponding author ([INSERT CORRESPONDING AUTHOR NAME AND EMAIL]), subject to institutional review board approval, participant consent permissions, and execution of a new or amended data-use agreement approved by Thomas Jefferson University ([INSERT DESIGNATED DATA STEWARD, e.g., Dr. Joseph Tracy / Dr. Michael Sperling]). No healthy-control data were entered into the FBTCS classification models. Scripts implementing the penalized logistic regression models, shallow regularized XGBoost sensitivity check, leak-free linear SVM audit rerun, whole-pipeline label permutation tests, and gated TreeSHAP calculations are archived at [INSERT PUBLIC REPOSITORY URL AND/OR ZENODO DOI UPON APPROVAL] (or available from the corresponding author upon approval prior to public release). A synthetic demonstration dataset containing no patient data is included solely to verify code execution.

Note on *Annals of Neurology* policy requirements:
- Source: https://onlinelibrary.wiley.com/page/journal/15318249/homepage/forauthors.html
- **Expects Data Sharing (Policy 9):** Available supporting data are expected to be archived in a public repository with a persistent identifier (DOI or accession number), except where sharing compromises ethical standards or legal requirements (as with protected patient data under the Drexel-Jefferson agreement). The required `Data Availability` statement must explain those restrictions.
- **Post-publication verification (Policy 5):** Authors are required following publication to make data available to other investigators for the purpose of verifying and replicating results. Confirm that the Drexel-Jefferson data-use agreement workflow can actually fulfill a legitimate replication request.
- **Code archiving (Policy 9):** Scripts and artifacts used to generate analyses should be publicly archived "whenever possible" (a strong expectation, softer than *Brain Communications*' unconditional deposit-or-Supplement rule, though archiving the clean repository with a Zenodo DOI is recommended).
- **Machine learning algorithm disclosure (Policy 8):** Manuscripts using machine-learning algorithms must provide sufficient detail about the algorithm to allow replication of results. Keep the hyperparameter grids, fold counts (`20x 5x4` nested CV; `10x5` SVM audit and pooled TLE parity check), sample-weight normalization, `min_child_weight = 4.0` setting, and whole-pipeline permutation procedure explicit in Methods/Supplement and code documentation.
- **Manuscript transparency checklist:** Explicitly address blinding/masking, randomization (not applicable or state observational design), sample size/power estimation (including the RTLE n = 70 power note), data exclusions (HC exclusion, proxy exclusion, missing recency rows), and data/code accessibility. Include a STROBE checklist statement near the beginning of Methods for this observational study.
- **Overlap disclosure in cover letter:** Because the N = 164 imaging cohort overlaps the previously published N = 166 VA-thalamic cohort, the cover letter must include a full statement identifying all overlapping submissions and prior reports, and the manuscript must cite and disclose the overlap.

## What Dr. Joseph Tracy and Dr. Michael Sperling Need to Approve

1. **Governance, replication access, and data-steward wording (Tracy and Sperling)**
   - Confirm exact wording naming the Drexel-Jefferson data-sharing agreement and the legal/ethical basis for withholding individual-level patient data.
   - Confirm the designated data steward and Thomas Jefferson IRB/consent mechanism for handling post-publication replication requests under *Annals of Neurology* Policy 5.
2. **Code release timing, repository visibility, and license (Tracy and Sperling)**
   - Approve whether this private GitHub repository (`fbtcs-leak-free-classifier`) should be made public upon submission or acceptance (ideally paired with a persistent Zenodo DOI), or kept private during review with code uploaded as Supporting Information if requested.
   - Approve the software license (currently placeholder MIT License) and copyright holder list.
3. **Analytic scope and manuscript framing alignment (Tracy and Sperling, with Dr. Hasan Ayaz copied/consulted)**
   - Confirm approval of retiring the June 2026 SVM (21 full-cohort rmMANOVA features) and presenting leak-free penalized logistic regression in the main text, shallow XGBoost in the Supplement, and the leak-free linear SVM rerun as an audit check.
   - Confirm no validated prediction claim is made (all 45 models fail Benjamini-Hochberg FDR at q < 0.05) and that the right-TLE three-group XGBoost signal (B = 5,000, nominal p = 0.028 to 0.042, FDR null) is reported strictly as exploratory.
4. **Annals-specific submission items before upload**
   - Prepare the overlap disclosure paragraph for the cover letter (VA-thalamic N = 166 cohort overlap).
   - Confirm each author's ICMJE Conflict of Interest form, Author Contributions initials (1. conception/design, 2. acquisition/analysis, 3. drafting significant portion), and STROBE statement placement in Methods.
   - Confirm any AI-assisted coding/editing disclosure aligns with *Annals of Neurology* policy on nonhuman AI tools.
   - Check Research Article limits: 4,500 words total (500 Introduction, 1,500 Discussion), 50 references, 8 figures/tables total, `.DOC` format with each table in a separate `.DOC` file.
5. **Open cohort/data reconciliation items before locking public code documentation**
   - Resolve the 12 rows flagged in the file audit where coded FBTCS status conflicts with recency flags or conference notes (source EMR check by Dr. Tracy's lab).
   - Resolve the Remote FBTCS+ denominator discrepancy (text prints n = 44 [RTLE 17] versus file recency flags giving n = 42 [RTLE 15]).
   - Verify the exact `Clin-11` column list if the Supplement `Clin-11` sensitivity run is intended to be reproduced verbatim from this repository.
   - Confirm whether Dr. Shilpi Modi needs to review any statement text referencing CONN preprocessing or the Figure 1 contrast vector.

## Journal Policy Comparison (Annals of Neurology vs. Human Brain Mapping vs. Brain Communications)

| Policy Item | Annals of Neurology (Primary Draft) | Human Brain Mapping | Brain Communications |
| --- | --- | --- | --- |
| Publisher policy tier | Wiley "Expects Data Sharing" | Wiley "Expects Data Sharing" | OUP mandatory Data availability statement |
| Heading and location | `Data Availability`, after `Potential Conflicts of Interest`, before References | Data and Software Sharing sub-section of Methods (plus DAS) | `Data availability`, before References |
| Code deposit requirement | Public archive encouraged ("whenever possible"); Policy 8 requires sufficient algorithm detail to replicate ML results | Not mandated for standard Research Articles; mandated only for Toolbox Articles | Mandatory public repository (e.g., GitHub) or Supplementary material upload for in-house scripts |
| Post-publication verification | Policy 5 requires making data available to verify and replicate results (subject to ethical/legal limits) | Presumes author ownership; if shared, requires IRB/consent statement | Encouraged where ethically feasible; privacy/agreement exceptions allowed |
| Overlap / secondary data rule | Cover letter must disclose all overlapping prior reports | Cite source and follow Data Sharing Agreement terms | Extra eligibility rules for re-analyses (2 established authors + substantively new translational insight) |

Sources:
- *Annals of Neurology* Author Guidelines: https://onlinelibrary.wiley.com/page/journal/15318249/homepage/forauthors.html
- *Human Brain Mapping* Author Guidelines and Guide: https://onlinelibrary.wiley.com/page/journal/10970193/homepage/forauthors.html and https://onlinelibrary.wiley.com/page/journal/10970193/homepage/guide.htm
- *Brain Communications* General Instructions: https://academic.oup.com/braincomms/pages/General_Instructions
