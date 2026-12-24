# Data Availability Statement Draft, Co-Author Approvals, and Journal Comparison

Prepared for co-author review on 2026-12-24. Placeholders in square brackets must be confirmed before submission or public repository release.

## Draft Data Availability Statement (Brain Communications)

Place at the end of the manuscript before the reference list, under the heading `Data availability`:

> Individual-level clinical, demographic, and neuroimaging data analyzed in this study are governed by an institutional data-sharing agreement between Thomas Jefferson University and Drexel University and are not publicly available because they contain protected patient information. De-identified derived data may be requested from the corresponding author ([INSERT CORRESPONDING AUTHOR NAME AND EMAIL]), subject to institutional review board approval, participant consent permissions, and execution of an amended or new data-use agreement approved by Thomas Jefferson University ([INSERT DESIGNATED DATA STEWARD, e.g., Dr. Joseph Tracy / Dr. Michael Sperling]). No healthy-control data were entered into the FBTCS classification models. Analysis scripts for the penalized logistic regression models, shallow regularized XGBoost sensitivity check, leak-free linear SVM rerun, and whole-pipeline label permutation tests are available at [INSERT PUBLIC REPOSITORY URL OR ARCHIVED ZENODO DOI UPON APPROVAL] (or provided as Supplementary material with this submission). A synthetic demonstration dataset containing no patient data is included solely to verify code execution.

Note on *Brain Communications* instructions:
- Source: https://academic.oup.com/braincomms/pages/General_Instructions
- *Brain Communications* requires a `Data availability` section before the References.
- Source code for specialized, in-house scripts necessary to reproduce results **must** be deposited in a public repository (e.g., GitHub) **or** uploaded as Supplementary material. Uploading the zipped code package as Supplementary material satisfies the journal rule if co-authors prefer not to make the repository public before acceptance.
- Secondary-data flag: Because the N=164 imaging cohort overlaps the previously published N=166 VA-thalamic cohort, confirm the manuscript clearly states the cohort extension and overlap, as *Brain Communications* applies additional eligibility criteria to re-analyses of existing datasets (at least two authors with established track records in the field, plus substantively new translational neuroscience insights).

## What Dr. Joseph Tracy and Dr. Michael Sperling Need to Approve

1. **Governance and data-access wording (Tracy and Sperling)**
   - Confirm the exact institutional language naming the Drexel-Jefferson data-sharing agreement and whether de-identified derived data can be requested by external researchers through a data-use agreement.
   - Confirm the designated contact/data steward for external access requests (and whether Thomas Jefferson IRB approval and participant consent cover secondary de-identified sharing).
2. **Code release timing and repository visibility (Tracy and Sperling)**
   - Approve whether this private GitHub repository (`fbtcs-leak-free-classifier`) should be made public upon submission/acceptance (with an archived DOI, e.g., Zenodo), or instead uploaded as a Supplementary file to *Brain Communications*.
   - Approve the software license (currently placeholder MIT License) and copyright holder list.
3. **Analytic scope and manuscript framing alignment (Tracy and Sperling, with Dr. Hasan Ayaz copied/consulted)**
   - Confirm approval of retiring the June 2026 SVM (21 full-cohort rmMANOVA features) and presenting the leak-free penalized logistic regression in the main text, the shallow XGBoost check in the Supplement, and the leak-free linear SVM rerun as an audit check.
   - Confirm that the manuscript reports no validated prediction claim (all 45 models fail Benjamini-Hochberg FDR correction at q < 0.05) and treats the right-TLE three-group XGBoost signal (B = 5,000, nominal p = 0.028 to 0.042, FDR null) strictly as exploratory.
4. **Open cohort/data reconciliation items before locking public code documentation**
   - Resolve the 12 rows flagged in the file audit where coded FBTCS status conflicts with recency flags or conference notes (source EMR check by Dr. Tracy's lab).
   - Resolve the Remote FBTCS+ denominator discrepancy (text prints n = 44 [RTLE 17] versus file recency flags giving n = 42 [RTLE 15]).
   - Verify the exact `Clin-11` column list if the Supplement `Clin-11` sensitivity run is intended to be reproduced verbatim from this repository.
   - Confirm whether Dr. Shilpi Modi needs to review any data/code statement wording that references the CONN preprocessing or Figure 1 contrast vector.

## How Human Brain Mapping's Policy Differs

- Source: https://onlinelibrary.wiley.com/page/journal/10970193/homepage/forauthors.html and https://onlinelibrary.wiley.com/page/journal/10970193/homepage/guide.htm
- **Data sharing:** *Human Brain Mapping* uses Wiley's "expects data sharing" policy with a mandatory Data Availability Statement. Where data are shared, it explicitly requires a statement that IRB approval or exemption and informed consent for data sharing were obtained.
- **Code deposit:** Unlike *Brain Communications*, *Human Brain Mapping* does **not** mandate public code deposit for standard Research Articles. Mandatory open-access code in a public repository applies specifically to **Toolbox Articles**. For Research Articles, ownership of data and analysis algorithms is presumed to remain with the authors, and if shared, access terms and any Data Sharing Agreement restrictions are described in a Data and Software Sharing sub-section of the Methods.
- **Practical takeaway:** Preparing this clean code package now satisfies the stricter *Brain Communications* requirement and also covers *Human Brain Mapping* if you choose to switch journals later.
