# Stage III NSCLC cohort (Oberije et al. 2015) - recovered dataset

## What this is
The de-identified MAASTRO Clinic cohort behind:
Oberije C, De Ruysscher D, Houben R, et al. "A Validated Prediction Model for Overall Survival
From Stage III Non-Small Cell Lung Cancer: Toward Survival Prediction for Individual Patients."
Int J Radiat Oncol Biol Phys. 2015;92(4):935-944. PMID 25936599, PMCID PMC4786012,
DOI 10.1016/j.ijrobp.2015.02.048.

548 patients, stage III NSCLC, curative-intent (chemo)radiotherapy, MAASTRO Clinic, 2002-2011.

## Provenance
The paper's data-availability pointer (https://www.cancerdata.org/10.1016/j.ijrobp.2015.02.048)
and every legacy path on that host (/resource/doi:..., /system/files/publications/...) now return 404.
CancerData.org was rebuilt as a static site in 2026 and the legacy dataset records were dropped.

The three files below are the exact bytes of the official record's download links, retrieved from
Internet Archive snapshots of those URLs:

| file | original URL | snapshot |
|---|---|---|
| Stage3_anonymized.csv | https://www.cancerdata.org/system/files/publications/Stage3_anonymized.csv | 2024-03-29 00:42:01 UTC |
| Stage3_anonymized.sav | https://www.cancerdata.org/system/files/publications/Stage3_anonymized.sav | 2023-06-10 13:23:24 UTC |
| Variable Information Stage III Anonymized.docx | https://www.cancerdata.org/system/files/publications/Variable%20Information%20Stage%20III%20Anonymized.docx | 2022-06-29 08:23:43 UTC |

Record page snapshot that lists these files:
http://web.archive.org/web/20250429073044/https://www.cancerdata.org/10.1016/j.ijrobp.2015.02.048

SHA-256:
- Stage3_anonymized.csv  3e530f0ff9521a780e4573377daba5c7e6054278ab7255689319abf8e2118afe
- Stage3_anonymized.sav  0d26730e9d8590815eaf00f1fca9aec1807b4c2115121bfc584154100c38af2a
- Variable_Information_Stage_III_Anonymized.docx  7f25272a4ce79d397985dd764ac7467d00ad268c303c192e258f798757803f01

## Format
CSV: 548 data rows + header, semicolon separator, decimal comma, CRLF. 24 columns, 68,270 bytes
(matches the 66.67 KB size shown on the original record).
SAV: SPSS system file, same variables and value labels.
DOCX: variable information sheet (labels, measurement level, missing-value codes, value codings).

## Columns (in order)
1 study_id, 2 gender (1 male / 2 female), 3 age (at start of study), 4 who3g (WHO performance status 1-3),
5 bmi (pre-RT), 6 fev1pc_t0 (FEV1 % predicted pre-RT, missing code -9), 7 dumsmok2 (1 never/ex, 2 current),
8 t_ct_loc (tumour location, 1-19), 9 hist4g (histology group 1-4), 10 countpet_all6g,
11 countpet_mediast6g (positive lymph node stations), 12 tstage (1=T0-1,2=T2,3=T3,4=T4,5=Tx,9 missing,99 unknown),
13 nstage (1=N0..4=N3,5=Nx,99 unknown), 14 stage (1=IIIA, 2=IIIB),
15 timing (1 no chemo, 2 sequential, 3 concurrent), 16 group (1 no chemo, 2 sequential selected,
3 standard sequential, 4 standard concomitant), 17 yearrt (2002-2011), 18 eqd2 (equivalent dose corrected
for fraction size), 19 ott (overall treatment time, days), 20 gtv1 (gross tumour volume, missing code -9),
21 tumorload_total, 22 survmonth (follow-up/event time, months), 23 survyear, 24 deadstat (0 alive, 1 dead).

## Integrity check performed
548 rows, 548 unique study_id, 456 deaths / 92 alive, yearrt 2002-2011, ott 12-51 days,
survmonth 0.82-120.6, survyear = survmonth/12.

Refitting the published multivariate model (age, gender, WHO PS, ott, eqd2, positive node stations, GTV1,
stratified by treatment group) on complete cases (n=496, 411 deaths) reproduces the paper:
in-sample Harrell c = 0.619 against the published bootstrapped c = 0.62, with all seven coefficients in the
published direction (longer ott worse, higher eqd2 better, more positive nodes worse, larger GTV worse).

## Licence / access
Open download, no registration or login on the original record. CancerData.org content is licensed
Creative Commons Attribution-NonCommercial (CC BY-NC); the archived record page footer cites CC BY-NC 3.0
and the current site states CC BY-NC 4.0. Non-commercial use with attribution to CancerData.org,
the authors and a link back.
