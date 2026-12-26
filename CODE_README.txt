Step 2 reproduction. Order of execution:

  1. python3 hybrid_v3.py sim --out results/v3_sim.csv --repeats 3 --folds 5
     python3 hybrid_v3.py real --out results/v3_real.csv --repeats 3 --folds 5
     (the base-learner x architecture grid: 48 simulation cells + METABRIC + GBSG2)
  2. python3 run_user_data.py          (his cohort file, 3x5 stratified folds)
  3. python3 step2_extra.py all        (unpenalised Cox on identical folds + METABRIC out-of-fold risks)
  4. python3 step2_report.py           (builds the report text and tables)
  5. python3 step2_figures.py          (the five 300 dpi figures)

hybrid_v3.py imports shared helpers (metrics, spline basis, rule construction, Coxnet CV)
from hybrid_v2.py, so keep both files in the same directory. analyze_v3.py prints the
base x architecture summary tables. doc_stage.py and doc_v3.py build the Google Doc.

Data: METABRIC clinical from cBioPortal (public/brca_metabric/data_clinical_patient.txt via
the media endpoint, because the plain raw endpoint returns a git-lfs pointer), GBSG2 from
sksurv.datasets.load_gbsg2, his cohort file data_clean.csv as supplied.
All seeds are deterministic: det_seed() hashes the cell description with md5.
