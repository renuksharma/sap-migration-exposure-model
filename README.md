# Migration-window exposure model (version 3)

Reproduces every number and figure in *Closing the Door Behind the Migration* (v3): temporary access in SAP ECC to
SAP S/4HANA migrations into RISE with SAP, calibrated to public data, with a machine-learning schedule forecast.

```
pip install -r requirements.txt
python exposure_sim3.py --out results          # about 30 minutes; add --quick for a fast check
python score_register.py example_register.csv --start 2026-01-05 --golive 2026-07-06 --out register_report
python figures3.py                             # figures/f03 ... f12 (f01, f02, f08 are diagrams)
```

* Calibration sources: Verizon DBIR 2025 (initial access, third-party share), Horvath 2025 (S/4HANA schedule overrun),
  Mandiant M-Trends 2025 (dwell time), FireMon (redundant firewall rules). See Table 3 of the article.
* `score_register.py` scores your own temporary-access register (CSV format in its header). `example_register.csv` is synthetic.
* Edge probabilities are judgment-based and varied in the global sensitivity analysis; results compare policies and are not breach probabilities.
* No customer, SAP, or employer data was used.
