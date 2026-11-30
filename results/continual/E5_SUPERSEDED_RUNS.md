# Superseded E5 runs

The following exploratory directories used raw CDM `timestampNanos` values as
the canonical `timestamp` and must not be cited or merged with the final E5
table:

- `e5_adapter`
- `e5_frozen_mha`
- `e5_adapter_earlystop`
- `e5_frozen_gated_earlystop`
- `e5_frozen_mha_earlystop`
- `e5_threshold_adapter`

They are retained only for auditability. The corrected protocol divides
`timestampNanos` by `1e9` before TGN time encoding and detection-delay
measurement. Its canonical results are:

- `e5_seconds_adapter`
- `e5_seconds_mha`
- `e5_seconds_paired_significance.csv`
- `e5_timestamp_scale_report.json`
- `e5_validation_seconds.json`

The generated `external_e5_results.csv` and `WWW2027_FINAL_REPORT.md` reference
only the corrected seconds-scale runs.
