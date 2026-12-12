# Tool mapping provenance

`tool_mappings.json` contains the literal laboratory panel, panel synonym, and
broad imaging modality mappings extracted from `tools/utils.py` in
[MIMIC-Clinical-Decision-Making-Framework](https://github.com/paulhager/MIMIC-Clinical-Decision-Making-Framework/tree/e1b4a5228531ef9fa77bf57189fc5828d27acdcb).
The upstream MIT license is included in `MIMIC_FRAMEWORK_LICENSE.txt`.

The Python code is our own adapter. It uses deterministic name/abbreviation
matching and reports missing results explicitly. It does not reproduce upstream
fuzzy action parsing or all original treatment/evaluation metrics.
