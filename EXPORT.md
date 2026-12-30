# Blood cell SavedModel output audit

**Individual project by Varsha S Rao**

The notebook exported a classifier with 18 scores per image. Eight scores correspond to blood cell types, spread across the output vector. This audit compares the recorded export signature with the repository's class map and counts the original winning scores that a first-eight slice would discard.

## Which predictions fall outside the slice?

Of 2,572 test images, **1,239 (48.17%)** had a winning score outside columns 0 through 7. Those predictions included **1,151 of the 2,363 correct predictions** from the original checkpoint.

| Cell type | Output index | Wins | Correct wins | First eight |
|---|---:|---:|---:|---|
| Basophil | 1 | 201 | 172 | Kept |
| Eosinophil | 5 | 463 | 451 | Kept |
| Erythroblast | 6 | 235 | 218 | Kept |
| Immature granulocyte | 7 | 434 | 371 | Kept |
| Lymphocyte | 9 | 193 | 171 | Omitted |
| Monocyte | 10 | 200 | 169 | Omitted |
| Neutrophil | 11 | 496 | 468 | Omitted |
| Platelet | 12 | 350 | 343 | Omitted |

Indices start at zero. A win means the model assigned that class its highest score, regardless of the true label. Each win count is a column sum from the original test confusion matrix. Correct wins come from its diagonal. No test winner was unmapped.

## What the notebook exported

The Keras export log shows a `serve` endpoint that accepts batches of 224 × 224 × 3 float32 inputs and returns 18 float32 values per image. The four retained lines omit paths and captured resource identifiers. The signature specifies dimensions and types. It does not contain a label dictionary.

The notebook's precision–recall code used the `serving_default` interface and selected columns 1, 5, 6, 7, 9, 10, 11 and 12 from `output_0`. The audit compares the mapping in `pr_areas.json` with the label order and original indices in `experiment.py`. The printed endpoint alone cannot verify aliases or keys in a deployed model.

## Limits of the comparison

The counts describe the original 18-output checkpoint. A first-eight slice also retains four unrelated columns, so even a retained score may receive the wrong label. The aggregate matrix cannot recover alternative winners, scores or the old interface's accuracy. No model was rerun. The repository's current demo already uses the original class map and remains unchanged.

An 18-column signature can match while weights or label meanings differ. This check is specific to the archived run. The newer eight-output training path has a different layout and should be evaluated separately.

## Run the checks

From the existing repository root, run the following commands with Python 3.12. The new checks use only the standard library and the existing audit files.

```sh
python export_audit.py
python -m unittest -v test_export_audit
```

Optionally pass the path to one local plain-text export log as the first argument. The parser expects the recorded Keras summary format, including one endpoint. This checks the signature against the saved report. The counts always come from the original test matrix. Keep logs and model artifacts private.
