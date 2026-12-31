# Blood cell classification · Which label pairs account for the errors?

**Varsha S Rao** · Individual project

## Four pairs account for over half of the errors

Rank the 28 possible label pairs by their validation error counts, then keep that order on the test set. The first four pairs account for **113 of 218 validation errors (51.83%)** and **115 of 209 test errors (55.02%)**. All four involve immature granulocytes (IG).

| Pair in validation order | Validation errors | Test errors |
|---|---:|---:|
| IG and monocyte | 45 | 54 |
| IG and neutrophil | 31 | 29 |
| IG and erythroblast | 22 | 13 |
| IG and basophil | 15 | 19 |

The first two pairs also lead on the test set. The order then changes. IG and basophil account for 19 test errors, while eosinophil and neutrophil account for 14, one more than IG and erythroblast. A review based only on the top validation pairs would miss that shift.

## How to read the comparison

The top three validation pairs cover 96 test errors. Including the fourth adds 19 and takes the total past half of all test errors. The remaining 24 pairs account for 94 errors.

The denominator is the number of mistakes in each split. Overall, 2,363 of 2,572 test images were classified correctly. The 55.02% describes the concentration of errors, not the proportion of all images that were misclassified.

For each pair, count both directions once. For example, 29 monocytes were classified as IG and 25 IG images were classified as monocytes. Larger classes have more opportunities for mistakes, so this ranking alone cannot compare class-specific error rates.

## Checks and limits

The [evaluation code](experiment.py) stores eight true-label rows, eight predicted cell columns and a ninth column for unmapped outputs. The audit checks each row against class support and reconciles the diagonal with the recorded correct count. It stops if unmapped outputs appear.

Both directions are summed before ranking. Equal validation counts enter the cumulative totals together. The test set never breaks ties. This retrospective comparison uses the existing [aggregate metrics](metrics.json) and does not select a new model or change predictions.

Excluding repeated pixels removed one validation image and six test images. All 28 pair counts were unchanged in each split. This comparison does not establish donor independence, explain individual errors or measure clinical utility.

## Reproduce the results

From the existing repository root, run with Python 3.12 and the standard library.

```sh
python pair_review.py
python -m unittest -v test_pair_review
```

The script reports aggregate pair counts and cumulative totals for the original and deduplicated matrices. No images, model weights or per-image records are required.
