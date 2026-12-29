# Blood cell precision–recall audit

**Individual project by Varsha S Rao**

The original classifier had 18 output columns. Eight correspond to blood cell labels with test examples. The other ten arose from directory names. This audit checks which precision–recall curves can be interpreted.

## Eight curves with positive examples

Both saved notebook figures cover 2,572 test images. The corrected figure uses eight folders and the matching output columns. The same eight areas appear in the 18-output figure to two decimal places.

| Label | Output column | Test images | PR AUC |
|---|---:|---:|---:|
| Basophil | 1 | 184 | 0.96 |
| Eosinophil | 5 | 469 | 1.00 |
| Erythroblast | 6 | 234 | 0.97 |
| Immature granulocyte | 7 | 435 | 0.93 |
| Lymphocyte | 9 | 183 | 0.98 |
| Monocyte | 10 | 214 | 0.90 |
| Neutrophil | 11 | 500 | 0.98 |
| Platelet | 12 | 353 | 1.00 |

Each area is the trapezoidal integral of precision against recall as the threshold on one cell score varies. Average precision uses a different integration rule. Class prevalence also affects interpretation.

The two 1.00 values are rounded. The repository confusion matrix shows that the highest-scoring class was wrong on 18 of 469 eosinophil images and 10 of 353 platelet images. A curve evaluates the ranking for one class across many thresholds. The confusion matrix uses one winning label per image.

## Why ten curves were excluded

The 18-directory run emitted ten warnings about missing positive examples. Its ten unsupported curves each displayed 0.50. With no positive examples, recall is undefined. Those numbers cannot tell us how well the model ranks positives and should be excluded from any class average.

The corrected code keeps the original output positions without renormalizing their scores. The eight-class figure labels column 6 as “Erythrocytes”. The loader, the 18-class figure and the repository mapping identify that folder as erythroblast, so this report uses erythroblast.

The areas were transcribed from the two saved legends. The test counts and examples of top-label errors come from the repository's original test metrics. The test set contains repeated images, and the notebook does not establish independence by donor. The saved plots alone cannot recover scores at a particular threshold or verify the checkpoint identity. No predictions were regenerated for this review.

## Check the saved record

Run these commands in the repository root with Python 3.12. The default summary uses the standard library and reads the existing metrics.json. The tests also require NumPy and scikit-learn.

~~~sh
python pr_audit.py
python -m unittest -v test_pr_audit
~~~

The tests check the mapping against experiment.py and reconcile support with each row of the test confusion matrix. A numerical check uses grouped hard decisions to test integration only. Those counts cannot recover a curve based on continuous scores.

## Optional local evaluation

Use the existing repository dependencies, original dataset archive and private reference weights. Both files must pass the repository's hash checks. The runner performs no downloads or training.

~~~sh
python pr_audit.py --archive /path/to/blood.zip --weights /path/to/model.weights.h5
~~~

The runner reads the original test split, preserves all eight mapped scores and compares each computed area to the rounded legend. It prints aggregate values and match flags. The audit files contain no images, weights, filenames of individual samples or individual scores.
