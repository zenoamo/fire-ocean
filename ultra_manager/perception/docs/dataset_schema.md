# データセット

各カードは次のフィールドを持ちます。

- `dataset_id`
- `version`
- `split` : `train`、`dev`、`eval`、`stress`、`calibration`
- `source`
- `annotation_schema_version` : `upl-ann-1`
- `content_hash` : `content_hash` 自身を除いた JSON の SHA-256
- `annotation_status`
- `cases`

`rules_adjusted_on_this_split` は、その split に合わせてルールを変えていないことを示すフラグです。現在のカードは false です。

## 配置

- `datasets/upl-generalization-eval-1/train.json` : 2 文
- `datasets/upl-generalization-eval-1/dev.json` : 2 文
- `datasets/upl-generalization-eval-1/eval.json` : 17 文、`upl-generalization-eval-1` version 1
- `datasets/upl-generalization-eval-1/stress.json` : 6 文。`score` は false
- `datasets/upl-calibration-1/calibration.json` : 手で付けた信頼度行。抽出精度ではありません
- `tests/fixtures/eval.json` : `upl-synthetic-eval-1`。内容は据え置き

split をまたぐ完全一致と、空白を畳んだ NFC の一致は `find_leakage` が返します。同じカード内の重複文は `validate_dataset` が拒否します。

stress と calibration からは精度を出しません。正解キーが無い指標は null です。
