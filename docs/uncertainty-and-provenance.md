# 不確実性と出典

抽出は、ソースがそう書いているという観察です。UPL はそれを `CONFIRMED` にしません。

## 状態

- `SUPPORTED`: ソースが肯定している
- `REFUTED`: ソースが否定している
- `INFERRED`: アンカー時刻からの計算など、観察そのものではない
- `HYPOTHESIS`: 因果の候補
- `AMBIGUOUS`: 複数の解釈を保持している
- `UNKNOWN`: 足りない情報。時刻は補わない
- `CONFIRMED`: 別の検証手続き用。ルール抽出では使わない

## 信頼度

`extraction_confidence`、`grounding_confidence`、`relation_confidence`、`temporal_confidence` を分けます。ルールが出す数は `calibrated: false` で、確率ではありません。校正分割以外では期待校正誤差を出しません。

## 出典

各要素は source_id、source_span、source_timestamp、extraction_model、extraction_version、processing_configuration、parent_observation_ids を持てます。スパンは正規化後の文字列に対する位置です。
