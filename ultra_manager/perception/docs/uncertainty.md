# 不確実性

抽出はソースがそう書いているという観察です。ルールは `CONFIRMED` を付けません。出典の `source_id` が空ならグラウンディングは拒否します。

## 実装済み

- 肯定は `SUPPORTED`、否定は `REFUTED`。否定から同じ値の肯定属性は作りません。
- 時刻が無い文の値は null、状態は `UNKNOWN` です。絶対時刻は補いません。
- 相対時刻から計算した日付は `INFERRED` で、`observed` は false です。評価の時刻キーからは外れます。
- 曖昧語は両方の解釈を `AMBIGUOUS` で残します。
- 「あと」は時間的前後です。`causal_claim` は false です。「因果は不明」または「断定できない」は `not_identified` です。
- Unknown Detection は `expect_uncertainty: UNKNOWN` の文だけを見ます。Ambiguity Detection は `AMBIGUOUS` の文だけを見ます。
- 信頼度の四スロットは未校正です。`calibrated` の既定は false で、確率とは書きません。

## 実験的

校正分割に 8 行以上あるスロットだけ、ECE、Brier、ビンの平均を derived として計算します。計算しても `calibrated` は false のままです。3 行の `relation_confidence` は null です。

## 設計段階

校正器を学習して確率へ写す処理は未接続です。
