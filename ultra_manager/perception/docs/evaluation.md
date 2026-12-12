# 評価

`upl-synthetic-eval-1` は文法内の 8 文です。`run_benchmark` の F1 は 1.0 です。このファイルは Phase 2 で変更していません。

`upl-generalization-eval-1` は言い換え、語順、否定、曖昧、複数 Entity、単位、時刻、因果の非主張、未知の述語、未知の型、矛盾、不完全文を含む 17 文の eval です。train 2 文、dev 2 文、stress 6 文は別ファイルです。held-out コマンドは eval 以外を拒否します。stress の精度は null です。

ルールは eval の文に合わせて変えていません。`rules_adjusted_on_this_split` は false です。

## upl-rules 1 の記録

dataset content hash `b8b00545c8b49a66f369f2527df4ecb8ecf1d5f0fbc959711aa73234343000fa`。設定ハッシュ `7c0bd7ec8733a863da1d2946fb4e6745f37fb11612988fcc68f90dfbec732e43`。評価 ID `run_62e3443ebba82cff`。

| 指標 | 値 |
|---|---|
| Precision | 1.0 |
| Recall | 0.75 |
| F1 | 0.8571428571428571 |
| Exact Match | 0.7647058823529411 |
| Entity F1 | 0.8571428571428571 |
| Attribute F1 | 0.8 |
| Relation F1 | 0.8 |
| Temporal F1 | 1.0 |
| Unknown Detection | 1.0 |
| Ambiguity Detection | 1.0 |
| Unsupported Claim Rate | 0.0 |
| Contradiction Detection | 1.0 |

誤りは Entity Miss 5、Attribute Miss 2、Unknown Misclassification 1 です。未知構文「都市としての函館を記録する。」と未知の述語「好む」は抽出できていません。Precision 1.0 は、この 17 文で予測キーが正解の部分集合だったという記録です。実世界一般の精度ではありません。

正解が無い指標と、校正行が 8 未満のスロットは null です。
