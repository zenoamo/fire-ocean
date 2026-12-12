# Adaptive MDO Runtime

MDO は候補を作るだけです。検証、隔離実行、比較、採用、ロールバックは AdaptiveController が行います。Runtime は MDO の内部を呼ばず、MDO は Runtime の設定を直接書き換えません。

## 候補

候補は既存の4提案に対応します。ID は `queue`、`memory`、`compute`、`network` です。

各候補は source_metrics、proposed_changes、interaction_terms、rationale、constraints、creation_timestamp、validation_status、measured_effect を持ちます。`expected_effect.kind` は `predicted`、`value` は null です。予測の数値モデルは無いので、改善量としては扱いません。

`measured_effect` は実験前は null です。Shadow 実験のあとには、Reference mix の時間差を measured として入れます。この差はキューやメモリ設定の効果ではありません。

## 検証

許可するキーは `queue_cap`、`memory_budget_bytes`、`kernel_backend`、`external_network` だけです。未知のキー、型の不一致、キュー上限超え、現在のキュー深さを下回る上限、メモリ天井の超過、利用不能なバックエンド、ノードが持たないバックエンド、`external_network: true` は拒否します。

## モード

`proposal_only` が既定です。候補を記録し、検証も実験もしません。

`validate_only` は検証までです。

`shadow` はライブ設定のコピーに候補を載せ、Reference mix を baseline と candidate で実行します。ライブの `configuration_hash` は変えません。記録するのは両設定、両計時、RSS サンプル、正確性、所要時間、比較結果です。RSS はピークではありません。

`controlled_apply` は `allow_controlled_apply` が true のときだけ設定として認められます。

## 採用

次をすべて満たすまで adopt しません。

1. 正確性チェックが成功している。
2. メモリ予算内である。
3. 所要時間が `time_limit_s` 以内である。
4. ノード状態が READY または BUSY である。
5. baseline 中央値が 1 ms 以上で、変動係数が 0.5 を超えない。
6. 反復数が `min_repeats`（既定 5）以上である。
7. 候補中央値が baseline の 1.5 倍を超えて悪化していない。
8. 計時が提案設定そのものを測っていて、`change_was_measured` が true かつ sample origin が kernel である。
9. 候補中央値が baseline より小さい。

不足やノイズは `hold` です。正確性失敗、予算超過、時間超過、ノード異常、1.5 倍を超える安定した悪化は `reject` です。速度だけでは採用しません。

同梱の Shadow 実験は Reference mix の往復であり、提案したキューやメモリの変更を実行経路が読みません。そのため `change_was_measured` は false のままで、この経路は `accept` しません。呼び出し側が渡したサンプルで採用機構を動かすことはできます。その記録の origin は `caller_supplied` であり、カーネル計時ではありません。

## ロールバック

適用前にライブ設定をハッシュ付きで積む。正確性の失敗などを `abort` すると、そのハッシュと一致する文書へ戻し、成功を記録します。スナップショットが無い、またはハッシュが一致しない場合は処理を停止し、以後の `run` はエラーになります。

設定の版はメモリ上の `versions` に残します。`default.json` は書き換えません。

## 履歴

`History.save` がサイクルの件数とロールバック記録を JSON で書きます。統計は記述統計で、信頼区間や有意性の判定は出しません。反復が 1 回のとき標本標準偏差は null です。
