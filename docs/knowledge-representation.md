# 知識表現

形式バージョンは 1 です。ノードとエッジは ID で一意です。同じ ID の再追加は拒否します。削除 API は無く、退役フラグで残します。

## Knowledge Graph

ノードは Entity です。エッジは subject から object への述語で、`causal_claim` は false です。検索はフィールドの一致、部分グラフは指定ノードの内側、差分は追加・変更・削除の ID です。同じ正規化名と型が複数あるときは重複候補です。

属性の値が同じ対象と同じ名前で食い違うときは、両方を残して `Attribute Mismatch` にします。

## Event Graph

イベントは参加者、種別、開始、終了、出典、不確実性を持ちます。前後リンクの関係名は `temporally_precedes` で、因果主張は false です。

## 因果仮説

状態は `correlation_only`、`temporal_precedence_only`、`not_identified`、`source_reports_experiment`、`experimentally_supported`、`refuted` です。

「AのあとB」は時間的先行です。文書に「因果は不明」または「断定できない」があるときは `not_identified` です。`experimentally_supported` は実験 ID が無いと拒否します。共起だけではこの状態にしません。

## 改訂

支持、反証、型の変更は履歴に前後の状態を残します。概念候補の自動昇格はしません。
