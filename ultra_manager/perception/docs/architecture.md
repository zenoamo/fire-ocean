# 構成

UPL は `ultra_manager/perception/` の中にあります。依存は ingestion、representation、grounding、structure、learning、evaluation、pipeline の順です。adapters と CLI は pipeline の結果を外に渡します。`core` は perception を遅延 import します。

## 実装済み

- テキストを `SourceDocument` にし、NFC で正規化する。
- `upl-rules` 1 が Entity、Attribute、Relation、時刻、イベント、因果仮説を出す。
- パイプラインが属性の名前・値・単位を `ConceptLedger.observe` に渡す。
- 同じ属性構造（名前、単位、極性）を持つ Entity から概念候補を作る。根拠の Entity ID を残す。
- 値だけの一致は `value_coincidence` として分け、構造の一致にはしない。
- 候補は `human_confirmed` と reviewer が揃うまで昇格しない。
- Knowledge Graph の重複 ID、参照切れ、向き、孤立、循環、退役ノード、出典欠落、矛盾属性を記録する。矛盾は消さない。
- 差分に `reason` と `origin` を残す。
- train / dev / eval / stress のカード、内容ハッシュ、split 間の重複検査。
- held-out 評価、誤りレコード、Markdown / JSON レポート。
- 校正用の ECE、Brier、ビン統計。`calibrated` は false のまま。
- 文字数、Entity 数、Relation 数、ノード数、エッジ数、タイムアウト、メモリ見積もりで停止する。失敗時のグラフは成功結果にしない。
- 反復測定の中央値、平均、標準偏差、最小、最大、p95、変動係数。n が 2 未満の標準偏差は null。
- CLI: `dataset validate`、`dataset inspect`、`evaluate`、`analyze-errors`、`benchmark`、`graph validate`、`report`。

## 実験的

固定の曖昧語彙、値の一致候補、既知集合に無いことを 1 とする新規性スコア。

## 設計段階

画像の内容理解、音声認識、動画フレームの認識、埋め込み、外部 API、校正器を当てた確率。
