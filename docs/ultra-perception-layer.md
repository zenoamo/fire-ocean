# Ultra Perception Layer

UPL は `ultra_manager/perception/` にあります。Fire Ocean の更新式と OKU の測定ファイルは変更しません。

## 実装済み

入力は `SourceDocument` に揃えます。原文は残し、正規化は NFC と行末空白の除去だけです。NFKC は使いません。

テキストは文に分け、ルール `upl-rules` 1 が Entity、Attribute、Relation、時刻、イベントを出します。数値と単位は別フィールドです。否定は polarity `negative` で、正の測定としては保存しません。時刻が無い文に絶対時刻は補いません。相対時刻から計算した日付は `INFERRED` で、観測とは分けます。

画像はヘッダの形式と寸法だけです。センサーは CSV / JSON の時刻と値で、外れ値候補の `confirmed_anomaly` は false のままです。音声は WAV ヘッダまでで、transcript は null です。動画はバイト数だけを見て、フレームは null です。

パイプラインは属性名と単位を Learning に渡します。同じ属性構造を持つ対象は概念候補になり、値の一致だけでは同じ構造になりません。`human_confirmed` と reviewer が揃うまで候補のままです。失敗した実行は `ok: false` で、グラフは成功結果に載せません。

汎化用データは `datasets/upl-generalization-eval-1/` です。`upl-synthetic-eval-1` は別ファイルのままです。

## 実験的

曖昧語は `バンク` と `ジャガー` の固定表です。未分類の対象は概念候補になり、人が `human_confirmed` を立てるまで昇格しません。新規性スコアは既知集合に無いかどうかで、正しさとは別です。

## 設計段階

画像認識、音声認識、動画、埋め込みモデル、外部 API、校正済みの確率は未接続です。`external_models` と `external_network` は false 以外を拒否します。

## 既存システム

Fire Ocean へは新しい `RelationGraph` へ推論三重項をコピーします。リザーバは呼びません。因果仮説はコピーしません。

OKU Runtime へは既存の `Scheduler` でジョブ ID を取り、テキストを `batch_chars` で分けます。カーネル実行器の命令は増やしていません。

MDO へは測定値のスナップショットを渡し、提案の `claimed_improvement` は null のままです。抽出した関係は書き換えません。
