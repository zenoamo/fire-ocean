# Ultra Perception Layer

Ultra Manager の中にある、テキストと表形式の入力を記号へ変える層です。抽出結果は出典つきの観察であり、確認済みの事実ではありません。

外部モデルのダウンロードと外部ネットワークは設定で無効です。画像認識と音声認識は未接続で、文字起こしや物体名は作りません。

## 状態

実装済み: テキストの正規化と文分割、ルールによる Entity / Attribute / Relation / Temporal 抽出、出典、未校正の信頼度、不確実性ラベル、Knowledge Graph、Event Graph、因果仮説、概念候補、属性構造による概念候補、改訂履歴、分離した合成評価、誤りレコード、Fire Ocean / OKU Runtime / MDO への受け渡し。

実験的: 固定の曖昧語彙、値が同じだけの一致候補、新規性スコア。

設計段階: 画像の内容理解、音声認識、動画のフレーム認識、校正済み確率、ニューラル抽出。

詳細は `perception/docs/architecture.md` と `docs/ultra-perception-layer.md` です。
