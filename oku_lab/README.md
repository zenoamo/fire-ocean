# 億 / OKU — Fire Ocean Compute Lab

Phase 1 のリザーバ測定エンジンです。対象は `fire_ocean/reservoir.py` の `ReversibleChaosReservoir` で、呼び出し方は既存のままです。OKU はアルゴリズム、リーク、結合、`docs/evaluation-freeze.md` の凍結条件を変えません。

計算バックエンドは NumPy（CPU）です。GPU の型番は検出できたときだけ記録し、GPU 上の実行時間は出しません。

## 測定するもの

各ケース（ノード数 × dense / sparse）について:

| 項目 | 種別 |
|---|---|
| 初期化時間（コンストラクタ 1 回） | 実測 |
| `run` の実行時間、ms/step、steps/s | 時間は実測、率は実測からの算出 |
| `reverse_run` の実行時間とスループット | 同上 |
| エントロピーテープのビット数と格納バイト数 | 実測。率は算出 |
| プロセス RSS のサンプル最大 | 実測（サンプル間隔より短いスパイクは下限） |
| 実行前のピーク容量 | 推定。安全判定にだけ使う |
| 初期状態への bit 一致 | 実測。要求した繰り返しのすべてが一致したときだけ `passed` |

`node_count` は両ブロックの合計（`2 * n_per_block`）です。コンストラクタ引数は `n_per_block` として別欄に残します。

テープ率は二つ記録します。

- `bits_per_node_per_step` … 分母は `2 * n_per_block`
- `bits_per_block_node_per_step` … 分母は `n_per_block`（Fire Ocean のスケール表が「per node」と呼んでいる側）

繰り返しの統計は平均、中央値、標本標準偏差（n−1）、最小、最大です。観測が 1 回のとき標準偏差は null です。0 とは書きません。ウォームアップ（`run` → `reverse_run` → `reset`）は統計に入れません。時計は `time.perf_counter` で、計時区間はコンストラクタ、`run`、`reverse_run` だけです。

可逆性の `passed` は、要求した繰り返しのすべてが、`run` の直前の `a` / `b` / テープバイト列 / ビット数 / ステップ数へ戻ったときだけ真です。1 回でも欠ければ真にしません。

## メモリ安全

ケースを始める前に容量モデル `oku_reservoir_peak_v1` でピークを推定します。dense は QR のピークとして n×n の float64 行列 7 枚、sparse は索引と重み、テープ項は「毎ノードにフラグを書いた」上限です。この推定は使用量の測定ではありません。

`estimated_peak_bytes > floor(空きメモリ × safety_fraction)` のとき、リザーバは構築せず、status を `aborted`、段階を `preflight` として理由を残します。既定の `safety_fraction` は 0.5 です。比率を変える実行は別設定として記録されます。

```text
python -m oku_lab.scripts.run_scale --safety-fraction 0.8
```

構築後に `MemoryError` が出た場合も時間を埋めず、`aborted` / `runtime` として残します。

## プロファイル

`oku_lab/config/benchmark_profiles.json`

- `reservoir_smoke` … テストと動作確認。スケール結果ではない
- `reservoir_scale` … 仕様のノード数（64 から 131072）を dense と sparse の両方で測る

`reservoir_scale` の `input_dim` 32 と seed 0 は `examples/benchmark_scale.py` と揃えています。ステップ数、繰り返し、dense/sparse の分け方は違うので、README のスケール表の再掲ではありません。

## 実行

リポジトリ直下で:

```text
python -m pip install -r oku_lab/requirements.txt
python -m pytest oku_lab/tests -q
python -m pytest tests -q
python -m oku_lab.scripts.run_scale --profile reservoir_smoke
python -m oku_lab.scripts.run_scale
```

`run_scale` の既定プロファイルは `reservoir_scale` です。`python -m oku_lab.scripts.run_all` も Phase 1 では同じスケール測定です。

結果は `oku_lab/reports/<experiment_id>.json` と `.csv` です。JSON に設定、生の繰り返し、ホスト、`fire_ocean/reservoir.py` の sha256、git commit、dirty フラグが入ります。作業ツリーが dirty の記録は、その commit だけでは同じ配置を指しません。

終了コードは、記録を書き終えたら 0（中止ケースを含みます）、ケースが例外で終わったら 1、プロファイル名や引数が不正なら 2 です。

任意依存は `pip install -e ".[oku]"` でも入ります。Fire Ocean 本体の依存は numpy のままです。

## 分析（Phase 2）

測定アルゴリズムは Phase 1 のままです。Phase 2 は記録の検証、条件が揃ったケースだけのスケーリング整理、記述統計、レポート出力です。新しい Python パッケージは入れていません。

新しい実行では、Python、OS、CPU、NumPy、バックエンド、開始・終了時刻、プロファイルの sha256、設定スナップショット、git commit、dirty、変更ファイルのパス、`git diff HEAD` の sha256 を記録に足します。diff の本文と未追跡ファイルの中身は保存しません。git が使えないときはその理由を残して測定は続けます。Phase 1 で既に書いた JSON / CSV は読み取り専用で、欠ける項目を後から埋めません。

```text
python -m oku_lab.scripts.validate oku_lab/reports/<experiment_id>.json
python -m oku_lab.scripts.analyze oku_lab/reports/<experiment_id>.json
python -m oku_lab.scripts.report oku_lab/reports/<experiment_id>.json
```

`analyze` は標準出力に件数だけ出します。ファイルを書くのは `--output-dir` を渡したときです。`report` は JSON、CSV、Markdown を `<experiment_id>.analysis.*` として書きます。検証に失敗した記録は直しません。引数が不正なら終了コード 2、記録が検証に失敗したら 1 で、そのときは分析ファイルを書きません。

スケーリング比は、結合、steps、repeats、warmup、seed、input_dim、fan_in、リザーバパラメータ、バックエンドが同じ完了ケースのあいだだけです。揃わないケースは除外理由つきで残します。`bits_per_node_per_step` の分母は `2 * n_per_block`、`bits_per_block_node_per_step` の分母は `n_per_block` です。標本標準偏差は観測が 1 回なら null です。信頼区間と有意差検定は出しません。

## まだ無いもの

可逆性専用ベンチ、学習、自律、SQLite、ダッシュボード、GPU 実験バックエンドは未実装です。記録にも分析にも GPU 上の実行時間はありません。
