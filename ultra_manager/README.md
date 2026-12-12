# Ultra Manager

OKU のカーネル実行を、プロセス内と同一ホスト上で管理する層です。Fire Ocean のリザーバと凍結評価は呼び出しません。

既定の `transport` は `local`、`external_network` は false です。Manager の起動ではソケットも子プロセスも開きません。TCP は `distributed.tcp_enabled` が true のときだけ、許可リストに入った loopback へ接続します。

## 流れ

Manager がローカルノードへ割り当てメッセージを送り、MDO が ΔNetwork / ΔCompute / ΔMemory / ΔQueue の候補を返します。候補の `expected_effect` は予測枠で、数値は入りません。既定の adaptive mode は `proposal_only` であり、実行パラメータは変わりません。

検証のあと、NumPy の可逆 uint64 mix を実行します。各成功結果には `configuration_hash` が付きます。Distributed coordinator は、呼ばれたときだけ同一プロセスの NodeAgent、標準入出力の子プロセス、または loopback TCP に同じカーネルを渡します。

C++、AVX2、x86-64 アセンブリはソースとビルド手順を同梱しています。コンパイラや CPU 機能が無いときは、そのバックエンドを利用不可として記録し、プロセスは続けます。適応実験は Reference だけを計時し、ネイティブバックエンドの採否には使いません。

## 実行

リポジトリ直下で:

```text
python -m pytest ultra_manager/tests ultra_manager/oku_kernels/tests -q
python -m pytest oku_lab/tests -q
python -m pytest tests -q
```

カーネル時間の比較は `ultra_manager.oku_runtime.executor.compare_backends` です。利用不可のバックエンドに時間は入りません。シナリオ一式は `ultra_manager.benchmarks.suite.run_suite` です。

Perception Layer は `ultra_manager/perception/` です。既定では外部モデルも外部ネットワークも使いません。説明は `docs/ultra-perception-layer.md` です。

詳細は `docs/architecture.md`、`docs/distributed-oku.md`、`docs/adaptive-mdo-runtime.md`、`docs/benchmark-methodology.md` にあります。

## まだやっていないこと

複数ホストへの配送、GPU、共有秘密による認証、Linux 用アセンブリは未実装です。Reference mix の計時はキューやメモリ上限の改善証拠にはせず、その経路では候補を採用しません。
