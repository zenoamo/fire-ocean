# ベンチマークの方法

`ultra_manager.benchmarks.suite.run_suite` が、短いシナリオ 13 個を順に実行します。Fire Ocean のリザーバは呼びません。カーネルはテスト用の可逆 uint64 mix で、要素数は 4 から 32 です。通信タイムアウトの確認は 0.3 秒で打ち切り、応答しない子プロセスは終了させます。

## シナリオ

1. 単一プロセスの NodeAgent
2. 同一ホストの子プロセス 1 つ
3. 2 つの NodeAgent と、明示的に有効化した loopback TCP
4. ノード停止後の割り当て失敗
5. 通信タイムアウト
6. 未開始タスクの再割り当て
7. 重複タスク ID の拒否
8. MDO の 4 候補
9. 未知キーとメモリ超過の拒否
10. Shadow mode
11. Controlled apply
12. Rollback
13. チェックポイント v2 の再開と改ざん拒否

シナリオ 11 と 12 の時間サンプルは呼び出し側が渡したものです。結果の `sample_origin` は `caller_supplied` です。カーネルが速くなったという測定ではありません。

シナリオ 1 と 10 の経過時間は `kind: measured` です。

## 統計

サンプルを昇順に並べ、平均はソート後の総和を個数で割ります。中央値は偶数個のとき両隣の平均です。標本標準偏差は n-1 で割り、個数が 2 未満なら null です。変動係数は標準偏差を平均の絶対値で割った derived 値で、平均が 0 のときは null です。p95 は順位 `ceil(0.95 * n) - 1` の値です。

これらは記述統計です。信頼区間、有意差、速度順位は出しません。1 回だけの観測にはその旨を note に書きます。baseline 中央値が 1 ms 未満、または変動係数が 0.5 を超える比較は、速度の採否に使いません。

RSS はプロセスのサンプルで、ピークメモリではありません。

## 再現

リポジトリ直下で `python -m pytest ultra_manager/tests/test_v02_integration.py::test_benchmark_suite_covers_the_required_scenarios -q` を実行すると、一時ディレクトリの JSON に同じシナリオが残ります。既定設定では `tcp_enabled` は false です。スイート内の loopback だけが、その実行のあいだ TCP を有効にします。

複数ホストでは実行していません。GPU 計時もありません。
