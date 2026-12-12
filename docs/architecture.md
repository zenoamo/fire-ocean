# 構成

Ultra Manager 0.2 は、既存のローカル制御面の外側に配送と適応制御を足したものです。Fire Ocean の更新式と `docs/evaluation-freeze.md` は変更しません。OKU Lab の測定ファイルも変更しません。

## モジュール

- `core` が Manager と Coordinator を持ちます。Coordinator だけが通信、タスク、MDO、Runtime、Distributed、Adaptive を接続します。
- `communication` はプロセス内の割り当てメッセージです。既定の宛先にソケットは使いません。
- `nodes` と `tasks` は、単一プロセスの登録ノードとキューです。状態名は従来の小文字のままです。
- `mdo` は4種類の提案を返します。Runtime も設定ファイルも書き換えません。
- `oku_runtime` は予算、バックエンド選択、チェックポイント、1回の mix 実行です。
- `oku_kernels` は Reference と、任意の C++ / AVX2 / Windows x64 アセンブリです。
- `distributed` は NodeAgent、配送、再試行、結果集約、復旧です。
- `adaptive` は候補の検証、隔離実験、採用判断、ロールバックです。
- `monitoring` は既存のスナップショットに加え、渡された数値へ kind を付けます。

依存は Coordinator から各パッケージへ向かいます。`distributed` は `adaptive` と `core` を import しません。`adaptive` は `distributed` と `core` を import しません。

## データフロー

1. `submit` はローカルキューへタスクを置き、MDO にスナップショットを渡し、Runtime が提案を検証します。既定では適用しません。
2. Runtime が Reference mix を実行し、`configuration_hash` を結果へ付けます。
3. 明示的に呼んだ `DistributedCoordinator` が NodeAgent へ JSON タスクを渡します。起動時には渡しません。
4. `AdaptiveController.run` が候補を作ります。`proposal_only` ではここで止まります。`shadow` は隔離した設定で Reference mix を計時し、ライブ設定のハッシュは変えません。
5. `controlled_apply` は `allow_controlled_apply` が true のときだけ有効です。Reference mix の計時だけでは候補を採用しません。採用記録は、呼び出し側が `change_was_measured` を立てたサンプルに対してだけ作られ、そのサンプルはカーネル計時ではないと記録します。

## 設定

トップレベルの `transport` は `local` 固定です。`distributed.transport` が `tcp` でも、この値は変わりません。`distributed.tcp_enabled` の既定は false です。`adaptive.mode` の既定は `proposal_only` です。

`configuration_hash` は、transport、予算、カーネル順、MDO モード、adaptive モードを並べた JSON の SHA-256 です。性能の測定値ではありません。

## 未実装

複数マシンへの常駐クラスタ、GPU、資格情報の認証、Linux アセンブリ、提案設定そのものを計時する実験は未実装です。チェックポイント v2 は配列本体を保存しないため、`input_hash` と `result_hash` を配列から再計算しません。改ざん検出は封筒の SHA-256 です。
