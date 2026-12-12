# Distributed OKU

同一ホストでタスクを渡す層です。既定の Manager 起動では、この層のプロセスもソケットも開きません。

## NodeAgent

各エージェントはノード ID、ホストのプラットフォーム、CPU 数、搭載メモリ、利用可能バックエンド、実行中タスク数、完了数、状態を持ちます。バックエンドの既定は Reference だけです。インポート時にネイティブコードはコンパイルしません。

状態は `STARTING`、`READY`、`BUSY`、`DEGRADED`、`OFFLINE`、`STOPPED` です。既存レジストリの小文字状態とは別です。

ハートビートは時刻を更新し、停止中のエージェントは拒否します。タイムアウトを超えたエージェントは `OFFLINE` になります。

## 通信

メッセージはバージョン 1 の JSON オブジェクトです。pickle は使いません。1 MiB を超えるメッセージ、バージョン違い、JSON でないバイト列、NaN は拒否します。ログに載せるのは失敗の種類であり、ペイロードは出しません。

- `InProcessTransport` は同じプロセスの関数へ渡します。
- `LocalProcessTransport` は `python -m ultra_manager.distributed.worker` と改行区切り JSON で話します。
- `TCPTransport` は長さ付きフレームです。`tcp_enabled` が true で、宛先が許可リスト内の `127.0.0.1` または `::1` のときだけ接続します。外部ネットワークは false 固定で、名前解決もしません。

接続と読み取りにはタイムアウトがあります。

## タスク状態

`PENDING` → `ASSIGNED` → `RUNNING` → `COMPLETED`。失敗は `FAILED`、未開始の再割当は `RETRYING`、取消は `CANCELLED` です。

同じタスク ID の再投入は `DuplicateTask` で、2回目は実行しません。ノード選択は、`READY` かつ Reference を持つエージェントのうち、実行中タスク数が小さく、同数なら ID が小さいものです。

## 再試行と復旧

結果が既にあるタスクは再実行しません。`RUNNING` のまま結果が無いタスクは不定です。冪等フラグが立っていても再実行しません。未開始の `ASSIGNED` だけを、`max_retries` まで別ノードへ戻せます。

復旧イベントは RecoveryManager のリストに残します。

## 結果

ResultAggregator はタスク ID とノード ID を必須にします。不一致数と可逆フラグは measured で、0 と true のときだけ exact です。欠落と重複は別フィールドです。時刻の平均は値をソートしてから総和します。保存 JSON はタスク ID 順です。

## チェックポイント

v1 の `save_checkpoint` はそのままです。v2 は `save_task_checkpoint` で、checkpoint_id、task_id、node_id、configuration_hash、kernel_backend、execution_state、input_hash、result_hash、timestamp、format_version を要求します。`execution_state` が `completed` でないもの、欠測、封筒 SHA-256 の不一致は再開しません。配列そのものは入っていません。

## セキュリティ上やっていないこと

共有秘密や TLS クライアント認証は未実装です。複数ホストへの TCP も未実装で、許可リストに loopback 以外が入っていて TCP を有効にすると設定検証が拒否します。
