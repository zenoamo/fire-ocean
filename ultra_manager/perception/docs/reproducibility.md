# 再現

リポジトリ直下で実行します。外部モデルは使いません。

```text
python -m pytest ultra_manager/perception/tests ultra_manager/tests ultra_manager/oku_kernels/tests -q
python -m pytest oku_lab/tests -q
python -m pytest tests/ -q
python -m ultra_manager.perception.cli dataset validate ultra_manager/perception/datasets/upl-generalization-eval-1
python -m ultra_manager.perception.cli evaluate ultra_manager/perception/datasets/upl-generalization-eval-1/eval.json
python -m ultra_manager.perception.cli benchmark --repeats 5 --text "大阪は都市である。"
```

held-out の評価 ID は、データセットの content hash、既定設定のハッシュ、`upl-rules`、版 `1`、split から決まるので、同じファイルなら同じ ID になります。今回の eval は `run_62e3443ebba82cff` です。

既定の perception 設定ハッシュは `7c0bd7ec8733a863da1d2946fb4e6745f37fb11612988fcc68f90dfbec732e43` です。Ultra Manager `default.json` の実行時ハッシュは `6e78695d00ed8450f61aa57d6ee276dc6a0271ef64b810813bede53bdeb1c2a4` です。

GitHub Actions のジョブは `ultra_manager/perception/tests` を含むため、Phase 2 のテストもその段で走ります。この作業環境では Actions 自体は実行していません。

RSS は `psutil` があるときのプロセスサンプルです。ピークではありません。
