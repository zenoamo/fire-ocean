# 抽出の評価

文法内の合成セット `upl-synthetic-eval-1` は `tests/fixtures/eval.json` です。`run_benchmark` はこの eval split だけを受け、開発用 `dev.json` は拒否します。ファイルの内容は Phase 2 でも変えていません。

言い換えや未知の語順を含むセットは `upl-generalization-eval-1` です。train、dev、eval、stress に分かれ、held-out の報告は eval だけです。stress は精度にしません。指標の定義と今回の記録は `ultra_manager/perception/docs/evaluation.md` です。

このどちらも短い合成文です。実世界一般の精度ではありません。ルール強度は未校正です。

実行はリポジトリ直下で `python -m pytest ultra_manager/perception/tests -q` です。
