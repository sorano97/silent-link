# 新しいデータで5母音のモデルを比較する

縮小LDA（SL001）とMiniRocket＋Ridge（SL032）を、5母音のみと5母音＋休止の2課題で比較します。環境のセットアップにはセンサーを使いません。モデルの学習・評価には、手元にある収録データが必要です。公開リポジトリには実測波形を含めていません。

## セットアップ

リポジトリのルートから実行します。以下はmacOS・Linux向けの例です。Python 3.12を使います。

```sh
cd MuscleBIT_preparation
python3.12 -m venv .benchmark-venv
.benchmark-venv/bin/python -m pip install -r requirements-benchmark.txt
.benchmark-venv/bin/python -m pip check
```

この環境には、基本の依存関係に加えて、MiniRocketの実装を含むaeonが入ります。収録データなしで環境を確認するには、次を実行します。

```sh
.benchmark-venv/bin/python -c 'from sklearn.discriminant_analysis import LinearDiscriminantAnalysis; from aeon.classification.convolution_based import MiniRocketClassifier'
.benchmark-venv/bin/python src/run_model_benchmark.py --help
```

ほかの構成には追加ライブラリ、外部実装、学習済みの重みが必要な場合があります。当時の環境の記録は [アーカイブ](../archive/environment_20261105/requirements-benchmark-freeze.txt) にあります。

## 手元の収録データで実行する

主比較と補助確認のそれぞれに、LSL収録で作成した `metadata.json` と `signals.csv.gz` が入ったフォルダを指定します。入力は5母音・動作区間2秒の収録です。主比較は10セット、補助確認は別の1セットを想定しています。

最初の2行を実際のフォルダに置き換え、出力先にはまだ存在しない名前を指定します。

```sh
main_run="/path/to/main-run"
early_run="/path/to/early-run"
export SL_BENCH_OUT="$PWD/reports/model_benchmark_new"
export SL_BENCH_SEED=20261105

.benchmark-venv/bin/python src/prepare_model_benchmark.py \
  --output "$SL_BENCH_OUT" --main "$main_run" --early "$early_run"
.benchmark-venv/bin/python src/run_model_benchmark.py --ids SL001 SL032
.benchmark-venv/bin/python src/summarize_model_benchmark.py
```

結果は出力先の `report.md`、`audit.json`、`runs/` に保存されます。準備コマンドは既存の出力フォルダに上書きしません。比較をやり直す場合は、別の出力先を指定してください。

## 評価条件の注意

- ラベルは5母音と休止に固定されています。子音付き母音や単語を扱う場合は、課題に合わせて比較用コードを拡張します。
- `--expected-baseline` は既存のLDA結果との再現照合に使用する任意の引数です。新しい収録の比較では省略します。
- 集計レポートには2026年11月の実験を説明する固定文があります。新規収録の評価条件は、出力先の `dataset_manifest.json` と `runs/` を参照してください。
