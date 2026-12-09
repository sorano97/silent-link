# Silent Link

Silent Link は、声を出さずに口を動かしたときの表面筋電（sEMG）から、日本語の母音やひらがなを認識する研究試作です。MuscleBIT と OpenSignals から LSL 経由で信号を収録し、収録画面の合図をもとに波形を切り出して、オフラインで評価します。

## センサーなしで試す

リポジトリをクローンするか、ZIPをダウンロードして展開してください。手元の [提示練習ページ](MuscleBIT_preparation/output/next_randomized_pilot_20261102/rehearsal.html) をブラウザで開くと、5母音のランダム提示を試せます。Python の模擬収録・解析を確認する場合は、Python 3.11 以降で以下を実行します。

```sh
cd MuscleBIT_preparation
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
```

別の提示計画を作る場合も `MuscleBIT_preparation` から実行します。

```sh
.venv/bin/python src/prepare_pilot.py --output output/rehearsal-demo --repetitions 10 --seed 20261102
```

## 収録と評価

- MuscleBIT で収録する際は `--device-id` に使用する機器の識別子を指定します。[収録の流れ](MuscleBIT_preparation/README.md)・[正式収録](MuscleBIT_preparation/FORMAL_START.md)
- 5母音のモデル比較は、手元の収録フォルダを指定します。縮小LDAとMiniRocket＋Ridgeの比較用環境の作り方を記載しています。ほかの構成には追加ライブラリ、外部実装、事前学習済みの重みが必要な場合があります。[モデル比較のセットアップと実行手順](MuscleBIT_preparation/BENCHMARK_NEW_DATA.md)
- 五十音評価は `benchmark_gojuon.py`（セット単位の交差検証）と `benchmark_gojuon_holdout.py`（収録を分けた評価）です。候補選定に使う過去の集計を同梱しています。[母音のモデル比較](MuscleBIT_preparation/reports/model_benchmark_20261105/report.md)・[五十音の評価結果](docs/gojuon-results.md)
- 収録課題の設計と比較対象の資料は [語彙案](docs/recording-vocabulary.md) と [コーパス調査](docs/corpus-survey.md) にあります。

このリポジトリに収録済みの筋電波形、試行単位の実測結果、学習済みの重みは含まれません。公開しているスコアは同日・同一装着での探索結果です。

## 過去のコードと資料生成

- [archive/](archive/) に、作業フォルダに残っていた収録コードの旧版、2026年11月のベンチマークで保存したコード、および当時の依存関係の一覧があります。
- `scripts/build_silentlink_v02.py` は `python-docx` と手元の v0.1 仕様書を使って追補案を生成します。引数は `元のWordファイル 出力Wordファイル` の順です。
- `scripts/make_electrode_sheet.py` は `reportlab` と Arial 系フォントで原寸シートを生成します。引数に出力先を指定します。フォントの場所は `--fonts` で指定できます。

このリポジトリのライセンスは未指定です。外部ライブラリやモデルには、それぞれの配布元の利用条件が適用されます。
