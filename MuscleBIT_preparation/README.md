# MuscleBIT 日本語実測準備

初めに [当日手順書](guides/MuscleBIT_初回実測手順.md) を開いてください。

**2026-11-02：装着済み50試行の予備収録が完了。** 49試行の探索的な5母音正答率65.3%を、連続波形から`src/analyze_pilot.py`で再現できます。正式精度ではありません。

- 次回のランダム提示：`src/record_lsl.py --device-id "機器ID" --persistent-ui --repetitions 10 --order randomized --seed 20261102`
- センサなし練習：[練習画面](output/next_randomized_pilot_20261102/rehearsal.html)、[提示計画とコマンド](output/next_randomized_pilot_20261102/収録前メモ.md)
- 控えの作成：`src/prepare_pilot.py --output output/新しい名前`
- オフライン解析：`src/analyze_pilot.py --input data/lsl_pilot/RUN --output reports/新しい名前`

以下のdemoは模擬信号によるソフトウェア検証用です。

- `src/record_hiragana.py --demo`：ブラウザで大文字提示、4block、4ch、試行ごとに保存
- `src/check_signal_quality.py --demo --live`：4ch波形・統計
- `src/eval_my_hiragana.py --demo --input RUN`：別block評価・Learning Curve・自動レポート
- `protocol.md`：事前固定条件とStage 1〜5
- `logs/experiment_log_template.md`：配置写真や実験状況の記録

**2026-10-05更新：OpenSignals→LSL→Pythonで4ch・1000 Hz受信を2026-10-03に確認済みです。** Bluetoothシリアルへの直接接続は依然不安定です。新しい [LSL確認用収録の手順](LSL_START.md) の `src/record_lsl.py` を使用します。開始待ち・一時停止中も連続受信し、画面合図のpublish/ackと未補正LSL時刻・時計補正値を保存します。

この段階の記録は **パイロット専用、正式な分類評価不可** です。画面表示とセンサ取得の物理遅延・電極配置・実発話の対応は未検証です。既存 `record_hiragana.py` の実機経路は待機/保存中の連続受信を行わないため、正式実測には使用しません。既存demoは引き続きソフトウェア検証用です。

コマンドは `MuscleBIT_preparation` から実行してください。模擬入力のセットアップは[リポジトリのREADME](../README.md)にあります。


## 正式収録（OpenSignals + LSL）

`FORMAL_START.md` を参照。2026-11-01に電極未装着・1試行の実機確認で、連続受信→合図→試行切り出し→元波形との一致まで成功。装着後の同期・波形品質と100試行の正式収録は未実施。

2026-11-01：電極未装着の実機パイロットを再完走。OpenSignalsの保存TXTとPython側の89,056サンプルが連続区間として完全一致。LSL時刻のばらつきに対応する明示オプション `--timestamp-mode linear` を正式収録プログラムに追加し、このパイロットの5試行をオフラインで切り出せることと元波形との一致を確認（分類評価には使用不可）。続いて`--check-only --timestamp-mode linear`で新しい実機収録と切り出しに成功。装着後の物理遅延・発話との対応は引き続き未確認。詳細は `FORMAL_START.md` と `VERIFICATION.md`。
