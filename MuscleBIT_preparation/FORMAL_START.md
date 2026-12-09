# 正式収録（OpenSignals + LSL）の手順

**状態：2026-11-01に、電極未装着・1試行の実機確認で連続受信・合図・試行切り出しに成功。** 装着後の波形品質・物理同期と100試行の正式収録は未実施。下の「実機での初回確認」の2から進める。

## 準備

- OpenSignalsの設定は `LSL_START.md` と同じ（A1〜A4のみON、全てRAW、1000 Hz、Lab Streaming Layer ON、記録開始）。
- 電極の配置を決め、写真を撮る。`--placement` に配置ID、`--placement-notes`・`--photo`・`--reference-position` に内容を渡す。
- 本番前に `.venv/bin/python src/record_lsl.py --device-id "機器ID" --probe-seconds 10` で受信を確認する。

## 実行

```sh
.venv/bin/python src/record_formal_lsl.py --device-id "機器ID" --subject SELF01 --session S01 --placement P01 --condition A \
  --placement-notes "右頬/左頬/あご下/-、基準は肘" --photo 写真の場所
```

表示されたURLを**1つのタブだけ**で開く。開始を押すと、4ブロック×各母音5回（計100試行）をREADY 1秒・SPEAK 2秒・REST 2秒で進める。
順序はseed 42で固定（`config/hiragana_protocol.json`）。ブロックの終わりで自動的に止まり、「休憩」と表示される。続けるときに開始を押す。
画面を隠す・タブを切り替える・1秒以上画面と通信が途切れると、その試行は破棄して最初からやり直す。

- B（同日・貼り直し）、C（別日）は `--condition B|C --reattached` と新しい `--placement` を付ける。
- 実行中にOpenSignalsの記録を止めない。終わったら手動で止める。

## 保存（`data/my_hiragana/raw/musclebit/<ID>/`）

- `signals.csv.gz`：全受信データ（待機・休憩・一時停止中も含む）。
- `<ID>_<block>_<trial>_attemptNN.csv.gz`：完了した試行のREADY/SPEAK/REST。`eval_my_hiragana.py` が読む形式。
- `metadata.json`：条件、配置、合図イベント、試行状態、受信統計、切り出し結果。
- `stream.xml`、`ui.json`。

各フェーズは、画面ACK時刻から始まる `フェーズ秒数×1000` 個の連続サンプルとして切り出す。次の合図のACKを超える場合は切り出しを拒否する。
`--latency-offset 秒` は切り出し開始をずらす値（既定0、未検証）。後から変えて切り出し直せる。

```sh
.venv/bin/python src/record_formal_lsl.py --resegment <ID> --latency-offset 0.05
```

`evaluation_ready` は、**全100試行が完了し、切り出しが成功し、エラーがない場合だけ** true。途中終了・エラー・切り出し失敗では false で、評価プログラムが拒否する。

## 信号品質の確認（保存済みデータを後から）

```sh
.venv/bin/python src/check_lsl_quality.py data/lsl_pilot/<ID> --start 10 --end 20
```

チャンネルごとのRMS・最大最小・ADC境界到達の割合・警告を出す。

## 評価の窓（特徴量に使う区間）

既定は各フェーズの全区間（SPEAK・RESTとも2秒）で、従来と同じ。発話の反応遅れを避けたいときは窓を指定する。

```sh
.venv/bin/python src/eval_my_hiragana.py --input <ID> --speak-window 0.5 2.0
```

秒数はフェーズ開始からの値。使った窓はレポートと `metrics.json` に記録される。
**窓はテストブロックの結果を見る前に決める。** 窓を変えながらテストの成績を比べて選ぶと、テストデータに合わせたことになり、評価が楽観的になる。
決めるときは、正式収録の前に別に録る予備データ（評価に使わない）か、訓練ブロックだけの結果を使い、決めた値は記録として残す。

## 実機での初回確認

1. 電極を貼らずに1試行ぶんだけ流し、切り出しが成功するか確認する。**2026-11-01完了**：`--check-only --timestamp-mode linear`で「え」の1試行を切り出し、元波形との一致を確認。
2. 電極を貼り、頬を大きく動かす合図の前後で波形が変わる時刻とACK時刻を見比べ、`--latency-offset` の目安を決める。
3. 目安が決まったら配置を固定してAの正式収録に進む。

電極未装着の1試行確認には以下を使う。`--check-only`は自動的に1試行で終了し、既定保存先を`data/lsl_formal_check/`に変更する。成功しても`evaluation_ready=false`のまま保存し、再切り出し時にも評価対象へ昇格しない。

```sh
.venv/bin/python src/record_formal_lsl.py --device-id "機器ID" --check-only --timestamp-mode linear --session CHECK01 --placement UNATTACHED
```

## 2026-11-01：OpenSignalsの時刻のばらつきへの対応

電極未装着の予備収録で、Pythonに保存された89,056サンプルがOpenSignalsのTXT内の連続区間と完全一致した。一方、LSLのサンプル時刻は送信時のまとまりの影響で不等間隔で、時計補正値の更新時には補正後時刻が2か所で数マイクロ秒逆行した。既存のstrict方式では正式形式への切り出しを拒否する。

`--timestamp-mode linear`を付けると、補正後LSL時刻とサンプル番号に直線を当てはめた**推定時刻**を使って切り出す。波形と元の`signals.csv.gz`は変更しない。元LSL時刻の0.5秒を超える間隔で区間を分け、区間をまたぐ試行や、間隔内で始まる合図は拒否する。2秒未満の区間、推定サンプリング周波数が公称値から1%以上外れる区間も拒否する。処理方法・区間・推定周波数・残差を`metadata.json`の`timestamp_processing`に保存する。

```sh
.venv/bin/python src/record_formal_lsl.py --device-id "機器ID" --timestamp-mode linear --subject SELF01 --session S01 --placement P01 --condition A
```

既存runの明示的な再切り出し：

```sh
.venv/bin/python src/record_formal_lsl.py --resegment <RUN_DIR> --timestamp-mode linear
```

指定しない新規収録は従来のstrict方式。再切り出しでは保存済み方式を維持する。linear方式は[LSL公式のオフライン時刻平滑化の考え方](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)に基づくが、実際のセンサ取得時刻・Bluetoothの遅延・物理的な画面表示時刻の正確さを証明しない。`evaluation_ready`もファイル構成と完了状態の確認であり、物理同期の検証済みという意味ではない。今回の電極未装着パイロットは方式にかかわらず分類評価から除外する。

## 限界

- 画面ACKは画面の物理的な表示開始ではない。センサからOpenSignalsまでのBluetooth遅延も未測定。
- 発話の反応遅れがあるため、SPEAK 2秒の前半は発話前の可能性がある。評価特徴量の窓は今後の検討事項。
- 連番は16で循環するため、16の倍数の欠落は検出できない。
