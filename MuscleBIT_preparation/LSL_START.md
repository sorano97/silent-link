# OpenSignals経由の収録確認（2026-10-05）

## 2026-11-02：次回はランダム順を明示する

```sh
.venv/bin/python -B src/record_lsl.py --device-id "機器ID" --repetitions 10 --persistent-ui --order randomized --seed 20261102
```

各セット内で5母音を1回ずつシャッフルします。各母音10回・全50試行、時間・停止・再試行の仕様は下と同じです。metadataには計画全体・seed・各セットのREST評価候補を保存します。省略時の既定は固定順です。

センサなしの練習と再現解析は[当日手順書](guides/MuscleBIT_初回実測手順.md)を参照してください。

## 2026-11-02：連続反復の予備収録

```sh
.venv/bin/python -B src/record_lsl.py --device-id "機器ID" --repetitions 10 --persistent-ui
```

「あ→い→う→え→お」を1セットとして、10セット・各母音10回・計50試行を休憩なしで続ける。READY 1秒／SPEAK 2秒／REST 2秒なので合図だけで250秒、表示通信を含め約4分半。開始は最初の1回だけ。途中で一時停止したら、その母音だけ初めからやり直し、完了済み試行は重複させない。各attemptに`round_index`と`trial_index`を保存し、画面にセット番号と完了数を表示する。

これは配置比較・再現性の確認用で、`evaluation_ready=false`を維持する。OpenSignalsは最後まで記録したままにし、ブラウザで終了表示を確認してからOpenSignalsを停止・保存する。終了表示後は画面の自動通信を止め、終了表示が接続エラーで上書きされないようにする。途中の配信切断は従来どおりエラーとして保存し、復旧後に同じrunを自動再開しない。

`--persistent-ui`では画面とセンサ受信の寿命を分離する。配信がない間も同じURLで「接続待ち」と表示し、開始ボタンを無効化する。受信を確認すると開始ボタンが有効になる。配信切断時は元runをエラーとして閉じ、新しいrunで受信を待つ。再接続後の合図は、ユーザーが開始を押すまで進めない。接続が変わると表示ACKのIDも切り替え、前の接続のACKを新しい試行へ流用しない。完了後もページを保持し、保存処理が終わってから終了表示にする。

現在は接続と画面の合図を確認するパイロットです。分類用の正式収録はまだ行いません。

## 準備

- センサ本体は電池駆動。充電USBは外す。
- OpenSignalsで使用する機器を選び、以下のコマンドの「機器ID」をその識別子に置き換える。
- A1〜A4だけをON、全てRAW、1000 Hz。A5/A6は画面上OFF。
- INTEGRATION → Lab Streaming LayerをON。
- OpenSignalsの赤い記録ボタンを押す。PythonからBluetoothへ直接接続しない。
- この接続・画面テストでは電極を肌に貼る必要はない。

## 実行（プロジェクトフォルダで）

依存関係は `.venv/bin/python -m pip install pylsl==1.18.5` で追加する。

受信だけの確認：

```sh
.venv/bin/python src/record_lsl.py --device-id "機器ID" --probe-seconds 10
```

画面の合図の確認：

```sh
.venv/bin/python src/record_lsl.py --device-id "機器ID"
```

表示された `http://127.0.0.1:8765/?token=...` をこのMacのブラウザで開き、開始を押す。
あいうえおの順に、READY 1秒・SPEAK 2秒・REST 2秒。表示確認などの時間が加わるため合計は約25秒より長い。
画面を隠す・1秒以上画面から通信が届かない場合は中断する。一時停止した母音は初めからやり直す。
ブラウザは1枚だけ開く。再読み込みで所有者が変わった場合はプログラムを再起動する。
完了後はPython側の受信が止まる。OpenSignalsの記録は手動で停止する。

## 保存

`data/lsl_pilot/<実行日時_ID>/` に保存する。正式収録の `data/my_hiragana/` と分離。

- `signals.csv.gz`：全受信データ。開始待ち、一時停止中、合図の切り替え中も保存する。
- `metadata.json`：機器、チャンネル、ステータス、合図のpublish/ack時刻、試行状態、時計補正履歴、受信統計。
- `stream.xml`：配信元のLSLメタデータ。
- `ui.json`：その実行中だけ使えるローカル画面URL。

A1〜A4は `RAW0`〜`RAW3`、先頭列は `nSeq`。5列・1000 Hz・RAWラベル以外は拒否。
LSLの未補正時刻、時計補正値、補正後時刻、チャンク受信時刻を別々に記録する。
合図は画面側で2回のrequestAnimationFrame後に返すACKを保存する。publish〜ACKが250 msを超える場合はエラーにする。
`evaluation_ready: false` のまま保存し、分類評価プログラムも受け付けない。

## 分かっている限界と次の確認

- LSLの時計補正は、センサからOpenSignalsに届くまでのBluetooth遅延を測定するものではない。
- ACK時刻は画面の物理的な表示開始そのものではない。正確な発話ラベルへの変換は未検証。
- 連番は16で循環するため、16の倍数の欠落は連番だけでは分からない。
- 受信が2秒止まった場合、連番・時刻の不連続、不正値が出た場合はエラーとして停止。接続が復帰しても自動的に同じ実験を継続しない。
- 未装着電極の波形を筋電の良否や分類性能の判断に使わない。
- プロセス強制終了・停電ではgzip末尾が未確定になり得る。通常停止と検出した通信エラーではクローズし、完了扱いにしない。

次は実機でパイロットを1周し、表示イベント・受信時刻・波形を照合する。その後、配置を記録したラベル付きの正式収録に進む。

参考：
- https://support.pluxbiosignals.com/knowledge-base/how-do-i-use-the-opensignals-lab-streaming-layer-lsl-feature/
- https://labstreaminglayer.readthedocs.io/info/time_synchronization.html
