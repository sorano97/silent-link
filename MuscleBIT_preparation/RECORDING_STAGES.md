# 段階別の収録プロトコル(段階1〜3)

語彙の根拠は `../SilentLink_収録語彙案_20261105.md`。語彙セットは `config/vocab.json`(既存セットは変更せず、変えるなら別名で追加)。
`record_lsl.py` の `--vocab` で選ぶ。未指定は従来どおり `vowels`(あいうえお、SPEAK 2秒)。

| 段階 | --vocab | クラス | 1セット | 推奨セット数 | SPEAK | 1runの試行数・目安時間 |
|---|---|---|---|---|---|---|
| 1 | vowels | あいうえお | 5試行 | 10(パイロット)/ 正式は別経路 | 2秒 | 50試行・約4分 |
| 2 | cv_mks | ま行・か行・さ行の15音 | 15試行 | 10 | 2秒 | 150試行・約13分 |
| 3 | words10 | 10語 | 10試行 | 10 を2run | 3秒 | 100試行・約10分 ×2run |

- 1試行 = READY 1秒 + SPEAK + REST 2秒。RESTクラスは各セット先頭の試行のREST相として1例ずつ取れる(セット数=REST例数)。
- 段階3は疲労を避けるため10セットずつ2runに分け、**seedを変える**。2runは別runとして扱い、結合は評価設計で決める。
- 無発声で有声・無声は区別できない。段階2・3の評価では混同の出方を見るだけで、有声/無声ペアを別クラスとして期待しない。

## 収録前に固定する値(結果を見る前に決めた。後から変えない)
| 段階 | seed |
|---|---|
| 1 | 20261106 |
| 2 | 20261107 |
| 3 run1 / run2 | 20261108 / 20261109 |

## 収録コマンド(MuscleBIT_preparation で実行)
```sh
.venv/bin/python -B src/record_lsl.py --device-id "機器ID" --probe-seconds 10
```
```sh
.venv/bin/python -B src/record_lsl.py --device-id "機器ID" --persistent-ui --vocab vowels --repetitions 10 --order randomized --seed 20261106
```
```sh
.venv/bin/python -B src/record_lsl.py --device-id "機器ID" --persistent-ui --vocab cv_mks --repetitions 10 --order randomized --seed 20261107
```
```sh
.venv/bin/python -B src/record_lsl.py --device-id "機器ID" --persistent-ui --vocab words10 --repetitions 10 --order randomized --seed 20261108
```
```sh
.venv/bin/python -B src/record_lsl.py --device-id "機器ID" --persistent-ui --vocab words10 --repetitions 10 --order randomized --seed 20261109
```
- `--order randomized` を省略しない(省略すると固定順)。
- metadata.json の `protocol` に `vocab`・`targets`・`speak` が保存される。`plan` と `random_seed` も保存。
- 共通手順(OpenSignalsの設定、配置記録、中断時の扱い、終了確認)は `../SilentLink_引き継ぎ資料_20261105.md` の「次回の収録手順」と同じ。

## 各runの前に記録するもの
- A1〜A4・基準電極の位置・向き・間隔・配置ID・写真、貼り直しの有無。
- 同じ日・同じ装着で段階1→2→3を続けるか、別日にするか(条件A/B/Cのどれか)。
- 段階をまたいで電極を貼り直したら、別条件として記録する。

## 解析側の対応状況
- `analyze_pilot.py`(LDA基準)は、metadata.json の `protocol.targets` と `protocol.speak` を読み、段階1〜3のrunを解析できる。5母音では従来のキー(`five_vowels`・`vowels_and_rest`)と結果が変わらない。それ以外の語彙では `targets_only`・`targets_and_rest` に保存する。旧run(protocolに語彙なし)は5母音・SPEAK 2秒として扱う。
- 提示にない target を含むrunは、読み込みを拒否する。
- `prepare_model_benchmark.py`(225構成の比較)は、5母音・SPEAK 2秒のrun専用のまま。他の語彙のrunを渡すと、理由を示して停止する。比較を段階2・3へ広げるには、registryの入力形状と6クラス前提の拡張が別途必要。
- 段階3のSPEAKは3秒で、REST(2秒)と窓長が異なる。比較の拡張時に、窓長の扱い(3秒を使う/2秒に切る)を結果を見る前に決める。
- 新データのモデル比較は `BENCHMARK_NEW_DATA.md` に従い、候補とseedを結果を見る前に固定する。
- 無発声の自然な発話開始(合図に合わせない)は今回のプロトコルに含めない。

## 動作確認(装着不要)
`tests/test_offline_pilot.py` に語彙セットのテストを追加(既定の5母音の計画が従来と同一であること、段階2・3のセットが均衡し再現できること、未知の語彙名を拒否すること)。全43件成功。実機での収録は未実施。
