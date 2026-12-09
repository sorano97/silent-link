# 新しいデータでモデル比較を回す手順

入力run・出力先・seedを引数/環境変数で渡せる。**未指定なら従来(2026-11-05)の既定値**で、既存結果と同じ動作。

| 項目 | 指定方法 | 既定 |
|---|---|---|
| 主比較run | `prepare_model_benchmark.py --main <runフォルダ>` | data/lsl_pilot/20261102_013031_0a582136 |
| 補助run | `--early <runフォルダ>` | data/lsl_pilot/20261102_010921_862912af |
| LDA基準の期待結果 | `--expected-baseline <results.json>` | なし(旧データの再現確認時のみ指定) |
| 出力先(dataset・runs・feature_cache・scratch) | 環境変数 `SL_BENCH_OUT` | reports/model_benchmark_20261105 |
| seed | 環境変数 `SL_BENCH_SEED` | 20261105 |

## 手順
```sh
export SL_BENCH_OUT="$PWD/reports/model_benchmark_<新しい名前>"   # 未使用の名前
export SL_BENCH_SEED=<結果を見る前に決めた値>
.venv/bin/python -B src/prepare_model_benchmark.py --output "$SL_BENCH_OUT" --main data/lsl_pilot/<新run> --early data/lsl_pilot/<補助run>
.benchmark-venv/bin/python src/run_model_benchmark.py --ids SL001 SL032
.venv/bin/python src/summarize_model_benchmark.py
```
- prepareは出力先が既存だと拒否する。旧特徴キャッシュは出力先ごとに分かれるので、旧キャッシュは新runに使われない。
- runnerはdataset.npzが無い出力先では起動しない。
- `SL_BENCH_OUT` は子プロセス(worker)にも継承される。

## まだ固定されている点
- ラベルは5母音+REST(`あいうえお`)。段階2・3(子音+母音、単語)は `prepare_model_benchmark.py` のラベル定義と `examples()` の拡張が別途必要。
- 「早い時点の補助run」「ラウンド単位の分割」の前提も5母音パイロットの形式のまま。
- summarizeのレポート文面に「基準seedは20261105」の記述が固定文として残っている。
- 新データで summarize を実行すると `code_snapshot` が再生成される。旧出力先(model_benchmark_20261105)では実行しない。
