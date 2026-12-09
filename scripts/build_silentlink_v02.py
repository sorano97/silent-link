from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_BREAK
from docx.shared import Inches, Pt



def set_font(run, size: float | None = None, bold: bool | None = None):
    run.font.name = "Arial"
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_status_para(doc: Document, status: str, text: str):
    p = doc.add_paragraph()
    r = p.add_run(status)
    set_font(r, 9, True)
    r = p.add_run(" " + text)
    set_font(r, 10.5)
    p.paragraph_format.space_after = Pt(4)


def add_bullets(doc: Document, items: list[str]):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(item)
        set_font(r, 10.5)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float]):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].width = Inches(widths[i])
        hdr[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = hdr[i].paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        set_font(r, 9, True)

    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].width = Inches(widths[i])
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cells[i].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(text)
            set_font(r, 8.5)
    doc.add_paragraph()
    return table


def append_research_addendum(doc: Document):
    doc.add_page_break()

    p = doc.add_paragraph()
    r = p.add_run("21. 先行研究リサーチ追補（v0.2案）")
    set_font(r, 18, True)
    p.paragraph_format.space_after = Pt(8)

    add_status_para(
        doc,
        "追補",
        "本章は、仕様書 v0.1 と SilentLink_starter の実装方針を前提に、silent speech / silent speech interface のうち、特に4〜8ch sEMG・限定コマンド・再装着ロバスト性に関係する論文を整理したもの。",
    )
    add_status_para(
        doc,
        "確定",
        "SilentLink v0.2の調査焦点は、自由文章認識ではなく、首・顎周辺の非侵襲sEMGによる限定コマンド分類、inter-session低下、false activation、短時間キャリブレーションである。",
    )

    doc.add_heading("21.1 リサーチ上の位置づけ", level=2)
    add_bullets(
        doc,
        [
            "SSI全体では、sEMG、超音波舌画像、口唇画像、NAM、EPG、EEG/ECoG/皮質内電極など複数系統がある。",
            "SilentLinkの1月末プロトタイプでは、市販・非侵襲・PC推論・限定コマンドという制約から、sEMGを主方式として扱う。",
            "脳信号系は近年大きく進展しているが、医療・侵襲・臨床研究領域であり、本プロトタイプの直接比較対象ではなく将来調査に留める。",
            "超音波・EPGは情報量が多いが、携帯性・装着性・口腔内デバイスの負担が大きいため、現段階では参考技術とする。",
        ],
    )

    doc.add_heading("21.2 主要参照論文", level=2)
    add_table(
        doc,
        ["優先度", "文献", "SilentLinkへの示唆"],
        [
            ["A", "Denby et al. 2010, Silent speech interfaces", "SSI全体の古典レビュー。sEMG方式を他方式と比較する基礎資料。"],
            ["A", "Wand & Schultz 2014, Session-independent EMG-based speech recognition", "電極再装着・セッション差を実用上の主要課題として扱う。inter-session評価設計の根拠。"],
            ["A", "Zhang et al. 2026, Silent speech interface based on surface electromyography: a review", "sEMG SSIの取得、前処理、特徴量、モデル、課題を整理。v0.2の中心レビュー。"],
            ["A", "Tang et al. 2025, Silent speech recognition via multichannel sEMG in wearable form factors", "4ch・ウェアラブル・限定コマンド・channel attentionの参考。初期実験条件に近い。"],
            ["A", "Liu et al. 2020, Tattoo-like epidermal sEMG patch", "3chパッチで方向・停止系コマンドを分類。低ch限定コマンド路線の根拠。"],
            ["B", "Wu et al. 2022, PICNN with MFSC features for sEMG silent speech", "6ch・周波数特徴・ch別CNN。時間波形CNNだけでなく周波数特徴を比較候補に入れる根拠。"],
            ["B", "CSL-EMG_Array Corpus 2020", "8人12セッション・約9.7時間の公開EMGコーパス。データ設計と評価分割の参考。"],
            ["B", "EMG-UKA Corpus 2014", "複数話者・複数セッションの古典コーパス。silent/audible/whisperの比較に有用。"],
            ["C", "Gaddy & Klein 2020/2021, Digital voicing of silent speech", "自由文・音声復元方向の到達点。v0.1範囲外だが将来拡張の参考。"],
            ["C", "Nature Sensors 2026, Sensing technologies for silent speech recognition", "off-body/on-body/in-bodyを比較。on-body sEMGの実用バランスを確認する資料。"],
        ],
        [0.6, 2.3, 3.3],
    )

    doc.add_heading("21.3 SilentLink仕様への直接反映", level=2)
    add_table(
        doc,
        ["項目", "v0.2 推奨案", "根拠"],
        [
            ["センサ", "非侵襲sEMG 4chから開始。可能なら8ch比較も実施。", "低ch研究でも限定コマンド分類は成立例があるが、ch数増加だけでは別日低下は解決しない可能性。"],
            ["サンプリング", "機器が許せば1kHzを第一候補。最低値は実測スペクトル確認後に確定。", "sEMG研究では1kHz級の取得例が多く、20〜450Hz帯域の観察余地を残せる。"],
            ["前処理", "初期候補はbandpass 20〜450Hz、notch 50/60Hz、ch単位標準化。", "筋電の一般的処理と先行sEMG SSI研究の条件に合わせる。過処理は避ける。"],
            ["窓長", "0.5 / 1.0 / 1.5 / 3.0秒を比較し、精度・遅延・誤発火で決定。", "スターターは1.0秒。実機では発話継続時間とリアルタイム性のトレードオフがある。"],
            ["モデル", "M0 Baseline CNN、M1 multi-session、M2 Channel Dropout、M3 spatial relative + SE/channel attention、M4 combined。", "再装着差には絶対振幅より相対特徴・ch重み付け・少量適応が効く可能性。"],
            ["キャリブレーション", "1/2/5/10 samples per classで精度回復を測る。", "完全ゼロキャリブレーションを目標にせず、短時間較正を現実的な代替策として扱う。"],
            ["誤作動評価", "REST、嚥下、会話、首振り、表情、噛み締めをnegativeとして収録。", "実用入力では認識率だけでなくfalse activationが重要。"],
        ],
        [1.0, 2.35, 2.85],
    )

    doc.add_heading("22. センサ選定基準（v0.2案）", level=1)
    add_status_para(
        doc,
        "暫定",
        "購入候補は、性能より先に安全性・同時ch数・CSV/SDK出力・再現可能な固定方法で絞る。",
    )
    add_table(
        doc,
        ["評価軸", "必須/推奨", "確認内容"],
        [
            ["安全性", "必須", "人体計測用としてメーカー推奨条件が明記されていること。自作アンプは初期検証で使わない。"],
            ["同時ch数", "必須", "初期4chを同期取得できること。将来8ch比較が可能なら加点。"],
            ["サンプリング", "推奨", "1kHz程度が望ましい。最低でも発話筋活動の時間変化を観察できること。"],
            ["データ出力", "必須", "時刻、ch1〜chN、ラベルをCSVまたはPythonから保存できること。"],
            ["装着再現性", "必須", "電極位置を写真・マーキング・テンプレートで記録できる固定方法を用意できること。"],
            ["ノイズ耐性", "推奨", "電源ノイズ、ケーブル揺れ、接触不良の確認ができること。"],
            ["予算/入手性", "必須", "P1〜P3予算内で予備電極・ケーブルを含めて購入可能なこと。"],
        ],
        [1.2, 1.0, 4.0],
    )

    doc.add_heading("23. 初期実機実験条件（v0.2案）", level=1)
    add_bullets(
        doc,
        [
            "G0: 1chで噛み締め、顎を動かす、無声START相当の動作を取得し、波形・スペクトル・欠損を確認する。",
            "G1: 4chでSTART/STOP/LEFT/RIGHT/RESTを各20回、同一装着で取得する。",
            "G2: Baseline CNNでchance 20%を明確に上回るか確認する。80%は暫定目標であり、実測難易度で更新する。",
            "G3: 連続推論ではconfidence閾値と2窓連続一致を比較し、REST/日常動作でfalse activationを測る。",
            "G4: 同日再装着と別日でAccuracy Dropを測り、Baselineからの低下幅を主要指標にする。",
            "G5: Channel Dropout、spatial relative feature、SE/channel attention、少量キャリブレーションを一要素ずつ比較する。",
        ],
    )

    doc.add_heading("24. 参考URL", level=1)
    add_bullets(
        doc,
        [
            "Denby et al. 2010: https://hull-repository.worktribe.com/output/460614",
            "Wand & Schultz 2014: https://www.isca-archive.org/interspeech_2014/wand14_interspeech.html",
            "Zhang et al. 2026: https://www.sciencedirect.com/science/article/abs/pii/S0208521626000355",
            "Tang et al. 2025: https://www.alphaxiv.org/abs/2504.13921",
            "Liu et al. 2020: https://pmc.ncbi.nlm.nih.gov/articles/PMC8433406/",
            "Wu et al. 2022: https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2022.971446/full",
            "CSL-EMG_Array Corpus: https://www.uni-bremen.de/en/csl/research/silent-speech-communication/csl-emg-array-corpus",
            "Gaddy & Klein 2020: https://aclanthology.org/2020.emnlp-main.445/",
            "Gaddy & Klein 2021: https://aclanthology.org/2021.acl-short.23/",
            "Nature Sensors 2026 review: https://www.nature.com/articles/s44460-025-00010-2",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description="技術仕様書 v0.1 に v0.2 の追補を加える")
    parser.add_argument("source", type=Path, help="元の Word ファイル")
    parser.add_argument("output", type=Path, help="追補を保存する Word ファイル")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("元のファイルとは別の出力先を指定してください")
    doc = Document(args.source)

    for p in doc.paragraphs:
        if "Version 0.1 / 2026-08-29" in p.text:
            for run in p.runs:
                if "Version 0.1 / 2026-08-29" in run.text:
                    run.text = run.text.replace(
                        "Version 0.1 / 2026-08-29",
                        "Version 0.2 追補案 / 2026-09-01",
                    )

    append_research_addendum(doc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
