import argparse
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


parser = argparse.ArgumentParser(description='電極ペアの原寸シートをPDFに出力する')
parser.add_argument('output', type=Path, help='出力するPDFファイル')
parser.add_argument('--fonts', type=Path, default=Path('/System/Library/Fonts/Supplemental'),
                    help='Arial Unicode、Arial、Arial BoldのTTFがあるフォルダ')
args = parser.parse_args()
args.output.parent.mkdir(parents=True, exist_ok=True)

JP = 'ArialUnicode'
fonts = args.fonts
pdfmetrics.registerFont(TTFont(JP, str(fonts / 'Arial Unicode.ttf')))
pdfmetrics.registerFont(TTFont('SheetRegular', str(fonts / 'Arial.ttf')))
pdfmetrics.registerFont(TTFont('SheetBold', str(fonts / 'Arial Bold.ttf')))

page = canvas.Canvas(str(args.output), pagesize=A4, pageCompression=1)
page.setTitle('Silent Link 電極ペア原寸シート')
page.setAuthor('Silent Link')
page.setViewerPreference('PrintScaling', 'None')

ink = colors.HexColor('#142438')
secondary = colors.HexColor('#47617A')
outline = colors.HexColor('#8FA1AE')
pad = colors.HexColor('#E9EEF3')
height = A4[1]


def y(top):
    return height - top * mm


def label(value, x, top, size=9, color=ink, font=JP, center=False):
    page.setFont({'Helvetica': 'SheetRegular', 'Helvetica-Bold': 'SheetBold'}.get(font, font), size)
    page.setFillColor(color)
    draw = page.drawCentredString if center else page.drawString
    draw(x * mm, y(top), value)


def line(x1, top1, x2, top2, color=outline, width=0.5):
    page.setStrokeColor(color)
    page.setLineWidth(width)
    page.line(x1 * mm, y(top1), x2 * mm, y(top2))


def box(x, top, width, depth, stroke=outline, fill=None, dashed=False):
    page.setStrokeColor(stroke)
    page.setLineWidth(0.55)
    if fill:
        page.setFillColor(fill)
    if dashed:
        page.setDash(2, 2)
    page.rect(x * mm, y(top + depth), width * mm, depth * mm, fill=bool(fill))
    page.setDash()


def cross(x, top):
    line(x - 1.1, top, x + 1.1, top, ink)
    line(x, top - 1.1, x, top + 1.1, ink)


def template(x, top, pitch, channel):
    box(x, top, 55, 32, dashed=True)
    label(channel, x + 2, top + 4.2, 7, secondary, 'Helvetica-Bold')
    left, right = x + (55 - pitch) / 2, x + (55 + pitch) / 2
    for center in (left, right):
        box(center - 7.5, top + 4, 15, 20, ink, pad)
        cross(center, top + 14)
        line(center, top + 24, center, top + 27)
    line(left, top + 27, right, top + 27, secondary)
    label(f'{pitch} mm', x + 27.5, top + 30.1, 7.2, ink, 'Helvetica', center=True)


def group(pitch, top):
    label(f'{pitch} mm', 15, top, 14, ink, 'Helvetica-Bold')
    label('中心間隔  /  20 × 15 mm 電極  /  6ペア', 39, top, 9, secondary)
    for index in range(6):
        column, row = index % 3, index // 3
        template(15 + column * 62.5, top + 5 + row * 35, pitch, f'A{index + 1}')


label('SILENT LINK     /     HARDWARE REV A', 15, 17, 9, secondary, 'Helvetica-Bold')
label('電極ペア原寸シート', 15, 31, 25)
line(15, 36, 195, 36, ink, 0.7)
label('A4・100%で印刷し、右下の50 mmを定規で確認してください。', 15, 45, 10)
label('点線で切り取り、口元での重なり、ペアの向き、配線の出る方向を確認します。', 15, 51, 9)
label('薄いグレーは電極の外形、十字は中心です。寸法の比較に使う紙の見本です。', 15, 57, 8.5, secondary)

group(16, 68)
group(22, 149)

line(15, 225, 195, 225)
label('PLUX標準品との比較', 15, 233, 10)
label('直径24 mm  /  中心間隔28 mm', 15, 238.5, 8, secondary)
box(15, 242, 60, 30, dashed=True)
for center in (31, 59):
    page.setStrokeColor(ink)
    page.setFillColor(pad)
    page.setLineWidth(0.55)
    page.circle(center * mm, y(257), 12 * mm, fill=1)
    cross(center, 257)

label('基準電極の外形例', 90, 233, 10)
label('20 × 15 mm', 90, 238.5, 8, secondary, 'Helvetica')
box(90, 242, 32, 30, dashed=True)
box(96, 249.5, 20, 15, ink, pad)
cross(106, 257)

label('印刷倍率の確認', 145, 233, 10)
label('50 mm', 170, 248.8, 10, ink, 'Helvetica-Bold', center=True)
line(145, 256, 195, 256, ink, 0.8)
for tick in range(6):
    depth = 2.5 if tick in (0, 5) else 1.2
    line(145 + 10 * tick, 256 - depth, 145 + 10 * tick, 256 + depth, ink, 0.7)

line(15, 282, 195, 282)
label('6ch試作用  /  配置と中心間隔は実測で決める', 15, 289, 8, secondary)
label('01 / 01', 182, 289, 8, secondary, 'Helvetica')
page.showPage()
page.save()
