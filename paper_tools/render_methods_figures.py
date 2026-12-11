"""Publication figures: original vector schematics from the retained protocol.

Run with --out DIRECTORY; no model predictions or empirical traces are fabricated.
"""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 10,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
INK = '#1c3445'
BLUE = '#24688b'
TEAL = '#247b72'
GOLD = '#9c682c'
PALE_BLUE = '#edf4f8'
PALE_TEAL = '#eef6f3'
PALE_GOLD = '#fcf6ec'
GRAY = '#f3f5f6'


def canvas(height):
    fig = plt.figure(figsize=(7.5, height), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 7.5), ylim=(0, height))
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, heading, text='', color=BLUE, fill=PALE_BLUE, fs=9.8):
    patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.015,rounding_size=0.07',
                          linewidth=1.0, edgecolor=color, facecolor=fill)
    ax.add_patch(patch)
    if text:
        ax.text(x+w/2, y+h-0.18, heading, ha='center', va='center', fontsize=fs+0.2,
                weight='bold', color=INK)
        ax.text(x+w/2, y+(h-0.29)/2, text, ha='center', va='center', fontsize=fs,
                linespacing=1.25, color=INK)
    else:
        ax.text(x+w/2, y+h/2, heading, ha='center', va='center', fontsize=fs,
                weight='bold', color=INK, linespacing=1.22)
    return patch


def arrow(ax, start, stop, color=INK, dashed=False, curve=0):
    ax.add_patch(FancyArrowPatch(start, stop, arrowstyle='-|>', mutation_scale=11,
                 linewidth=1.15, color=color, linestyle='--' if dashed else '-',
                 connectionstyle=f'arc3,rad={curve}', shrinkA=2, shrinkB=2))


def panel(ax, y, letter, title):
    ax.text(0.15, y, letter, va='center', weight='bold', fontsize=12, color=INK)
    ax.text(0.42, y, title, va='center', weight='bold', fontsize=11, color=INK)


def workflow():
    fig, ax = canvas(6.5)
    panel(ax, 6.29, 'A', 'Synchronized observation and reference preparation')
    box(ax, .25, 5.28, 3.3, .77, 'One hip accelerometer', 'XYZ at 100 Hz; 55 children initially', fs=10)
    box(ax, 3.95, 5.28, 3.3, .77, 'Video reference', '23 activity annotations mapped to 4 groups', color=TEAL, fill=PALE_TEAL, fs=9.5)
    arrow(ax, (1.90, 5.28), (1.90, 4.96))
    arrow(ax, (5.60, 5.28), (5.60, 4.96), color=TEAL)
    box(ax, .25, 4.33, 7.0, .62, 'Align signal and labels; retain 48 of 55 recordings',
        '7 excluded for synchronization problems; resample to 50 Hz.\nVideo supplies targets only; preserve annotation gaps and mixed activities.', fs=9.8)
    panel(ax, 4.04, 'B', 'Participant-excluded fitting and held-out prediction')
    ax.add_patch(FancyBboxPatch((.25, 1.82), 7.0, 1.98, boxstyle='round,pad=.02,rounding_size=.07',
                  linewidth=1.05, edgecolor=BLUE, facecolor='white'))
    ax.text(3.75, 3.61, '48 outer iterations: one complete child held out each time',
            ha='center', va='center', fontsize=10, weight='bold', color=INK)
    box(ax, .48, 2.77, 4.25, .56, '47 development children', 'Participant-disjoint selection', fs=9.5)
    box(ax, 5.13, 2.77, 1.9, .56, '1 test child', 'Withheld from fitting', fs=9.2)
    box(ax, .48, 1.99, 4.25, .52, 'Restart and refit on all 47', '8 locally fitted configurations', fs=9.5)
    box(ax, 5.13, 1.99, 1.9, .52, 'Predict test child', fs=9.5)
    arrow(ax, (2.605, 2.77), (2.605, 2.51))
    arrow(ax, (6.08, 2.77), (6.08, 2.51))
    arrow(ax, (4.73, 2.25), (5.13, 2.25))
    arrow(ax, (3.75, 4.33), (3.75, 3.80))
    arrow(ax, (6.08, 1.99), (6.08, 1.19))
    panel(ax, 1.57, 'C', 'Common-support comparison and error analysis')
    box(ax, .25, .27, 7.0, .91, 'All 8 configurations: 110,582 identical center timestamps, 0.5 s apart',
        'Duration agreement  |  Recognition  |  Temporal segmentation\nGroup confusions  |  Fine activities  |  Participant and signal variation',
        color=TEAL, fill=PALE_TEAL, fs=10)
    return fig


def architecture():
    fig, ax = canvas(6.15)
    panel(ax, 5.95, 'A', 'HARNet5: local representation and two-step training')
    ax.text(.27, 5.59, 'Step 1: fine-tune the pretrained encoder with a new four-class head on development children.',
            fontsize=9.8, color=INK)
    box(ax, .25, 4.47, 1.36, .79, 'Acceleration', '3 axes x 250 samples\n5 s at 50 Hz', fs=9.3)
    box(ax, 1.99, 4.39, 2.90, .95, 'HARNet5 residual encoder',
        'Channels: 64, 128, 256, 256, 512\nAdaptive average pooling', fs=9.7)
    box(ax, 5.27, 4.47, 1.98, .79, 'Pooled representation', '512 features per window', fs=9.4)
    arrow(ax, (1.61, 4.86), (1.99, 4.86))
    arrow(ax, (4.89, 4.86), (5.27, 4.86))
    # Fine-tuning head is separate from the temporal input pathway.
    box(ax, 2.45, 3.38, 2.75, .59, 'Standalone four-class head', '512 -> 512 -> 4; used for fine-tuning', fill=GRAY, fs=9.4)
    arrow(ax, (6.26, 4.47), (5.20, 3.68), dashed=True, curve=-.08)
    ax.text(.27, 3.12, 'Step 2: fix the fitted encoder; extract features every 0.5 s; train MS-TCN++ separately.',
            fontsize=9.8, color=INK)
    panel(ax, 2.78, 'B', 'MS-TCN++: prediction generation and probability-only refinement')
    ax.text(.27, 2.47, 'Feature sequence: T x 512   |   64 hidden channels   |   kernel size 3   |   dropout 0.5',
            fontsize=9.6, color=INK)
    box(ax, .25, 1.33, 2.00, .86, 'Prediction generation',
        '512 -> 64 projection\n4 dual-dilated residual layers', fs=9.1)
    for i, x in enumerate([2.70, 4.28, 5.86], start=1):
        box(ax, x, 1.33, 1.39, .86, f'Refinement {i}', '4 -> 64 -> 4\n3 dilated residual layers',
            color=TEAL, fill=PALE_TEAL, fs=8.6)
    for left, right in [(2.25, 2.70), (4.09, 4.28), (5.67, 5.86)]:
        arrow(ax, (left, 1.76), (right, 1.76))
    ax.plot([6.26, 7.36, 7.36, 1.25], [4.47, 4.25, 2.32, 2.32], color=BLUE, linewidth=1.15)
    arrow(ax, (1.25, 2.32), (1.25, 2.19), color=BLUE)
    ax.text(6.35, 4.05, '0.5 s stride', ha='center', fontsize=9.5, color=INK)
    ax.text(.31, 1.07, 'All 4 stages: weighted classification loss + 0.15 x temporal smoothing loss',
            fontsize=9.7, color=INK)
    ax.text(.31, .88, 'Refinement inputs: preceding-stage probabilities (softmax)', fontsize=9.3, color=INK)
    box(ax, .25, .20, 7.00, .60, 'Final-stage argmax -> CARRIED / SED / LPA / MVPA every 0.5 s',
        '91 feature positions; centers span 45 s; raw-input support approximately 50 s (offline)',
        fill=GRAY, color=BLUE, fs=9.7)
    arrow(ax, (6.55, 1.33), (6.55, .80))
    return fig


def save(fig, out, stem):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / (stem+'.pdf'), metadata={'Creator': 'Original scientific schematic; retained model configuration'})
    fig.savefig(out / (stem+'.svg'))
    fig.savefig(out / (stem+'.png'), dpi=180)
    raster = out / (stem+'_400dpi.png')
    fig.savefig(raster, dpi=400)
    with Image.open(raster) as im:
        rgb = im.convert('RGB')
        rgb.save(out / (stem+'.tif'), compression='tiff_lzw', dpi=(400, 400))
        w, h = rgb.size
    raster.unlink()
    plt.close(fig)
    return {'stem': stem, 'width_px': w, 'height_px': h, 'dpi': 400,
            'width_inches': w/400, 'height_inches': h/400, 'rgb': True,
            'compression': 'LZW', 'tif_bytes': (out / (stem+'.tif')).stat().st_size,
            'font': 'Arial', 'minimum_font_points': 8.6,
            'source': 'tools/render_methods_figures.py', 'type': 'original schematic'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = [save(workflow(), args.out, 'Fig1'), save(architecture(), args.out, 'Fig3')]
    (args.out / 'methods_figure_specifications.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(json.dumps(rows, indent=2))
