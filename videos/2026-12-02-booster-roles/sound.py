#!/usr/bin/env python3
"""Original sound for the booster roles video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

94.74 BPM (38 video frames a beat) G#-minor "sunset phonk" (G#m - E - B - F#): a pitched cowbell melody (two
detuned square partials through a band-pass), a distorted 808 that glides between roots, a dark detuned-saw pad,
a clap on 2 and 4, a Memphis-style closed hat with sixteenth and triplet rolls. Shots in beats, as in index.html:
hook 0-6, turn 6-9, command 9-16, result 16-23, fact 23-29, end 29-34 (21.533 s).

- hook: the groove muffled behind a low-pass with no drums, two glassy gem glints for the two boosts, a soft pop per
  chat message, a felt thud and a sagging two-note cowbell on "Same plain name."
- turn: a reverse swell, then nine crystal clinks climbing the G#-minor pentatonic as the gem's facets cut in.
- command: the full groove drops in, key ticks while mira types, a send pop, a reply chime and a warm rising shimmer
  as her name turns sunset.
- result: the shimmer again as the member list name changes, a sparkle as the Sunset role lands on her card.
- fact: a send pop and a low two-note buzz for the refused "Admin" name.
- end: a crystal chord as the logo lands, a cowbell flourish, ending on a rolled G#m(add9) that rings to the end.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 38 / FPS
TOTAL_BEATS = 34
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1202)

music = np.zeros((N, 2))   # the groove (filtered in the hook)
drums = np.zeros((N, 2))   # drums (enter at the command shot)
fx = np.zeros((N, 2))      # sound effects, never filtered


def at(b):
    return b * BEAT


def add(buf, t0, sig, gain=1.0, pan=0.0):
    i = int(round(t0 * SR))
    if i >= N or i + len(sig) <= 0:
        return
    if i < 0:
        sig = sig[-i:]
        i = 0
    sig = sig[: N - i] * gain
    buf[i:i + len(sig), 0] += sig * np.sqrt((1 - pan) / 2) * 1.414
    buf[i:i + len(sig), 1] += sig * np.sqrt((1 + pan) / 2) * 1.414


def lp(x, f, order=2):
    return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, 'high', fs=SR, output='sos'), x)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], 'band', fs=SR, output='sos'), x)


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(dur):
    return np.arange(int(SR * dur)) / SR


def env(n, a=0.003, d=0.2):
    t = np.arange(n) / SR
    return np.minimum(1, t / a) * np.exp(-t / d)


def square(f, t):
    return np.sign(np.sin(2 * np.pi * f * t)) * 0.6 + np.sin(2 * np.pi * f * t) * 0.4


def cowbell(m, dur=0.32, decay=0.12):
    """Pitched cowbell: two square partials a ratio of 1.48 apart, band-passed, fast decay."""
    t = tt(dur)
    f = midi(m)
    s = square(f, t) + square(f * 1.48, t) * 0.8
    s = bp(s, f * 0.8, min(f * 6, 16000), 2)
    e = env(len(t), 0.001, decay) * 0.7 + env(len(t), 0.001, decay * 3) * 0.3
    return s * e


def sub808(m, dur, glide_from=None):
    t = tt(dur)
    f0 = midi(m)
    if glide_from is not None:
        f = midi(glide_from) + (f0 - midi(glide_from)) * np.minimum(1, t / 0.07)
    else:
        f = np.full(len(t), f0)
    f = f * (1 + 0.6 * np.exp(-t / 0.012))     # punchy start
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph)
    s = np.tanh(s * 2.6) / np.tanh(2.6)        # distortion
    e = np.minimum(1, t / 0.004) * np.exp(-t / (dur * 0.9))
    e *= np.minimum(1, (len(t) - np.arange(len(t))) / (SR * 0.03))
    return lp(s * e, 1800)


def pad(notes, dur):
    t = tt(dur)
    s = np.zeros(len(t))
    for m in notes:
        for d in (-0.08, 0.0, 0.07):
            f = midi(m) * 2 ** (d / 12)
            ph = rng.uniform(0, 1)
            s += ((f * t + ph) % 1.0) * 2 - 1
    s = lp(s / (len(notes) * 3), 1400, 2)
    a = np.minimum(1, t / 0.18)
    r = np.minimum(1, (len(t) - np.arange(len(t))) / (SR * 0.25))
    return s * a * r


def kick():
    t = tt(0.45)
    f = 45 + 120 * np.exp(-t / 0.03)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return np.tanh(s * env(len(t), 0.001, 0.16) * 2.0)


def clap():
    t = tt(0.35)
    n = rng.uniform(-1, 1, len(t))
    e = np.zeros(len(t))
    for k, o in enumerate((0.0, 0.009, 0.018)):
        i = int(o * SR)
        e[i:] += np.exp(-(t[: len(t) - i]) / (0.012 if k < 2 else 0.11))
    return bp(n * e, 900, 5000)


def hat(open_=False):
    t = tt(0.25 if open_ else 0.06)
    n = rng.uniform(-1, 1, len(t))
    return hp(n, 7500) * env(len(t), 0.0005, 0.07 if open_ else 0.014)


def tick():
    t = tt(0.03)
    return hp(rng.uniform(-1, 1, len(t)), 3000) * env(len(t), 0.0003, 0.004)


def pop(f=900):
    t = tt(0.09)
    fr = f * (1 + 0.8 * np.exp(-t / 0.01))
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * env(len(t), 0.001, 0.03)


def glint(m, dur=1.2):
    """A glassy bell: inharmonic sine partials."""
    t = tt(dur)
    f = midi(m)
    s = np.zeros(len(t))
    for r, a, d in ((1, 1, 0.6), (2.76, 0.5, 0.25), (5.4, 0.25, 0.12), (8.93, 0.12, 0.06)):
        s += a * np.sin(2 * np.pi * f * r * t) * np.exp(-t / d)
    return s * np.minimum(1, t / 0.001)


def thud():
    t = tt(0.4)
    s = np.sin(2 * np.pi * (70 + 40 * np.exp(-t / 0.02)) * t)
    return lp(s * env(len(t), 0.002, 0.09) + rng.uniform(-1, 1, len(t)) * env(len(t), 0.001, 0.02) * 0.3, 600)


def swell(dur):
    t = tt(dur)
    n = rng.uniform(-1, 1, len(t))
    s = bp(n, 400, 6000) * (t / dur) ** 3
    return s


def shimmer(start_m=68, steps=6, gap=0.045):
    out = np.zeros(int(SR * (steps * gap + 0.9)))
    for k in range(steps):
        g = glint(start_m + [0, 3, 5, 7, 10, 12, 15, 17][k % 8], 0.8)
        i = int(k * gap * SR)
        out[i:i + len(g)] += g[: len(out) - i] * (0.6 + 0.4 * k / steps)
    return out


def buzz(m, dur=0.22):
    t = tt(dur)
    f = midi(m)
    s = ((f * t) % 1.0) * 2 - 1 + (((f * 1.01) * t) % 1.0) * 2 - 1
    return lp(s, 900) * env(len(t), 0.004, 0.12)


# ---- harmony: G#m - E - B - F#, one chord per bar (4 beats) ----
CHORDS = [
    (44, [56, 59, 63, 66]),   # G#m7  (G#2 bass)
    (40, [56, 59, 64, 68]),   # Emaj7-ish
    (47, [54, 59, 63, 66]),   # B6
    (42, [54, 58, 61, 66]),   # F#
]
PENTA = [68, 71, 73, 75, 78, 80, 83]   # G# minor pentatonic

# cowbell melody: (beat in bar, scale index, length in beats)
RIFF_A = [(0, 4, 0.5), (0.5, 3, 0.25), (0.75, 4, 0.5), (1.5, 2, 0.5), (2, 3, 0.5), (2.5, 1, 0.5), (3, 2, 0.5), (3.5, 0, 0.5)]
RIFF_B = [(0, 4, 0.5), (0.5, 5, 0.25), (0.75, 4, 0.25), (1, 3, 0.5), (1.5, 4, 0.5), (2, 2, 0.75), (3, 3, 0.25), (3.25, 2, 0.25), (3.5, 1, 0.5)]

for bar in range(0, 9):
    b0 = bar * 4
    if b0 >= TOTAL_BEATS:
        break
    bass, notes = CHORDS[bar % 4]
    bar_len = min(4, TOTAL_BEATS - b0)
    # pad
    add(music, at(b0), pad(notes, at(bar_len) + 0.05), 0.16)
    # 808: on 1, the "and" of 2, and 3.5 (phonk-ish pattern), with glides between roots
    prev = CHORDS[(bar - 1) % 4][0]
    for k, (ob, ln) in enumerate(((0, 1.4), (1.5, 0.9), (2.75, 1.2))):
        if b0 + ob >= TOTAL_BEATS:
            continue
        m = bass if k != 1 else bass + 12 if bar % 2 else bass
        add(music, at(b0 + ob), sub808(m, at(ln), glide_from=prev if k == 0 else None), 0.4)
    # cowbell riff (turn and end handled separately)
    riff = RIFF_A if bar % 2 == 0 else RIFF_B
    for ob, idx, ln in riff:
        bb = b0 + ob
        if bb >= TOTAL_BEATS - 0.25:
            continue
        if 6 <= bb < 9:          # the turn: the riff steps out for the crystal clinks
            continue
        if bb >= 29:             # the end card has its own flourish
            continue
        m = PENTA[idx]
        if bar in (0, 1) and ob % 1 != 0:
            continue             # the hook: sparse, on the beat only
        pan = -0.25 if idx % 2 else 0.25
        add(music, at(bb), cowbell(m, 0.3), 0.42, pan)

# ---- drums from the command shot (beat 9) to the end card's last bar ----
for b in range(9, 33):
    if b % 2 == 1:
        add(drums, at(b), clap(), 0.5)
    if b % 4 in (0, 2) or b == 9:
        add(drums, at(b), kick(), 0.6)
    if b % 4 == 3:
        add(drums, at(b + 0.75), kick(), 0.45)
    # hats: eighths, with a sixteenth roll every other bar and a triplet roll before the bar
    steps = [0, 0.5]
    if b % 8 == 6:
        steps = [0, 0.25, 0.5, 0.75]
    if b % 4 == 3:
        steps = [0, 0.5, 0.5 + 1 / 6, 0.5 + 2 / 6]
    for s in steps:
        add(drums, at(b + s), hat(), 0.18 if s % 0.5 == 0 else 0.11, 0.3)
    if b % 4 == 1:
        add(drums, at(b + 0.5), hat(True), 0.08, -0.3)

# ---- hook (0-6): muffle the groove, then open the filter across the turn ----
cut = int(at(5) * SR)
open_end = int(at(9) * SR)
muffled = np.stack([lp(music[:, c], 650, 2) for c in range(2)], 1)
mixw = np.ones(N)
mixw[:cut] = 0.0
ramp = np.linspace(0, 1, open_end - cut) ** 2
mixw[cut:open_end] = ramp
music = muffled * (1 - mixw[:, None]) * 0.62 + music * mixw[:, None]

H_MSG = [0.5, 1.25, 2, 2.75, 3.75]
add(fx, at(H_MSG[0]), glint(87, 1.0), 0.28, -0.2)
add(fx, at(H_MSG[0] + 0.06), glint(94, 0.8), 0.14, -0.2)
add(fx, at(H_MSG[1]), glint(90, 1.0), 0.28, 0.2)
add(fx, at(H_MSG[1] + 0.06), glint(97, 0.8), 0.14, 0.2)
for k, b in enumerate(H_MSG[2:]):
    add(fx, at(b), pop(820 + 90 * k), 0.4)
add(fx, at(3), thud(), 0.75)
add(fx, at(3.1), cowbell(63, 0.4, 0.2), 0.25)
add(fx, at(3.5), cowbell(61, 0.5, 0.25), 0.22)

# ---- turn (6-9): reverse swell, nine crystal clinks as the facets cut in ----
add(fx, at(6) - at(1), swell(at(1)), 0.25)
CUTS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.625, 1.75, 1.875]
CLINK = [68, 71, 73, 75, 78, 80, 83, 85, 87]
for k, (c, m) in enumerate(zip(CUTS, CLINK)):
    add(fx, at(6 + c), glint(m + 12, 0.7), 0.2 + 0.015 * k, (-0.4 + 0.1 * k))

# ---- command (9-16) ----
C_TYPE, C_SEND, C_REPLY = 9 + 0.5, 9 + 3, 9 + 3.75
CMD_LEN = len(',boosterrole Sunset --color #ff8844')
t0, t1 = at(C_TYPE), at(C_SEND) - 0.2
for k in range(CMD_LEN):
    # same in-out easing as the page's typing
    u = (k + 0.5) / CMD_LEN
    x = (u / 8) ** 0.25 if u < 0.5 else 1 - ((1 - u) * 2) ** 0.25 / 2
    x = min(1, max(0, x))
    add(fx, t0 + (t1 - t0) * x, tick(), 0.32, rng.uniform(-0.3, 0.3))
add(fx, at(C_SEND), pop(760), 0.5)
add(fx, at(C_REPLY), glint(80, 0.9), 0.3)
add(fx, at(C_REPLY + 0.12), glint(87, 0.9), 0.22)
add(fx, at(C_REPLY) + 0.1, shimmer(68, 6, 0.05), 0.12)

# ---- result (16-23) ----
add(fx, at(16 + 1.5), shimmer(71, 7, 0.045), 0.13)
add(fx, at(16 + 2), pop(1100), 0.35)
add(fx, at(16 + 2.02), glint(92, 1.0), 0.2)

# ---- fact (23-29) ----
add(fx, at(23 + 1.5), pop(760), 0.45)
add(fx, at(23 + 2.25), buzz(44, 0.18), 0.4)
add(fx, at(23 + 2.25) + 0.2, buzz(43, 0.28), 0.4)

# ---- end card (29-34): crystal chord on the logo, a cowbell flourish, a rolled G#m(add9) ----
for k, m in enumerate((68, 75, 80, 82)):
    add(fx, at(29) + k * 0.03, glint(m + 12, 2.0), 0.14)
for k, (ob, idx) in enumerate(((1, 0), (1.25, 1), (1.5, 2), (1.75, 3), (2, 4), (2.5, 3), (3, 5))):
    add(music, at(29 + ob), cowbell(PENTA[idx], 0.35), 0.3, -0.3 + 0.1 * k)
end_len = DUR - at(32.5) + 0.05
for k, m in enumerate((44, 56, 63, 66, 70, 75)):
    t = tt(end_len - k * 0.04)
    g = glint(m + 12, len(t) / SR) * 0.5 + np.sin(2 * np.pi * midi(m) * t) * np.exp(-t / 1.5) * 0.5
    add(fx, at(32.5) + k * 0.04, g, 0.12)
add(music, at(32.5), sub808(44, end_len), 0.5)

mix = music * 0.9 + drums * 0.85 + fx
mix = np.tanh(mix * 1.1) / 1.1
mix /= np.max(np.abs(mix)) / 0.89

out = sys.argv[1] if len(sys.argv) > 1 else 'sound.wav'
with wave.open(out, 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype('<i2').tobytes())
print(out, f'{DUR:.3f}s')
