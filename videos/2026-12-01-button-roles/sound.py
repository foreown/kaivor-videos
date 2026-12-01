#!/usr/bin/env python3
"""Original sound for the button roles video (all synthesised, no samples, no music licence needed).

Usage: python3 sound.py out.wav
Then:  python3 tools/finish_audio.py silent.mp4 out.wav final.mp4

97.30 BPM "baroque trap" in C minor (Cm - Ab - Eb - Bb), 37 video frames a beat: a plucked harpsichord
(two slightly detuned Karplus-Strong strings with a bright quill click) over an 808 sub with slides, a clap on 2 and 4
and trap hats with triplet rolls. Shots in beats, as in index.html:
hook 0-6, turn 6-9, command 9-17, result 17-25, fact 25-30, end 30-35 (21.583 s).

- hook: the harpsichord alone behind a low-pass, six notification blips for the six requests, a sagging two-note
  harpsichord and a felt thud on "Still waiting."
- turn: a reverse swell into the lift button's press clack and a two-tone lift ding as it lights.
- command: the full groove, key ticks while sol types, a paste click for the next two, a send pop per command and
  a reply chime per "Added a ... button".
- result: a soft mouse whoosh, a button click, a rising three-note chime for "Added @Artist." and a sparkle as the
  role lands on juniper's card.
- fact: the click again, and the chime falling for "Removed @Artist."
- end: the lift ding as the logo lands, a harpsichord flourish, ending on a rolled Ebmaj9.
"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 60
BEAT = 37 / FPS
TOTAL_BEATS = 35
DUR = TOTAL_BEATS * BEAT
N = int(round(SR * DUR))
rng = np.random.default_rng(1201)

music = np.zeros((N, 2))   # the groove (filtered in the hook)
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


def ks(freq, dur, bright=0.5, damp=0.996):
    """Karplus-Strong string."""
    n = int(SR * dur)
    period = max(2, int(round(SR / freq)))
    buf = rng.uniform(-1, 1, period)
    buf = lp(buf, 1500 + 9000 * bright, 1) if period > 8 else buf
    out = np.zeros(n)
    idx = 0
    for i in range(n):
        v = buf[idx]
        out[i] = v
        nxt = buf[(idx + 1) % period]
        buf[idx] = damp * 0.5 * (v + nxt)
        idx = (idx + 1) % period
    return out


_cache = {}


def harpsi(m, dur=0.9):
    """Harpsichord pluck: two detuned strings, an octave string and a quill click."""
    key = (m, round(dur, 3))
    if key in _cache:
        return _cache[key]
    f = midi(m)
    a = ks(f, dur, 0.9, 0.9965)
    b = ks(f * 1.0035, dur, 0.9, 0.9965)
    c = ks(f * 2, dur, 0.8, 0.993) * 0.35
    n = len(a)
    click = hp(rng.uniform(-1, 1, n), 3500) * np.exp(-np.arange(n) / (SR * 0.004)) * 0.5
    sig = (a + b) * 0.5 + c + click
    sig = hp(sig, 120)
    sig *= np.minimum(1, (n - np.arange(n)) / (SR * 0.05))
    _cache[key] = sig
    return sig


def sine(freq, dur, decay=1.0):
    n = int(SR * dur)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * freq * t) * np.exp(-t / decay)


def sub808(m, dur, slide_to=None):
    n = int(SR * dur)
    t = np.arange(n) / SR
    f0 = midi(m)
    f = np.full(n, f0)
    if slide_to is not None:
        s = int(n * 0.6)
        f[s:] = f0 + (midi(slide_to) - f0) * np.minimum(1, (np.arange(n - s)) / (SR * 0.08))
    f = f * (1 + 1.2 * np.exp(-t / 0.012))           # the punch at the start
    ph = 2 * np.pi * np.cumsum(f) / SR
    sig = np.tanh(1.6 * np.sin(ph)) * np.minimum(1, t / 0.002)
    sig *= np.minimum(1, (n - np.arange(n)) / (SR * 0.03))
    return sig


def kick():
    n = int(SR * 0.35)
    t = np.arange(n) / SR
    f = 50 + 120 * np.exp(-t / 0.03)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.12)


def clap():
    n = int(SR * 0.3)
    t = np.arange(n) / SR
    noise = bp(rng.uniform(-1, 1, n), 900, 5000)
    e = np.zeros(n)
    for d in (0.0, 0.011, 0.022):
        e += (t >= d) * np.exp(-np.maximum(0, t - d) / 0.008)
    e += (t >= 0.03) * np.exp(-np.maximum(0, t - 0.03) / 0.09) * 0.6
    return noise * e


def hat(dec=0.025):
    n = int(SR * 0.12)
    t = np.arange(n) / SR
    return hp(rng.uniform(-1, 1, n), 8000) * np.exp(-t / dec)


def blip(f1, f2=None, dur=0.12):
    n = int(SR * dur)
    t = np.arange(n) / SR
    f = np.full(n, f1) if f2 is None else f1 + (f2 - f1) * np.minimum(1, t / (dur * 0.5))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (dur * 0.35)) * np.minimum(1, t / 0.002)


def bell(freq, dur=1.2):
    n = int(SR * dur)
    t = np.arange(n) / SR
    sig = (np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * freq * 2.76 * t) * np.exp(-t / 0.25)
           + 0.25 * np.sin(2 * np.pi * freq * 5.4 * t) * np.exp(-t / 0.08))
    return sig * np.exp(-t / (dur * 0.45)) * np.minimum(1, t / 0.002)


def click(pitch=1.0, gain=1.0):
    n = int(SR * 0.05)
    t = np.arange(n) / SR
    body = np.sin(2 * np.pi * 1800 * pitch * t) * np.exp(-t / 0.004)
    noise = bp(rng.uniform(-1, 1, n), 2000 * pitch, 9000) * np.exp(-t / 0.003)
    return (body * 0.6 + noise) * gain


def thud():
    n = int(SR * 0.4)
    t = np.arange(n) / SR
    f = 70 + 60 * np.exp(-t / 0.04)
    return lp(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.14), 400)


def swell(dur):
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = bp(rng.uniform(-1, 1, n), 600, 6000)
    return noise * (t / dur) ** 3


def whoosh(dur=0.5):
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = bp(rng.uniform(-1, 1, n), 400, 2500)
    return noise * np.sin(np.pi * t / dur) ** 2


# ---- the groove ----
CHORDS = [  # (bass root, harpsichord voicing) per bar of 4 beats: Cm - Ab - Eb - Bb
    (36, [60, 63, 67, 72]),
    (32, [60, 63, 68, 72]),
    (39, [58, 63, 67, 70]),
    (34, [58, 62, 65, 70]),
]
# a harpsichord figure over each bar, in eighths (index into the voicing, or None)
FIG = [0, 2, 1, 3, 2, 1, 3, 2]
LEAD = {  # a little lead line over bars, beat offset -> midi
    0: 79, 1.5: 77, 2: 75, 3: 74,
}

for bar in range(9):
    b0 = bar * 4
    root, voice = CHORDS[bar % 4]
    for k, ix in enumerate(FIG):
        b = b0 + k * 0.5
        if b >= TOTAL_BEATS - 0.5:
            break
        add(music, at(b), harpsi(voice[ix], 0.7), 0.16, (ix - 1.5) * 0.25)
    # left-hand bass note on the harpsichord
    add(music, at(b0), harpsi(root + 12, 1.4), 0.14, -0.1)
    if bar % 2 == 1:
        for off, m in LEAD.items():
            if b0 + off < TOTAL_BEATS - 1:
                add(music, at(b0 + off), harpsi(m, 0.9), 0.11, 0.2)

# drums and 808 from the command shot on (beat 9), and back on the end card
def groove_on(b):
    return 9 <= b < TOTAL_BEATS - 1

for b10 in range(0, TOTAL_BEATS * 4):
    b = b10 / 4
    if not groove_on(b):
        continue
    sixteenth = b10 % 4
    beat_in_bar = int(b) % 4
    if sixteenth == 0 and beat_in_bar in (0,) or (b10 % 16 == 10):
        add(music, at(b), kick(), 0.55)
    if sixteenth == 0 and beat_in_bar in (1, 3):
        add(music, at(b), clap(), 0.32, 0.05)
    # hats: 8ths, with a triplet roll at the end of every second bar
    if int(b) % 8 == 7 and beat_in_bar == 3:
        if sixteenth == 0:
            for r in range(6):
                add(music, at(b + r / 6), hat(0.015), 0.10 + 0.02 * r, 0.3)
    elif sixteenth in (0, 2):
        add(music, at(b), hat(0.03 if sixteenth == 0 else 0.018), 0.11 if sixteenth == 0 else 0.07, 0.3)

for bar in range(2, 9):
    b0 = bar * 4
    root, _ = CHORDS[bar % 4]
    nxt = CHORDS[(bar + 1) % 4][0]
    if b0 >= TOTAL_BEATS - 1:
        break
    add(music, at(b0), sub808(root, at(2.4)), 0.42)
    add(music, at(b0 + 2.5), sub808(root, at(1.4), slide_to=nxt), 0.38)

# hook: the groove muffled, as if from another room; it opens on the turn
hook_end = int(at(6) * SR)
turn_end = int(at(9) * SR)
for ch in range(2):
    muffled = lp(music[:, ch], 700, 2)
    w = np.ones(N)
    w[:hook_end] = 0
    ramp = turn_end - hook_end
    w[hook_end:turn_end] = np.linspace(0, 1, ramp) ** 2
    music[:, ch] = music[:, ch] * w + muffled * (1 - w) * 1.3

# ---- effects, on the beats index.html uses ----
# hook: six request blips, climbing; then "Still waiting."
for i, b in enumerate((0.5, 1, 1.5, 2, 2.5, 3)):
    f = midi(76 + [0, 2, 3, 5, 7, 8][i])
    add(fx, at(b), blip(f), 0.22, (i - 2.5) * 0.15)
    add(fx, at(b) + 0.06, blip(f * 1.5), 0.15, (i - 2.5) * 0.15)
add(fx, at(3.5), thud(), 0.45)
add(fx, at(3.5), harpsi(67, 1.0), 0.16)
add(fx, at(4), harpsi(66, 1.4), 0.16)

# turn: reverse swell into the press clack, then the lift ding (two tones, falling)
add(fx, at(7) - at(1), swell(at(1)), 0.16)
add(fx, at(7), click(0.55, 1.0), 0.5)
add(fx, at(7), thud(), 0.25)
add(fx, at(7) + 0.04, bell(midi(88), 1.5), 0.14, -0.1)
add(fx, at(7) + 0.04 + at(0.5), bell(midi(84), 1.8), 0.14, 0.1)

# command: key ticks while the first command is typed, paste clicks, send pops, reply chimes
C0 = 9
ticks = 30
for k in range(ticks):
    u = (k + 0.5) / ticks
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        e = 8 * mid ** 4 if mid < 0.5 else 1 - (-2 * mid + 2) ** 4 / 2
        lo, hi = (mid, hi) if e < u else (lo, mid)
    tt = at(C0 + 0.25) + lo * (at(2) - 0.15)
    add(fx, tt, click(1.6 + 0.3 * rng.random(), 1.0), 0.07, rng.uniform(-0.3, 0.3))
for b in (C0 + 3.25, C0 + 4.75):                      # the next two commands pasted in
    add(fx, at(b), click(1.0), 0.16)
for b in (C0 + 2.25, C0 + 4, C0 + 5.5):               # send
    add(fx, at(b), blip(520, 780, 0.1), 0.2)
for i, b in enumerate((C0 + 2.75, C0 + 4.5, C0 + 6)):  # "Added a ... button"
    base = [72, 74, 75][i]
    add(fx, at(b), bell(midi(base + 12), 0.8), 0.12, -0.15)
    add(fx, at(b) + 0.07, bell(midi(base + 19), 0.8), 0.10, 0.15)

# result: whoosh, click, rising chime, sparkle
R0 = 17
add(fx, at(R0 + 0.75), whoosh(at(1.25)), 0.08)
add(fx, at(R0 + 2.25), click(1.1), 0.32)
for k, m in enumerate((79, 84, 88)):
    add(fx, at(R0 + 2.75) + k * 0.07, bell(midi(m), 0.9), 0.11, (k - 1) * 0.2)
for k in range(5):
    add(fx, at(R0 + 3.25) + k * 0.035, blip(midi(91 + [0, 3, 5, 7, 10][k]), None, 0.08), 0.06, (k - 2) * 0.2)

# fact: click, falling chime
F0 = 25
add(fx, at(F0 + 1.0), whoosh(at(0.5)), 0.06)
add(fx, at(F0 + 1.75), click(1.1), 0.32)
for k, m in enumerate((88, 84, 79)):
    add(fx, at(F0 + 2.25) + k * 0.07, bell(midi(m), 0.9), 0.10, (1 - k) * 0.2)

# end card: lift ding as the logo lands, a run up, a rolled Ebmaj9
E0 = 30
add(fx, at(E0), bell(midi(88), 1.5), 0.12, -0.1)
add(fx, at(E0) + at(0.5), bell(midi(84), 1.8), 0.12, 0.1)
for k, m in enumerate((63, 67, 70, 72, 75, 79)):
    add(fx, at(E0 + 2) + k * 0.06, harpsi(m, 1.0), 0.13, (k - 2.5) * 0.12)
for k, m in enumerate((39, 51, 58, 62, 65, 70, 74, 77)):   # Ebmaj9, rolled
    add(fx, at(E0 + 3.5) + k * 0.045, harpsi(m, 2.4), 0.14, (k - 3.5) * 0.1)
add(fx, at(E0 + 3.5), sub808(39, at(1.5)), 0.4)

mix = music * 0.9 + fx
fade = np.minimum(1, (N - np.arange(N)) / (SR * 0.5))
fade_in = np.minimum(1, np.arange(N) / (SR * 0.01))
mix *= (fade * fade_in)[:, None]
mix /= max(1e-9, np.abs(mix).max()) / 0.8
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype('<i2').tobytes())
print(sys.argv[1], f'{DUR:.3f}s')
